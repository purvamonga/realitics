"""Lip-sync analyzer (pipeline stage 4d): does mouth movement agree with the speech audio?

Method follows the SyncNet fine-tuning notebook: for windows of 5 consecutive face frames, score
the video against audio windows shifted by -15..+15 frames (cosine similarity). Averaging the scan over
a segment gives the zero-offset score, the best offset and a confidence = score(0) - median(scores).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ...faces.geometry import Resizer, cv2_resizer
from ...faces.pipeline import iter_track_crops
from ...faces.types import FacesConfig
from ...preprocess.audio import read_wav_f32
from ...schemas import Evidence, Modality, ModalityResult, Status
from ..base import Analyzer
from ..context import AnalysisContext
from .config import LipSyncConfig
from .features import mel_idx, mel_window, melspec, plan_windows, stack_video, sync_input_frame
from .scorer import SyncScorer

SEMANTICS = ("Mean sync confidence = cosine similarity at zero offset minus the median over offsets "
             "-15..+15 frames, averaged over speech segments. Higher = audio and mouth agree more. "
             "It is a sync measure, not a probability of manipulation.")


class LipSyncAnalyzer(Analyzer):
    modality = Modality.LIPSYNC

    def __init__(self, cfg: LipSyncConfig, scorer: SyncScorer, faces_cfg: FacesConfig,
                 mel_fn=melspec, resizer: Resizer = cv2_resizer):
        self.cfg, self.scorer, self.mel_fn, self.resizer = cfg, scorer, mel_fn, resizer
        self.profile = faces_cfg.profiles[cfg.profile]

    def _na(self, reason: str) -> ModalityResult:
        return ModalityResult(modality=self.modality, status=Status.UNAVAILABLE, status_reason=reason,
                              model_id=self.scorer.model_id, score_semantics=SEMANTICS)

    def analyze(self, ctx: AnalysisContext) -> ModalityResult:
        cfg, W, MO = self.cfg, self.cfg.win_frames, self.cfg.max_offset
        p = ctx.prepared
        m = p.media
        if not m.has_audio or not p.audio_path:
            return self._na("no usable audio track")
        if ctx.faces is None or ctx.faces.primary_track_id is None:
            return self._na(ctx.face_error or "no face analysis available")
        faces = ctx.faces
        track = next(t for t in faces.tracks if t.id == faces.primary_track_id)
        fps, sr = m.fps, p.audio_sample_rate

        wav = read_wav_f32(p.audio_path)
        mel = self.mel_fn(wav)
        starts = plan_windows(m.n_frames or 0, fps, len(mel), cfg)
        if not starts:
            return self._na("clip too short for a lip-sync scan")

        skipped: Counter = Counter()
        kept = []
        for i in starts:
            t0 = i / fps
            seg = wav[int(t0 * sr): int((t0 + W / fps) * sr)]
            if len(seg) == 0 or float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) < cfg.speech_rms_threshold:
                skipped["silence"] += 1; continue
            if track.box_at(i) is None or track.box_at(i + W - 1) is None:
                skipped["face not tracked"] += 1; continue
            near = min(track.detections, key=lambda d: abs(d.frame_index - i))
            if near.quality is not None and not near.quality.usable:
                skipped["poor face quality"] += 1; continue
            kept.append(i)
        if not kept:
            return self._na("no speech windows with a usable face")

        needed = sorted({i + k for i in kept for k in range(W)})
        inputs = {idx: sync_input_frame(clip, cfg, self.resizer)
                  for idx, clip in iter_track_crops(ctx.frame_source, track, needed, self.profile, self.resizer)}
        used, videos = [], []
        for i in kept:
            if all((i + k) in inputs for k in range(W)):
                used.append(i); videos.append(stack_video([inputs[i + k] for k in range(W)]))
            else:
                skipped["frames unreadable"] += 1
        if not used:
            return self._na("frames could not be read for the lip-sync windows")

        K = 2 * MO + 1
        scores = np.zeros((len(used), K), np.float32)
        for a in range(0, len(used), cfg.windows_per_batch):
            idx = range(a, min(a + cfg.windows_per_batch, len(used)))
            v = np.concatenate([np.repeat(videos[j][None], K, axis=0) for j in idx])
            au = np.stack([mel_window(mel, mel_idx(used[j] + d, fps), cfg) for j in idx for d in range(-MO, MO + 1)])
            scores[a:a + len(idx)] = self.scorer.score(v, au).reshape(len(idx), K)

        segments = self._segments(used, scores, fps)
        if not segments:
            return self._na(f"fewer than {cfg.min_windows_per_segment} usable windows in every segment")

        n = sum(s["n_windows"] for s in segments)
        raw = sum(s["confidence"] * s["n_windows"] for s in segments) / n
        thr = cfg.mismatch_confidence_threshold
        evidence = []
        if thr is not None:
            for k, s in enumerate(x for x in segments if x["confidence"] < thr):
                evidence.append(Evidence(
                    id=f"lipsync-{k}", modality=self.modality, type="sync_confidence_low",
                    t_start=s["t_start"], t_end=s["t_end"], frame_start=s["frame_start"], frame_end=s["frame_end"],
                    measured_value=s["confidence"], threshold=thr, confidence=None,
                    source_model=self.scorer.model_id, description_key="lipsync.mismatch",
                    raw_refs={"best_offset_frames": s["best_offset_frames"], "n_windows": s["n_windows"]}))
        if thr is None:
            status, reason = Status.DEGRADED, "mismatch threshold not set; no mismatch evidence is emitted"
        elif not cfg.threshold_calibrated:
            status, reason = Status.DEGRADED, "mismatch threshold has not been calibrated on validation data"
        else:
            status, reason = Status.OK, None
        reliability = (track.usable_fraction * min(1.0, len(used) / cfg.full_reliability_windows)
                       * (0.5 if faces.ambiguous else 1.0))
        return ModalityResult(
            modality=self.modality, status=status, status_reason=reason, raw_score=float(raw),
            reliability=float(min(max(reliability, 0.0), 1.0)), evidence=evidence, model_id=self.scorer.model_id,
            score_semantics=SEMANTICS,
            details={"segments": segments, "windows_planned": len(starts), "windows_used": len(used),
                     "windows_skipped": dict(skipped), "multiple_faces": faces.ambiguous,
                     "primary_track_id": track.id, "track_usable_fraction": track.usable_fraction})

    def _segments(self, used, scores, fps) -> list[dict]:
        cfg, MO, W = self.cfg, self.cfg.max_offset, self.cfg.win_frames
        groups: dict[int, list[int]] = {}
        for j, i in enumerate(used):
            groups.setdefault(int((i / fps) // cfg.segment_s), []).append(j)
        out = []
        for g in sorted(groups):
            js = groups[g]
            if len(js) < cfg.min_windows_per_segment:
                continue
            s = scores[js].mean(axis=0)                       # average the scan over the segment, then pick
            first, last = used[js[0]], used[js[-1]]
            best = int(s.argmax()) - MO
            out.append({"t_start": first / fps, "t_end": (last + W) / fps, "frame_start": first,
                        "frame_end": last + W - 1, "n_windows": len(js),
                        "zero_offset_score": float(s[MO]), "median_score": float(np.median(s)),
                        "confidence": float(s[MO] - np.median(s)), "best_offset_frames": best,
                        "best_offset_ms": best * 1000.0 / fps})
        return out


def build_lipsync_analyzer(config_path: str = "configs/lipsync.yaml", faces_config_path: str = "configs/faces.yaml"):
    """Production wiring: loads the real SyncNet (needs torch + Wav2Lip clone, e.g. on Kaggle)."""
    from ...faces.pipeline import load_config as load_faces
    from .config import load_config
    from .scorer import SyncNetScorer
    cfg = load_config(config_path)
    return LipSyncAnalyzer(cfg, SyncNetScorer(cfg.checkpoint, cfg.wav2lip_repo, cfg.device), load_faces(faces_config_path))
