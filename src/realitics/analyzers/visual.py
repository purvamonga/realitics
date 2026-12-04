"""Visual (frame-level Xception) and visual-temporal (Xception features -> BiLSTM) analyzers.

Both share one inference pass. Sampling and face cropping follow the training notebook (every 20th
frame, at most 30, MTCNN 160 px), so only about the first 600 frames of a long video are covered; the
covered range is reported. Evidence here is a clip summary; fusion/calibration.py adds timestamped
high-score frames once a threshold has been validated.
"""
from __future__ import annotations

from typing import Callable, Optional

from ..schemas import Evidence, Modality, ModalityResult, Status
from .base import Analyzer
from .context import AnalysisContext
from .inference_output import _face_gaps

FRAME_INTERVAL, MAX_FRAMES, MIN_FACES = 20, 30, 3     # first two mirror nets.py (kept torch-free here)

SEMANTICS = {
    Modality.VISUAL: ("Mean fake score of the frame-level Xception model over detected face crops; higher = rated "
                      "more manipulation-like. Raw model output, not a probability of manipulation."),
    Modality.VISUAL_TEMPORAL: ("Fake score of the BiLSTM over the Xception feature sequence; higher = rated more "
                               "manipulation-like. It combines appearance and change over time and cannot be "
                               "split into a pure temporal score. Raw model output, not a probability."),
}
MODEL_ID = {Modality.VISUAL: "xception41-ft", Modality.VISUAL_TEMPORAL: "xception41-ft+bilstm"}


class VisualBackend:
    """extract(frame_bgr) -> face crop or None; score(list of crops) -> (per-face scores, sequence score)."""

    def __init__(self, extract: Callable, score: Callable):
        self.extract, self.score = extract, score
        self._key, self._out = None, None

    def run(self, ctx: AnalysisContext) -> dict:
        p = ctx.prepared
        key = (p.work_dir, p.media.path)
        if key != self._key:
            self._key, self._out = key, self._run(ctx)
        return self._out

    def _run(self, ctx) -> dict:
        m = ctx.prepared.media
        limit = min(m.n_frames or FRAME_INTERVAL * MAX_FRAMES, FRAME_INTERVAL * MAX_FRAMES)
        sampled, faces, idx = 0, [], []
        for i, frame in ctx.frame_source.read(range(0, limit, FRAME_INTERVAL)):
            sampled += 1
            face = self.extract(frame)
            if face is not None:
                faces.append(face)
                idx.append(i)
        if not faces:
            return {"error": "no face detected in the sampled frames", "frames_sampled": sampled}
        frame_scores, seq = self.score(faces)
        fps = m.fps or 25.0
        return {"frames_sampled": sampled, "faces_detected": len(faces), "frame_index": idx,
                "timestamps": [i / fps for i in idx], "frame_scores": [float(s) for s in frame_scores],
                "sequence_score": float(seq), "frame_duration_s": 1.0 / fps,
                "analyzed_until_s": min(m.duration_s, limit / fps)}


class _VisualBase(Analyzer):
    def __init__(self, backend: VisualBackend):
        self.backend = backend

    def analyze(self, ctx: AnalysisContext) -> ModalityResult:
        m = self.modality
        out = self.backend.run(ctx)
        if "error" in out:
            return ModalityResult(modality=m, status=Status.UNAVAILABLE, status_reason=out["error"],
                                  model_id=MODEL_ID[m], score_semantics=SEMANTICS[m])
        n, ts = out["faces_detected"], out["timestamps"]
        # quality, not evidence: few or intermittent faces make the score less dependable
        reliability = 0.0 if n < MIN_FACES else min(1.0, n / max(out["frames_sampled"], 1))
        if ctx.faces is not None and ctx.faces.ambiguous:
            reliability *= 0.5
        refs = {"frames_sampled": out["frames_sampled"], "faces_detected": n, "sequence_length": n,
                "n_frames": n, "analyzed_until_s": out["analyzed_until_s"]}
        raw, ev_type, key, series = self._score(out)
        if m is Modality.VISUAL_TEMPORAL:
            refs["face_gaps"] = _face_gaps(ts)
        evidence = [Evidence(id=f"{m.value}-summary", modality=m, type=ev_type, t_start=ts[0],
                             t_end=ts[-1] + out["frame_duration_s"], measured_value=raw, source_model=MODEL_ID[m],
                             description_key=key, raw_refs=refs)]
        return ModalityResult(modality=m, status=Status.OK, raw_score=raw, reliability=reliability,
                              evidence=evidence, model_id=MODEL_ID[m], score_semantics=SEMANTICS[m],
                              details={**refs, "series": series})


class VisualAnalyzer(_VisualBase):
    modality = Modality.VISUAL

    def _score(self, out):
        s = out["frame_scores"]
        series = [{"t_start": t, "t_end": t + out["frame_duration_s"], "frame": i, "score": v}
                  for t, i, v in zip(out["timestamps"], out["frame_index"], s)]
        return sum(s) / len(s), "mean_frame_score", "visual.face_artifact", series


class TemporalAnalyzer(_VisualBase):
    modality = Modality.VISUAL_TEMPORAL

    def _score(self, out):
        return out["sequence_score"], "fake_score", "visual_temporal.fake_score", []


def build_visual_analyzers(xception_path: str, bilstm_path: str, device: Optional[str] = None) -> list[Analyzer]:
    import cv2
    import torch
    from facenet_pytorch import MTCNN
    from PIL import Image

    from .. import nets
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    xception = nets.load_state(nets.DeepfakeXception(), xception_path, dev)
    bilstm = nets.load_state(nets.DeepfakeBiLSTM(), bilstm_path, dev)
    mtcnn = MTCNN(**nets.MTCNN_KWARGS, device=dev)
    backend = VisualBackend(lambda bgr: mtcnn(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))),
                            lambda faces: nets.visual_scores(torch.stack(faces), xception, bilstm))
    return [VisualAnalyzer(backend), TemporalAnalyzer(backend)]
