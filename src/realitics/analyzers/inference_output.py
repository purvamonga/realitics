"""Adapter: Realitics inference-output JSON -> ModalityResult / Evidence records.

Only measurements are carried over. The upstream `severity`, `sync_quality`, `evidence`,
`classification`, `final_score` and `explanation` are labels or conclusions produced elsewhere; they
are kept in `details` (severity, sync_quality) or ignored, never turned into evidence. No thresholds,
calibration or reliability are invented: calibrated_score stays None and reliability 0.0, so these
results cannot vote in `decide()`.

Mapping:
- visual_temporal: one combined Xception + BiLSTM score -> Modality.VISUAL_TEMPORAL, one Evidence
  with key "visual_temporal.fake_score". Never split into visual.* or temporal.* evidence.
- audio: one summary Evidence for the overall score ("mean_fake_score") plus one per analysed segment
  ("segment_fake_score"), all with key "audio.synthetic_speech" (the score's meaning).
- sync: one Evidence for the clip -> key "lipsync.sync_confidence". Not "lipsync.mismatch", which
  is a conclusion and needs a calibrated threshold (see analyzers/lipsync).
"""
from __future__ import annotations

from typing import Any, Optional

from ..schemas import Evidence, Modality, ModalityResult, Status

SOURCE_MODELS = {"visual_temporal": "xception+bilstm", "audio": "audio_cnn", "sync": "syncnet"}

SEMANTICS = {
    "visual_temporal": ("fake_score of the combined visual-temporal model (Xception frame features + BiLSTM over "
                        "the face sequence); higher = rated more manipulation-like by the model. Raw, uncalibrated "
                        "model output, not a probability of manipulation. Visual and temporal parts are not separable."),
    "audio": ("Mean fake_score of the audio model over fixed segments; higher = rated more synthetic-speech-like by "
              "the model. Raw, uncalibrated model output, not a probability of manipulation and not speaker identity."),
    "sync": ("Sync confidence = score at zero offset minus the median over offsets -15..+15 frames. "
             "Higher = audio and mouth agree more. A sync measure, not a probability of manipulation."),
}


def _num(x: Any) -> Optional[float]:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _unavailable(block: Optional[dict], top_error: Optional[str]) -> Optional[str]:
    """Reason this modality is unusable, or None if it is available."""
    if top_error:
        return f"inference failed: {top_error}"
    if not isinstance(block, dict):
        return "missing from inference output"
    if block.get("error"):
        return f"inference error: {block['error']}"
    if block.get("available") is not True:
        return "reported unavailable by inference output"
    return None


def _na(modality: Modality, key: str, reason: str) -> ModalityResult:
    return ModalityResult(modality=modality, status=Status.UNAVAILABLE, status_reason=reason,
                          model_id=SOURCE_MODELS[key], score_semantics=SEMANTICS[key])


def _face_gaps(ts: list[float]) -> list[list[float]]:
    """Interior gaps in the face timestamps: consecutive detections further apart than 1.5x the smallest
    spacing, i.e. sampled frames in between had no usable face. Leading/trailing misses are not inferable."""
    steps = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    if not steps:
        return []
    step = min(steps)
    return [[a, b] for a, b in zip(ts, ts[1:]) if b - a > 1.5 * step]


def _visual_temporal(b: dict) -> ModalityResult:
    m, key = Modality.VISUAL_TEMPORAL, "visual_temporal"
    score, ts = _num(b.get("fake_score")), [t for t in (b.get("timestamps") or []) if _num(t) is not None]
    if score is None:
        return _na(m, key, "no fake_score in inference output")
    refs = {k: b.get(k) for k in ("frames_sampled", "faces_detected", "faces_failed", "sequence_length",
                                  "feature_dimension")}
    refs["timestamps"] = ts
    refs["face_gaps"] = _face_gaps(ts)
    evidence = [Evidence(id="visual_temporal-0", modality=m, type="fake_score",
                         t_start=float(ts[0]) if ts else 0.0, t_end=float(ts[-1]) if ts else 0.0,
                         measured_value=score, source_model=SOURCE_MODELS[key],
                         description_key="visual_temporal.fake_score", raw_refs=refs)] if ts else []
    return ModalityResult(modality=m, status=Status.OK, raw_score=score, evidence=evidence,
                          model_id=SOURCE_MODELS[key], score_semantics=SEMANTICS[key],
                          details={**refs, "upstream_severity": b.get("severity"),
                                   "localized": bool(ts)})


def _audio(b: dict) -> ModalityResult:
    m, key = Modality.AUDIO, "audio"
    score = _num(b.get("fake_score"))
    if score is None:
        return _na(m, key, "no fake_score in inference output")
    evidence = []
    for s in b.get("segments") or []:
        t0, t1, v = _num(s.get("start")), _num(s.get("end")), _num(s.get("fake_score"))
        if None in (t0, t1, v):
            continue
        evidence.append(Evidence(id=f"audio-{len(evidence)}", modality=m, type="segment_fake_score",
                                 t_start=t0, t_end=t1, measured_value=v, source_model=SOURCE_MODELS[key],
                                 description_key="audio.synthetic_speech",
                                 raw_refs={"segment_index": len(evidence)}))
    peak = b.get("highest_scoring_segment")
    summary = {"fake_score_median": _num(b.get("fake_score_median")),
               "segments_analyzed": b.get("segments_analyzed"), "segments_suspicious": b.get("segments_suspicious"),
               "highest_scoring_segment": peak if isinstance(peak, dict) else None}
    if evidence:            # the overall score, over the analysed segments (same key: shares their research context)
        evidence.insert(0, Evidence(id="audio-summary", modality=m, type="mean_fake_score",
                                    t_start=min(e.t_start for e in evidence), t_end=max(e.t_end for e in evidence),
                                    measured_value=score, source_model=SOURCE_MODELS[key],
                                    description_key="audio.synthetic_speech",
                                    raw_refs={k: v for k, v in summary.items() if v is not None}))
    return ModalityResult(modality=m, status=Status.OK, raw_score=score, evidence=evidence,
                          model_id=SOURCE_MODELS[key], score_semantics=SEMANTICS[key],
                          details={"fake_score_median": _num(b.get("fake_score_median")),
                                   "segments_analyzed": b.get("segments_analyzed"),
                                   "segments_suspicious": b.get("segments_suspicious"),
                                   "highest_scoring_segment": b.get("highest_scoring_segment"),
                                   "upstream_severity": b.get("severity")})


def _sync(b: dict, duration: Optional[float], fps: Optional[float]) -> ModalityResult:
    m, key = Modality.LIPSYNC, "sync"
    conf = _num(b.get("confidence"))
    if conf is None:
        return _na(m, key, "no sync confidence in inference output")
    refs = {k: b.get(k) for k in ("score_at_zero", "best_score", "best_offset", "median_offset_score")}
    refs["offset_curve"] = {int(k): float(v) for k, v in (b.get("offset_curve") or {}).items()}
    refs["time_range"] = "whole clip (the inference output gives no sync timestamps)"
    if fps and _num(b.get("best_offset")) is not None:
        refs["fps"] = fps
        refs["best_offset_ms"] = round(b["best_offset"] * 1000.0 / fps, 1)     # frames -> ms at the video fps
    evidence = [Evidence(id="lipsync-0", modality=m, type="sync_confidence", t_start=0.0, t_end=duration,
                         measured_value=conf, source_model=SOURCE_MODELS[key],
                         description_key="lipsync.sync_confidence", raw_refs=refs)] if duration else []
    return ModalityResult(modality=m, status=Status.OK, raw_score=conf, evidence=evidence,
                          model_id=SOURCE_MODELS[key], score_semantics=SEMANTICS[key],
                          details={**refs, "sync_quality": b.get("sync_quality"),
                                   "upstream_severity": b.get("severity")})


def from_inference_output(data: dict) -> list[ModalityResult]:
    """Convert one inference-output JSON object into ModalityResults (visual_temporal, audio, lipsync).
    Never raises for missing or failed modalities: they come back UNAVAILABLE with a reason."""
    top_error = data.get("error")
    meta = data.get("video_metadata") or {}
    duration, fps = _num(meta.get("duration")), _num(meta.get("fps"))
    out = []
    for key, modality, build in (("visual_temporal", Modality.VISUAL_TEMPORAL, _visual_temporal),
                                 ("audio", Modality.AUDIO, _audio),
                                 ("sync", Modality.LIPSYNC, lambda b: _sync(b, duration, fps))):
        block = data.get(key)
        reason = _unavailable(block, top_error)
        out.append(_na(modality, key, reason) if reason else build(block))
    return out
