"""Stage 7: apply validation-fitted calibration to modality results.

configs/calibration.yaml is written by kaggle/evaluate.py from the VALIDATION split and holds, per modality:
platt (a, b), fake_threshold, real_threshold, gate (may it vote), val_auc and n_val. Without that file
nothing is calibrated and every verdict stays UNCERTAIN.

This is also the only place that creates threshold-based (localized) evidence and the cross-modal
comparison, so an analyzer never needs a threshold.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field

from ..schemas import AUDIO_PREPROCESSING, Evidence, Modality, ModalityResult, Status
from .types import DecisionConfig, Thresholds

SERIES_KEY = {Modality.VISUAL: ("visual.face_artifact", "high_frame"),
              Modality.AUDIO: ("audio.synthetic_speech", "high_segment")}


class ModalityCalibration(BaseModel):
    a: float                      # calibrated = sigmoid(a * raw + b); a < 0 when a higher raw score means "more real"
    b: float
    fake_threshold: float
    real_threshold: float
    gate: bool                    # False: shown, but may not vote (validation AUC too low)
    val_auc: float
    n_val: int

    def apply(self, raw: float) -> float:
        z = max(-60.0, min(60.0, self.a * raw + self.b))
        return 1.0 / (1.0 + math.exp(-z))


class Calibration(BaseModel):
    frozen: bool = False
    source: str = ""              # dataset, split and checkpoint hashes the numbers came from
    caveat: str = ""              # where the numbers stop being valid; shown on every report
    checkpoints: dict[str, str] = Field(default_factory=dict)   # file in models/ -> first 16 hex of its sha256
    audio_preprocessing: str = ""  # schemas.AUDIO_PREPROCESSING at fitting time
    modalities: dict[Modality, ModalityCalibration] = Field(default_factory=dict)


def load_calibration(path: str | Path) -> Optional[Calibration]:
    p = Path(path)
    return Calibration(**yaml.safe_load(p.read_text(encoding="utf-8"))) if p.is_file() else None


NEEDS = {Modality.VISUAL: ("xception_ft.pt",), Modality.VISUAL_TEMPORAL: ("xception_ft.pt", "bilstm.pt"),
         Modality.AUDIO: ("audio_cnn.pt",), Modality.LIPSYNC: ("lipsync_expert.pth",)}


def matching_weights(cal: Optional[Calibration], models_dir: str | Path) -> tuple[Optional[Calibration], list[str]]:
    """Calibration is only valid for the exact weights and preprocessing it was fitted on. Drop every modality
    whose checkpoint on disk (or audio preprocessing) differs; return the reduced calibration and the names dropped."""
    if cal is None or not cal.checkpoints:
        return cal, []
    have = {}
    for name in cal.checkpoints:
        p = Path(models_dir) / name
        have[name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None
    stale = [m for m in cal.modalities if any(have.get(n) != cal.checkpoints.get(n) for n in NEEDS.get(m, ()))
             or (m is Modality.AUDIO and cal.audio_preprocessing != AUDIO_PREPROCESSING)]
    keep = {m: c for m, c in cal.modalities.items() if m not in stale}
    return cal.model_copy(update={"modalities": keep}), [m.value for m in stale]


def decision_config(base: DecisionConfig, cal: Optional[Calibration]) -> DecisionConfig:
    if cal is None:
        return base
    per = {m: Thresholds(fake=c.fake_threshold, real=c.real_threshold) for m, c in cal.modalities.items()}
    return base.model_copy(update={"thresholds_frozen": cal.frozen, "per_modality": per})


def calibrate(results: list[ModalityResult], cal: Optional[Calibration]) -> list[ModalityResult]:
    if cal is None:
        return results
    out = []
    for r in results:
        c = cal.modalities.get(r.modality)
        if c is None or r.raw_score is None or r.status is Status.UNAVAILABLE:
            out.append(r)
            continue
        score = c.apply(r.raw_score)
        evidence = list(r.evidence)
        # a voice result that cannot vote must not list flagged segments either
        if r.modality in SERIES_KEY and not (r.modality is Modality.AUDIO and r.status is Status.DEGRADED):
            key, kind = SERIES_KEY[r.modality]
            for k, s in enumerate(r.details.get("series", [])):
                # a zero-padded tail chunk scores high on genuine audio and is not part of the clip score
                if not s.get("padded") and c.apply(s["score"]) >= c.fake_threshold:
                    evidence.append(Evidence(
                        id=f"{r.modality.value}-{k}", modality=r.modality, type=kind, t_start=s["t_start"],
                        t_end=s["t_end"], frame_start=s.get("frame"), frame_end=s.get("frame"),
                        measured_value=s["score"], confidence=None, source_model=r.model_id or "",
                        description_key=key, raw_refs={"calibrated_value": round(c.apply(s["score"]), 3),
                                                       "calibrated_threshold": round(c.fake_threshold, 3)}))
        if r.modality is Modality.LIPSYNC:
            evidence = _lipsync_evidence(r, c)
        update = {"calibrated_score": score, "evidence": evidence, "reliability": r.reliability if c.gate else 0.0,
                  "details": {**r.details, "calibration": {**c.model_dump(), "calibrated_score": score}}}
        # lip-sync reports DEGRADED only because its own mismatch threshold is unset; calibration supplies it
        if r.modality is Modality.LIPSYNC and r.status is Status.DEGRADED:
            update.update(status=Status.OK, status_reason=None)
        out.append(r.model_copy(update=update))
    return out


def _lipsync_evidence(r: ModalityResult, c: ModalityCalibration) -> list[Evidence]:
    segs = r.details.get("segments") or []
    if not segs:
        return list(r.evidence)
    n = sum(s["n_windows"] for s in segs)
    mean = {k: sum(s[k] * s["n_windows"] for s in segs) / n for k in ("zero_offset_score", "median_score")}
    best = max(segs, key=lambda s: s["n_windows"])
    refs = {"score_at_zero": round(mean["zero_offset_score"], 3), "median_offset_score": round(mean["median_score"], 3),
            "best_offset": best["best_offset_frames"], "best_offset_ms": round(best["best_offset_ms"], 1),
            "best_score": round(best["zero_offset_score"], 3), "n_windows": n}
    span = (min(s["t_start"] for s in segs), max(s["t_end"] for s in segs))
    out = [Evidence(id="lipsync-summary", modality=r.modality, type="clip_sync", t_start=span[0], t_end=span[1],
                    measured_value=r.raw_score, source_model=r.model_id or "",
                    description_key="lipsync.sync_confidence", raw_refs=refs)]
    for k, s in enumerate(segs):
        if c.apply(s["confidence"]) >= c.fake_threshold:
            out.append(Evidence(id=f"lipsync-{k}", modality=r.modality, type="sync_confidence_low",
                                t_start=s["t_start"], t_end=s["t_end"], frame_start=s["frame_start"],
                                frame_end=s["frame_end"], measured_value=s["confidence"],
                                source_model=r.model_id or "", description_key="lipsync.mismatch",
                                raw_refs={"best_offset_frames": s["best_offset_frames"], "n_windows": s["n_windows"]}))
    return out


def cross_modal(results: list[ModalityResult], cal: Optional[Calibration]) -> Optional[ModalityResult]:
    """Compare the face side with the voice side. Derived from the other results; it never votes."""
    if cal is None:
        return None
    sides = {}
    for name, mods in (("face", (Modality.VISUAL, Modality.VISUAL_TEMPORAL)), ("voice", (Modality.AUDIO,))):
        votes = [(r, cal.modalities[r.modality]) for r in results
                 if r.modality in mods and r.calibrated_score is not None and r.reliability > 0]
        if not votes:
            return ModalityResult(modality=Modality.CROSSMODAL, status=Status.UNAVAILABLE,
                                  status_reason=f"no calibrated, reliable {name} result to compare")
        if any(r.calibrated_score >= c.fake_threshold for r, c in votes):
            sides[name] = "suspicious"
        elif all(r.calibrated_score <= c.real_threshold for r, c in votes):
            sides[name] = "unremarkable"
        else:
            sides[name] = "inconclusive"
    agree = sides["face"] == sides["voice"]
    evidence = []
    if not agree and "suspicious" in sides.values():
        span = [(e.t_start, e.t_end) for r in results for e in r.evidence]
        evidence = [Evidence(id="crossmodal-0", modality=Modality.CROSSMODAL, type="face_voice_disagreement",
                             t_start=min(a for a, _ in span), t_end=max(b for _, b in span), measured_value=1.0,
                             source_model="derived", description_key="crossmodal.disagreement",
                             raw_refs={"face_assessment": sides["face"], "voice_assessment": sides["voice"]})]
    return ModalityResult(modality=Modality.CROSSMODAL, status=Status.OK, evidence=evidence, model_id="derived",
                          score_semantics="Agreement between face-based and voice-based results. Never votes.",
                          details={**sides, "agree": agree})
