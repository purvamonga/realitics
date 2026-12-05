"""Stage 8: rules-based decision. Abstains (UNCERTAIN) unless enough calibrated, reliable, agreeing
modalities exist AND thresholds were validated and frozen. Raw scores never vote."""
from __future__ import annotations

from ..schemas import Decision, Label, Modality, ModalityResult, Status
from .types import Aggregation, DecisionConfig


def decide(results: list[ModalityResult], cfg: DecisionConfig, multiple_faces: bool = False) -> Decision:
    by = {r.modality: r for r in results}
    reasons: list[str] = []
    usable: list[ModalityResult] = []
    missing: list[Modality] = []
    for m in cfg.expected_modalities:
        r = by.get(m)
        if r is None:
            missing.append(m); reasons.append(f"{m.value}: not analyzed")
        elif r.status is Status.UNAVAILABLE:
            missing.append(m); reasons.append(f"{m.value}: unavailable ({r.status_reason})")
        elif r.status is Status.DEGRADED:
            reasons.append(f"{m.value}: degraded, cannot vote ({r.status_reason})")
        elif r.calibrated_score is None:
            reasons.append(f"{m.value}: no calibrated score, cannot vote")
        elif r.reliability < cfg.min_reliability:
            why = f" ({r.status_reason})" if r.status_reason else ""
            reasons.append(f"{m.value}: reliability {r.reliability:.2f} is below {cfg.min_reliability}{why}")
        else:
            usable.append(r)

    def thr(r):
        t = cfg.per_modality.get(r.modality)
        return (t.fake, t.real) if t else (cfg.fake_threshold, cfg.real_threshold)

    fake = [r for r in usable if r.calibrated_score >= thr(r)[0]]
    real = [r for r in usable if r.calibrated_score <= thr(r)[1]]
    unclear = [r for r in usable if r not in fake and r not in real]
    wsum = sum(r.reliability for r in usable)
    fused = sum(r.calibrated_score * r.reliability for r in usable) / wsum if wsum > 0 else None

    def out(label, why=None, evidence=(), extra=""):
        rs = reasons + ([why] if why else [])
        note = (f"Based on {len(usable)} usable modality(ies): {', '.join(r.modality.value for r in usable) or 'none'}. "
                f"Decision thresholds validated and frozen: {'yes' if cfg.thresholds_frozen else 'no'}. "
                "Scores are model outputs, not proof or a probability of manipulation." + extra)
        return Decision(label=label, fused_score=fused, confidence_note=note,
                        contributing_evidence_ids=[e.id for r in evidence for e in r.evidence],
                        uncertainty_reasons=rs if label is Label.UNCERTAIN else [],
                        modalities_used=[r.modality for r in usable], modalities_missing=missing)

    if not cfg.thresholds_frozen:
        return out(Label.UNCERTAIN, "decision thresholds have not been validated and frozen")
    if len(usable) < cfg.min_usable_modalities:
        return out(Label.UNCERTAIN, f"only {len(usable)} usable modality(ies); {cfg.min_usable_modalities} required")
    if fake and real and not cfg.fake_overrides_contradiction:
        return out(Label.UNCERTAIN, "modalities contradict each other: "
                   f"{', '.join(r.modality.value for r in fake)} suggest manipulation, "
                   f"{', '.join(r.modality.value for r in real)} do not")
    if len(fake) >= cfg.min_agreeing_for_fake and (cfg.fake_overrides_contradiction or not real):
        note = f" Raised by: {', '.join(r.modality.value for r in fake)}."
        if real:
            note += f" Not raised by: {', '.join(r.modality.value for r in real)} (they examine different traces)."
        return out(Label.LIKELY_FAKE, evidence=fake, extra=note)
    if real and len(real) == len(usable) and len(real) >= cfg.min_agreeing_for_real:
        if multiple_faces and cfg.uncertain_if_multiple_faces_for_real:
            return out(Label.UNCERTAIN, "multiple faces: only the primary face was analyzed, so the video cannot be called real")
        used = {r.modality for r in real}
        uncovered = [" or ".join(m.value for m in group) for group in cfg.real_coverage if not used & set(group)]
        if uncovered:
            return out(Label.UNCERTAIN, f"cannot call the video real: nothing usable from {'; '.join(uncovered)}")
        return out(Label.LIKELY_REAL)
    return out(Label.UNCERTAIN, "evidence is inconclusive" if unclear or fake else "not enough agreeing modalities")
