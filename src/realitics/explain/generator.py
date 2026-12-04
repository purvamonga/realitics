"""Generators turn evidence + retrieved notes into Statements.
The template generator is the faithful baseline; an LLM generator can be
registered later and is always verified (and falls back to templates)."""
from __future__ import annotations

import math
from typing import Protocol

from ..schemas import Evidence
from .types import KBNote, Statement


class Generator(Protocol):
    def generate(self, evidence: list[Evidence], retrieved: dict[str, list[KBNote]],
                 global_notes: list[KBNote]) -> list[Statement]: ...


def fmt(v: float) -> str:
    """Two decimals, but keep two significant figures for small non-zero values (-0.0011, not -0.00)."""
    if v == 0 or abs(v) >= 0.01:
        return f"{v:.2f}"
    return f"{v:.{1 - math.floor(math.log10(abs(v)))}f}"


def _ref_text(v: float) -> str:
    """Raw-ref measurement: integer-valued numbers without decimals (counts, frames, fps), others via fmt."""
    return str(int(v)) if float(v).is_integer() else fmt(v)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _extra_fields(refs: dict) -> dict:
    """Template fields from Evidence.raw_refs measurements (adapter output). Only measured values; absent
    keys stay absent, so a template that needs them falls back to the default template."""
    out = {k: _ref_text(v) for k, v in refs.items() if _num(v)}
    for k in ("face_assessment", "voice_assessment"):          # closed vocabulary from fusion.cross_modal
        if refs.get(k) in ("suspicious", "unremarkable", "inconclusive"):
            out[k] = refs[k]
    peak = refs.get("highest_scoring_segment")
    if isinstance(peak, dict) and all(_num(peak.get(k)) for k in ("start", "end", "fake_score")):
        out.update(peak_start=f"{peak['start']:.2f}", peak_end=f"{peak['end']:.2f}", peak_score=fmt(peak["fake_score"]))
    gaps = refs.get("face_gaps")
    if isinstance(gaps, list):
        parts = [f"between {a:.2f} s and {b:.2f} s" for a, b in gaps]
        out["face_gaps_text"] = ("; no face was detected in the sampled frames " + " and ".join(parts)) if parts else ""
    return out


def _fields(e: Evidence) -> dict:
    conf = f"model confidence {e.confidence:.2f}" if e.confidence is not None else "no model confidence reported"
    base = dict(modality=e.modality.value, type=e.type, t_start=f"{e.t_start:.2f}", t_end=f"{e.t_end:.2f}",
                duration=f"{e.t_end - e.t_start:.2f}", measured_value=fmt(e.measured_value),
                threshold="" if e.threshold is None else fmt(e.threshold),
                confidence_text=conf, source_model=e.source_model)
    return {**_extra_fields(e.raw_refs), **base}


class TemplateGenerator:
    """Template per '<description_key>:<type>' or '<description_key>', else the default template.
    A template whose measurement fields are missing from the evidence falls back to the default."""

    def __init__(self, templates: dict[str, str], default: str):
        self.templates, self.default = templates, default

    def _text(self, e: Evidence) -> str:
        f = _fields(e)
        tpl = self.templates.get(f"{e.description_key}:{e.type}") or self.templates.get(e.description_key, self.default)
        try:
            return tpl.format(**f)
        except KeyError:
            return self.default.format(**f)

    def generate(self, evidence, retrieved, global_notes):
        out: list[Statement] = []
        for e in evidence:
            out.append(Statement(text=self._text(e), kind="finding", evidence_ids=[e.id]))
        seen: set[str] = set()
        for e in evidence:
            for n in retrieved.get(e.id, []):
                if n.id not in seen:
                    seen.add(n.id)
                    out.append(Statement(text=n.summary, kind="background", kb_ids=[n.id]))
        for n in global_notes:
            out.append(Statement(text=n.summary, kind="limitation", kb_ids=[n.id]))
        return out


GENERATORS: dict[str, type] = {"template": TemplateGenerator}


def register_generator(name: str):
    def deco(cls):
        GENERATORS[name] = cls
        return cls
    return deco
