"""Generators turn evidence + retrieved notes into Statements.
The template generator is the faithful baseline; an LLM generator can be
registered later and is always verified (and falls back to templates)."""
from __future__ import annotations

from typing import Protocol

from ..schemas import Evidence
from .types import KBNote, Statement


class Generator(Protocol):
    def generate(self, evidence: list[Evidence], retrieved: dict[str, list[KBNote]],
                 global_notes: list[KBNote]) -> list[Statement]: ...


def _fields(e: Evidence) -> dict:
    conf = f"model confidence {e.confidence:.2f}" if e.confidence is not None else "no model confidence reported"
    return dict(modality=e.modality.value, type=e.type, t_start=f"{e.t_start:.2f}", t_end=f"{e.t_end:.2f}",
                duration=f"{e.t_end - e.t_start:.2f}", measured_value=f"{e.measured_value:.2f}",
                threshold="" if e.threshold is None else f"{e.threshold:.2f}",
                confidence_text=conf, source_model=e.source_model)


class TemplateGenerator:
    def __init__(self, templates: dict[str, str], default: str):
        self.templates, self.default = templates, default

    def generate(self, evidence, retrieved, global_notes):
        out: list[Statement] = []
        for e in evidence:
            tpl = self.templates.get(e.description_key, self.default)
            out.append(Statement(text=tpl.format(**_fields(e)), kind="finding", evidence_ids=[e.id]))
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
