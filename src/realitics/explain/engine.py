"""Explanation engine: retrieve -> generate -> verify -> (fallback)."""
from __future__ import annotations

from pathlib import Path

import yaml

from ..schemas import Decision, Evidence
from .generator import GENERATORS, Generator, TemplateGenerator
from .kb import load_notes
from .retriever import RETRIEVERS, Retriever
from .types import Explanation, KBNote, Statement
from .verifier import verify


class ExplanationEngine:
    def __init__(self, notes: list[KBNote], retriever: Retriever, generator: Generator,
                 fallback: Generator, banned_phrases: list[str]):
        self.notes, self.retriever = notes, retriever
        self.generator, self.fallback, self.banned = generator, fallback, banned_phrases

    def _run(self, gen: Generator, evidence, retrieved, global_notes):
        """Run one generator. Returns (statements, issues, error). A crashing generator is an
        error to record, never an exception that breaks the report."""
        try:
            stmts = gen.generate(evidence, retrieved, global_notes)
        except Exception as ex:                       # network, parsing, quota, ...
            return [], {}, f"{type(ex).__name__}: {ex}"
        return stmts, verify(stmts, evidence, self.notes, self.banned), None

    def _context(self, evidence):
        retrieved = {e.id: self.retriever.retrieve(e, self.notes) for e in evidence}
        return retrieved, [n for n in self.notes if "*" in n.applies_to]

    def raw(self, evidence: list[Evidence]):
        """Primary generator output before any fallback (used by the faithfulness evaluation)."""
        return self._run(self.generator, evidence, *self._context(evidence))

    def explain(self, evidence: list[Evidence], decision: Decision | None = None) -> Explanation:
        retrieved, global_notes = self._context(evidence)
        stmts, bad, err = self._run(self.generator, evidence, retrieved, global_notes)
        used_fallback, notes_out = False, []
        if (bad or err) and self.generator is not self.fallback:
            if err:
                notes_out.append(f"primary generator failed: {err}")
            stmts, bad, err = self._run(self.fallback, evidence, retrieved, global_notes)
            used_fallback = True
        if err:
            notes_out.append(f"fallback generator failed: {err}")
        report = notes_out + [f"statement {i}: {'; '.join(p)}" for i, p in bad.items()]
        kept: list[Statement] = [s for i, s in enumerate(stmts) if i not in bad]   # never ship unverified text
        return Explanation(
            decision_label=decision.label.value if decision else None,
            uncertainty_reasons=list(decision.uncertainty_reasons) if decision else [],
            findings=[s for s in kept if s.kind == "finding"],
            background=[s for s in kept if s.kind == "background"],
            limitations=[s for s in kept if s.kind == "limitation"],
            used_fallback=used_fallback, verification_issues=report)


def build_engine(config_path: str | Path = "configs/explain.yaml", root: str | Path = ".") -> ExplanationEngine:
    root = Path(root)
    cfg = yaml.safe_load((root / config_path).read_text(encoding="utf-8"))
    tpl = yaml.safe_load((root / cfg["templates"]).read_text(encoding="utf-8"))
    fallback = TemplateGenerator(tpl["templates"], tpl["default"])
    gname = cfg["generator"]["name"]
    gen = fallback if gname == "template" else GENERATORS[gname](**{k: v for k, v in cfg["generator"].items() if k != "name"})
    if hasattr(gen, "attach_base"):
        gen.attach_base(fallback)         # LLM generators reuse template output for non-finding text
    rcfg = {k: v for k, v in cfg["retriever"].items() if k != "name"}
    return ExplanationEngine(load_notes(root / cfg["kb_dir"]), RETRIEVERS[cfg["retriever"]["name"]](**rcfg),
                             gen, fallback, cfg["verifier"]["banned_phrases"])
