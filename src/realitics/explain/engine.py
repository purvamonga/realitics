"""Explanation engine: retrieve -> generate -> verify -> (fallback), then attach research context.

Research context is added after the model explanation is final. Each research statement is the cited
ResearchClaim's realitics_interpretation, verbatim; the claim, its source passage and provenance travel in
research_references. Research statements are verified separately and never change findings, scores or the decision.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

from ..schemas import Decision, Evidence
from . import research_selection
from .generator import GENERATORS, Generator, TemplateGenerator
from .kb import load_notes
from .research_kb import SOURCE_BASIS, load_research_claims, load_source_strength
from .research_retriever import ResearchRetriever
from .retriever import RETRIEVERS, Retriever
from .types import Explanation, KBNote, ResearchClaim, Statement
from .verifier import verify


class ExplanationEngine:
    def __init__(self, notes: list[KBNote], retriever: Retriever, generator: Generator,
                 fallback: Generator, banned_phrases: list[str], research: Optional[ResearchRetriever] = None,
                 research_unavailable: Optional[str] = None, max_support: int = 3, max_limitation: int = 3):
        self.notes, self.retriever = notes, retriever
        self.generator, self.fallback, self.banned = generator, fallback, banned_phrases
        self.research, self.research_unavailable = research, research_unavailable
        self.max_support, self.max_limitation = max_support, max_limitation
        self.research_claims: dict[str, ResearchClaim] = {c.id: c for c in research.claims} if research else {}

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

    def research_statements(self, evidence: list[Evidence]):
        """Selected research context as statements. Evidence sharing a description_key shares one context
        (retrieval reads only metadata, never scores). Returns (statements, eligible, notes), where
        eligible maps evidence id -> ids of every claim retrieved for it."""
        groups: dict[str, list[Evidence]] = {}
        for e in evidence:
            groups.setdefault(e.description_key, []).append(e)
        stmts, eligible, notes = [], {}, []
        for key, evs in groups.items():
            ids = [e.id for e in evs]
            ctx = self.research.retrieve(evs[0])
            candidates = {r.claim.id for r in ctx.support + ctx.limitation + ctx.other}
            eligible.update({x: candidates for x in ids})
            if ctx.unmapped_reason:
                notes.append(f"{', '.join(ids)}: {ctx.unmapped_reason}")
                continue
            sel = research_selection.select_context(ctx, self.max_support, self.max_limitation)
            for kind, chosen in (("research_support", sel.support), ("research_limitation", sel.limitation)):
                stmts += [Statement(text=s.retrieved.claim.realitics_interpretation, kind=kind, evidence_ids=ids,
                                    research_ids=[s.retrieved.claim.id]) for s in chosen]
        return stmts, eligible, notes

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
        out = Explanation(
            decision_label=decision.label.value if decision else None,
            uncertainty_reasons=list(decision.uncertainty_reasons) if decision else [],
            findings=[s for s in kept if s.kind == "finding"],
            background=[s for s in kept if s.kind == "background"],
            limitations=[s for s in kept if s.kind == "limitation"],
            used_fallback=used_fallback, verification_issues=report)
        self._attach_research(out, evidence)
        return out

    def _attach_research(self, out: Explanation, evidence: list[Evidence]) -> None:
        """Add verified research context. Any failure leaves the model explanation untouched."""
        if not evidence:
            return
        if self.research is None:
            if self.research_unavailable:
                out.research_notes.append(f"research context unavailable: {self.research_unavailable}")
            return
        try:
            rstmts, eligible, notes = self.research_statements(evidence)
        except Exception as ex:                       # research must never break the explanation
            out.research_notes.append(f"research context failed: {type(ex).__name__}: {ex}")
            return
        out.research_notes += notes
        rbad = verify(rstmts, evidence, self.notes, self.banned, self.research_claims, eligible)
        out.verification_issues += [f"research statement {i}: {'; '.join(p)}" for i, p in rbad.items()]
        kept = [s for i, s in enumerate(rstmts) if i not in rbad]
        out.research_support = [s for s in kept if s.kind == "research_support"]
        out.research_limitations = [s for s in kept if s.kind == "research_limitation"]
        cited = dict.fromkeys(rid for s in kept for rid in s.research_ids)
        out.research_references = [self.research_claims[rid] for rid in cited]
        basis = self.research.basis or {}
        out.research_strength = {rid: SOURCE_BASIS[basis[rid]] for rid in cited if rid in basis}


def _load_research(root: Path, rcfg: Optional[dict]):
    if not rcfg:
        return None, None
    try:
        claims = load_research_claims(root / rcfg["claims"])
        basis = load_source_strength(root / rcfg["strength"], {c.id for c in claims}) if rcfg.get("strength") else None
        return ResearchRetriever(claims, basis), None
    except Exception as ex:                           # missing or invalid file: explain without research
        return None, f"{type(ex).__name__}: {ex}"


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
    research, unavailable = _load_research(root, cfg.get("research"))
    limits = {k: cfg["research"][k] for k in ("max_support", "max_limitation") if k in (cfg.get("research") or {})}
    return ExplanationEngine(load_notes(root / cfg["kb_dir"]), RETRIEVERS[cfg["retriever"]["name"]](**rcfg),
                             gen, fallback, cfg["verifier"]["banned_phrases"], research, unavailable, **limits)
