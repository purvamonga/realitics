"""Faithfulness checks. A statement survives only if it is traceable and its
numbers match the cited evidence."""
from __future__ import annotations

import re
from typing import Optional

from ..schemas import Evidence
from .types import ClaimType, KBNote, ResearchClaim, Statement

# Numbers, signed when the minus is not part of a word or id (so "-0.0011" is checked with its sign,
# while "audio-0" contributes only "0").
_NUM = re.compile(r"(?<![\w.\-])-?\d+(?:\.\d+)?")
_RESEARCH_KIND = {"research_support": ClaimType.SUPPORT, "research_limitation": ClaimType.LIMITATION}


def _leaves(x) -> list[float]:
    """Numeric values inside an Evidence.raw_refs structure (the evidence's own measurements)."""
    if isinstance(x, bool):
        return []
    if isinstance(x, (int, float)):
        return [float(x)]
    if isinstance(x, dict):
        return [v for y in x.values() for v in _leaves(y)]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in _leaves(y)]
    return []


def _candidates(e: Evidence) -> list[float]:
    vals = [e.t_start, e.t_end, e.t_end - e.t_start, e.measured_value, e.threshold, e.confidence]
    return [v for v in vals if v is not None] + _leaves(e.raw_refs)


def _supported(token: str, cands: list[float]) -> bool:
    d = len(token.split(".")[1]) if "." in token else 0
    return any(abs(round(c, d) - float(token)) < 1e-9 for c in cands)


def _research_problems(s: Statement, ev: dict, research: Optional[dict[str, ResearchClaim]],
                       eligible: Optional[dict[str, set[str]]], banned_phrases: list[str]) -> list[str]:
    """A research statement must quote exactly one known claim's realitics_interpretation verbatim (so it
    can add no model/video facts or numbers), match that claim's type, and be eligible for every evidence
    item it is attached to. The claim itself (summary, source passage, provenance) stays in the references."""
    if research is None:
        return ["research statement but no research knowledge base is loaded"]
    low = s.text.lower()                       # whole-word match: verbatim research may say e.g. "is faked"
    problems = [f"banned phrase '{p}'" for p in banned_phrases if re.search(rf"\b{re.escape(p)}\b", low)]
    if s.kb_ids:
        problems.append("research statement cites a knowledge-base note")
    if len(s.research_ids) != 1:
        return problems + [f"research statement must cite exactly one research claim, cites {len(s.research_ids)}"]
    rid = s.research_ids[0]
    claim = research.get(rid)
    if claim is None:
        return problems + [f"unknown research id {rid}"]
    if claim.claim_type is not _RESEARCH_KIND[s.kind]:
        problems.append(f"{s.kind} cites a {claim.claim_type.value} claim {rid}")
    if s.text != claim.realitics_interpretation:       # user-facing text is the curated interpretation, verbatim
        problems.append(f"text differs from the interpretation of cited research claim {rid}")
    if not s.evidence_ids:
        problems.append("research statement is not attached to any evidence")
    for x in s.evidence_ids:
        if x not in ev:
            problems.append(f"unknown evidence id {x}")
        elif eligible is not None and rid not in eligible.get(x, set()):
            problems.append(f"research claim {rid} was not retrieved for evidence {x}")
    return problems


def verify(statements: list[Statement], evidence: list[Evidence], notes: list[KBNote],
           banned_phrases: list[str], research: Optional[dict[str, ResearchClaim]] = None,
           eligible: Optional[dict[str, set[str]]] = None) -> dict[int, list[str]]:
    """Return {statement_index: [issues]} for statements that fail.
    research: ResearchClaims by id; eligible: evidence id -> ids of claims retrieved for it."""
    ev = {e.id: e for e in evidence}
    kb = {n.id: n for n in notes}
    issues: dict[int, list[str]] = {}
    for i, s in enumerate(statements):
        problems: list[str] = []
        low = s.text.lower()
        if s.kind in _RESEARCH_KIND:
            problems = _research_problems(s, ev, research, eligible, banned_phrases)
            if problems:
                issues[i] = problems
            continue
        problems += [f"banned phrase '{p}'" for p in banned_phrases if p in low]
        if s.research_ids:
            problems.append(f"{s.kind} statement cites a research claim")
        if s.kind == "finding":
            if not s.evidence_ids:
                problems.append("finding cites no evidence")
            problems += [f"unknown evidence id {x}" for x in s.evidence_ids if x not in ev]
            cited = [ev[x] for x in s.evidence_ids if x in ev]
            text = s.text
            for e in cited:                       # strip names that legitimately contain digits
                for name in (e.source_model, e.type, e.description_key):
                    text = text.replace(name, " ")
            cands = [c for e in cited for c in _candidates(e)]
            problems += [f"number {t} not in cited evidence" for t in _NUM.findall(text)
                         if not _supported(t, cands)]
        else:
            if not s.kb_ids:
                problems.append(f"{s.kind} cites no knowledge-base note")
            problems += [f"unknown kb id {x}" for x in s.kb_ids if x not in kb]
            if _NUM.search(s.text):
                problems.append(f"{s.kind} statement contains a number")
            for x in s.kb_ids:
                if x in kb and s.text != kb[x].summary:
                    problems.append(f"text differs from cited note {x}")
        if problems:
            issues[i] = problems
    return issues
