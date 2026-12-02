"""Faithfulness checks. A statement survives only if it is traceable and its
numbers match the cited evidence."""
from __future__ import annotations

import re

from ..schemas import Evidence
from .types import KBNote, Statement

_NUM = re.compile(r"\d+(?:\.\d+)?")


def _candidates(e: Evidence) -> list[float]:
    vals = [e.t_start, e.t_end, e.t_end - e.t_start, e.measured_value, e.threshold, e.confidence]
    return [v for v in vals if v is not None]


def _supported(token: str, cands: list[float]) -> bool:
    d = len(token.split(".")[1]) if "." in token else 0
    return any(abs(round(c, d) - float(token)) < 1e-9 for c in cands)


def verify(statements: list[Statement], evidence: list[Evidence], notes: list[KBNote],
           banned_phrases: list[str]) -> dict[int, list[str]]:
    """Return {statement_index: [issues]} for statements that fail."""
    ev = {e.id: e for e in evidence}
    kb = {n.id: n for n in notes}
    issues: dict[int, list[str]] = {}
    for i, s in enumerate(statements):
        problems: list[str] = []
        low = s.text.lower()
        problems += [f"banned phrase '{p}'" for p in banned_phrases if p in low]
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
