"""Research knowledge base: validated research claims from a JSONL file (one claim per line)."""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from .types import ResearchClaim


class ResearchDataError(ValueError):
    """The research claims file is unreadable or contains invalid records. Lists every problem found."""

    def __init__(self, path: Path, problems: list[str]):
        self.path, self.problems = path, problems
        super().__init__(f"{path.name}: {len(problems)} problem(s):\n" + "\n".join(f"  - {p}" for p in problems))


def _describe(err: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(x) for x in e['loc']) or 'record'}: {e['msg']}" for e in err.errors())


def load_research_claims(path: str | Path = "research_data/research_claims.jsonl") -> list[ResearchClaim]:
    """Read and validate every record. Blank lines are skipped. Raises ResearchDataError naming the line
    (and claim id when known) of each malformed record, invalid record or duplicate id."""
    path = Path(path)
    problems: list[str] = []
    claims: list[ResearchClaim] = []
    first_line: dict[str, int] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as ex:
            problems.append(f"line {n}: malformed JSON ({ex.msg} at column {ex.colno})")
            continue
        if not isinstance(raw, dict):
            problems.append(f"line {n}: expected a JSON object, got {type(raw).__name__}")
            continue
        cid = raw.get("id")
        where = f"line {n}" + (f" (id {cid!r})" if isinstance(cid, str) and cid else "")
        try:
            claim = ResearchClaim.model_validate(raw)
        except ValidationError as ex:
            problems.append(f"{where}: {_describe(ex)}")
            continue
        if claim.id in first_line:
            problems.append(f"{where}: duplicate id, first used on line {first_line[claim.id]}")
            continue
        first_line[claim.id] = n
        claims.append(claim)
    if problems:
        raise ResearchDataError(path, problems)
    return claims


# Source strength: each claim's basis (research_data/research_claim_strength.json) maps to a tier.
# Ranking prefers measured > stated > weak. Deterministic and documented; claims themselves are not changed.
SOURCE_BASIS: dict[str, str] = {
    "own_experiment": "measured",          # result of the paper's own experiment
    "dataset_description": "stated",       # how a dataset was built or selected
    "method_description": "stated",        # how a method works or was designed
    "stated_observation": "stated",        # authors' observation or argued mechanism, not isolated experimentally
    "stated_limitation": "stated",         # authors' own statement of a limitation of their work
    "premise": "weak",                     # motivating premise or belief
    "future_work": "weak",                 # something left untested
    "second_hand": "weak",                 # reports another paper's result or argument
    "small_qualitative": "weak",           # qualitative analysis of very few examples
    "speculation": "weak",                 # offered as a possible reason
    "unvalidated_assertion": "weak",       # asserted without a supporting comparison
}
STRENGTH_ORDER = {"measured": 0, "stated": 1, "weak": 2}


def load_source_strength(path: str | Path, claim_ids: set[str]) -> dict[str, str]:
    """Return claim id -> basis. Every claim must be classified exactly once with a known basis."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8")).get("claims", {})
    problems = [f"unknown basis {b!r} for {i}" for i, b in raw.items() if b not in SOURCE_BASIS]
    problems += [f"claim {i} has no source-strength basis" for i in sorted(claim_ids - set(raw))]
    problems += [f"basis given for unknown claim {i}" for i in sorted(set(raw) - claim_ids)]
    if problems:
        raise ResearchDataError(path, problems)
    return dict(raw)
