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
