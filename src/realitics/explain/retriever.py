"""Retrievers pick background notes for evidence. Swap via config / register_retriever."""
from __future__ import annotations

import re
from typing import Protocol

from ..schemas import Evidence
from .types import KBNote

_TOKEN = re.compile(r"[a-z]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


class Retriever(Protocol):
    def retrieve(self, evidence: Evidence, notes: list[KBNote]) -> list[KBNote]: ...


class KeywordRetriever:
    """Deterministic: notes whose applies_to names the evidence key come first;
    remaining ties are broken by word overlap with the note text."""

    def __init__(self, top_k_per_evidence: int = 2):
        self.k = top_k_per_evidence

    def retrieve(self, evidence: Evidence, notes: list[KBNote]) -> list[KBNote]:
        query = _tokens(f"{evidence.description_key} {evidence.type} {evidence.modality.value}")
        scored = []
        for n in notes:
            if "*" in n.applies_to:
                continue                      # global notes are handled as limitations
            key_match = evidence.description_key in n.applies_to
            overlap = len(query & _tokens(f"{n.title} {n.summary} {' '.join(n.tags)}"))
            if key_match or overlap:
                scored.append((10 * key_match + overlap, n.id, n))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [n for _, _, n in scored[: self.k]]


RETRIEVERS: dict[str, type] = {"keyword": KeywordRetriever}


def register_retriever(name: str):
    def deco(cls):
        RETRIEVERS[name] = cls
        return cls
    return deco
