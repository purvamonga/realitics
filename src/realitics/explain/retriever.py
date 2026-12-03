"""Retrievers pick background notes for evidence. Swap via config / register_retriever."""
from __future__ import annotations

import re
from typing import Protocol

from ..schemas import Evidence
from .research_retriever import KEY_MAP
from .types import KBNote

_TOKEN = re.compile(r"[a-z]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


class Retriever(Protocol):
    def retrieve(self, evidence: Evidence, notes: list[KBNote]) -> list[KBNote]: ...


class KeywordRetriever:
    """Deterministic. A note matches by key when its applies_to names the evidence key or one of the keys it
    maps to (research_retriever.KEY_MAP, e.g. visual_temporal.fake_score -> visual.* and temporal.*). When any
    note matches by key, only key-matching notes are eligible, ranked by word overlap; word overlap alone is
    used only for keys no note names (so generic words like "score" cannot pull in other modalities' notes)."""

    def __init__(self, top_k_per_evidence: int = 2):
        self.k = top_k_per_evidence

    def retrieve(self, evidence: Evidence, notes: list[KBNote]) -> list[KBNote]:
        query = _tokens(f"{evidence.description_key} {evidence.type} {evidence.modality.value}")
        keys = {evidence.description_key, *KEY_MAP.get(evidence.description_key, ())}
        candidates = [n for n in notes if "*" not in n.applies_to]       # global notes are handled as limitations
        if any(keys & set(n.applies_to) for n in candidates):
            candidates = [n for n in candidates if keys & set(n.applies_to)]
        scored = []
        for n in candidates:
            key_match = bool(keys & set(n.applies_to))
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
