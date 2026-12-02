"""Explanation-layer types."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class KBNote(BaseModel):
    id: str
    title: str
    applies_to: list[str]          # Evidence.description_key values, or "*" for all
    tags: list[str] = Field(default_factory=list)
    summary: str                    # one citable sentence; the only text used as background
    body: str = ""


class Statement(BaseModel):
    text: str
    kind: Literal["finding", "background", "limitation"]
    evidence_ids: list[str] = Field(default_factory=list)
    kb_ids: list[str] = Field(default_factory=list)


class Explanation(BaseModel):
    decision_label: str | None = None           # copied from Decision, never generated
    uncertainty_reasons: list[str] = Field(default_factory=list)
    findings: list[Statement] = Field(default_factory=list)
    background: list[Statement] = Field(default_factory=list)
    limitations: list[Statement] = Field(default_factory=list)
    used_fallback: bool = False
    verification_issues: list[str] = Field(default_factory=list)
