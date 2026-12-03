"""Explanation-layer types."""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class KBNote(BaseModel):
    id: str
    title: str
    applies_to: list[str]          # Evidence.description_key values, or "*" for all
    tags: list[str] = Field(default_factory=list)
    summary: str                    # one citable sentence; the only text used as background
    body: str = ""


class Statement(BaseModel):
    text: str
    kind: Literal["finding", "background", "limitation", "research_support", "research_limitation"]
    evidence_ids: list[str] = Field(default_factory=list)   # for research_*: the evidence this context is for
    kb_ids: list[str] = Field(default_factory=list)
    research_ids: list[str] = Field(default_factory=list)   # research_*: exactly one ResearchClaim id


class Explanation(BaseModel):
    decision_label: str | None = None           # copied from Decision, never generated
    uncertainty_reasons: list[str] = Field(default_factory=list)
    findings: list[Statement] = Field(default_factory=list)
    background: list[Statement] = Field(default_factory=list)
    limitations: list[Statement] = Field(default_factory=list)
    used_fallback: bool = False
    verification_issues: list[str] = Field(default_factory=list)
    # Research context: separate from model evidence, never a vote, never changes scores or the decision.
    research_support: list[Statement] = Field(default_factory=list)
    research_limitations: list[Statement] = Field(default_factory=list)
    research_references: list["ResearchClaim"] = Field(default_factory=list)   # provenance of cited claims
    research_notes: list[str] = Field(default_factory=list)                    # e.g. research unavailable
    research_strength: dict[str, str] = Field(default_factory=dict)            # claim id -> measured/stated/weak


class ClaimType(str, Enum):
    SUPPORT = "SUPPORT"          # why a detected signal may be meaningful
    LIMITATION = "LIMITATION"    # why it may be unreliable, non-conclusive or have other explanations
    BACKGROUND = "BACKGROUND"
    METHOD = "METHOD"
    DATASET = "DATASET"


ResearchModality = Literal["visual", "temporal", "audio", "lipsync", "cross_modal", "multimodal", "xai"]
DescriptionKey = Literal["visual.face_artifact", "temporal.instability", "audio.synthetic_speech", "lipsync.mismatch"]


class ResearchClaim(BaseModel):
    """One research finding from a paper (research_data/research_claims.jsonl). Context for model
    evidence only: a claim is never evidence that a specific video is manipulated.
    Every field must be present (nullable ones as null); unknown fields are rejected."""
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    modality: ResearchModality
    evidence_type: str = Field(min_length=1)
    description_keys: list[DescriptionKey]   # Evidence.description_key values it may explain; [] = none
    claim_type: ClaimType
    source_text: str = Field(min_length=1)   # verbatim passage from the paper
    claim: str = Field(min_length=1)         # faithful summary of source_text
    realitics_interpretation: str = Field(min_length=1)
    conditions: Optional[str]
    datasets: list[str]
    manipulation_types: list[str]
    paper_title: str = Field(min_length=1)
    authors: list[str] = Field(min_length=1)
    year: Optional[int] = Field(ge=1900, le=2100)
    venue: Optional[str]
    section: Optional[str]
    page: Optional[int] = Field(ge=1)        # 1-based PDF page index
    doi: Optional[str]
    source_url: Optional[str]


class RetrievedClaim(BaseModel):
    """A research claim retrieved for one Evidence item, with the trace of why it was selected."""
    claim: ResearchClaim
    matched_via: list[str]       # e.g. ["description_key:visual.face_artifact", "evidence_type:sync"]
    rank_reason: str             # the metadata that decided its position, in order of precedence
    overlap_group: str           # claim.evidence_type: claims sharing it make the same point
    source_basis: Optional[str] = None      # e.g. own_experiment, premise (research_claim_strength.json)
    source_strength: Optional[str] = None   # measured > stated > weak


class ResearchContext(BaseModel):
    """Research context for one Evidence item. Context only: never evidence about the analysed video
    and never a vote toward REAL or FAKE. Several claims in one overlap_group are one point, not
    independent confirmation; distinct_*_points counts the groups."""
    evidence_id: str
    evidence_key: str
    research_keys: list[str] = Field(default_factory=list)
    support: list[RetrievedClaim] = Field(default_factory=list)
    limitation: list[RetrievedClaim] = Field(default_factory=list)
    other: list[RetrievedClaim] = Field(default_factory=list)      # METHOD, DATASET, BACKGROUND
    distinct_support_points: int = 0
    distinct_limitation_points: int = 0
    unmapped_reason: Optional[str] = None


class SelectedClaim(BaseModel):
    """A research claim chosen for explanation, with its retrieval trace and why it was chosen."""
    retrieved: RetrievedClaim                # claim (with paper, page, source_text), matched_via, rank_reason
    candidate_rank: int                      # 1-based position in the retriever's ranked list
    selection_reason: str
    repeats_overlap_group: bool = False      # True only when no unrepresented group was left to choose


class SelectedResearchContext(BaseModel):
    """A concise subset of a ResearchContext. Context only: never a vote toward REAL or FAKE."""
    evidence_id: str
    evidence_key: str
    research_keys: list[str] = Field(default_factory=list)
    support: list[SelectedClaim] = Field(default_factory=list)
    limitation: list[SelectedClaim] = Field(default_factory=list)
    support_candidates: int = 0
    limitation_candidates: int = 0
    unmapped_reason: Optional[str] = None


Explanation.model_rebuild()      # resolves the forward reference to ResearchClaim
