from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from ..schemas import Modality


class TimelineEntry(BaseModel):
    id: str
    modality: Modality
    description_key: str
    t_start: float
    t_end: float
    evidence_ids: list[str]
    min_value: float
    max_value: float


class Persistence(BaseModel):
    n_events: int
    affected_s: float
    affected_fraction: float          # of the whole video duration
    longest_event_s: float


class CoOccurrence(BaseModel):
    entry_ids: list[str]
    modalities: list[Modality]
    t_start: float
    t_end: float


class Aggregation(BaseModel):
    timeline: list[TimelineEntry] = Field(default_factory=list)
    persistence: dict[Modality, Persistence] = Field(default_factory=dict)
    co_occurrences: list[CoOccurrence] = Field(default_factory=list)


class AggregationConfig(BaseModel):
    merge_gap_s: float = 1.0


class Thresholds(BaseModel):
    fake: float
    real: float


class DecisionConfig(BaseModel):
    thresholds_frozen: bool = False
    fake_threshold: float = 0.7
    real_threshold: float = 0.3
    min_reliability: float = 0.3
    min_usable_modalities: int = 2
    min_agreeing_for_fake: int = 2
    min_agreeing_for_real: int = 2
    uncertain_if_multiple_faces_for_real: bool = True
    fake_overrides_contradiction: bool = False     # True: a reliable fake vote wins; dissent is listed
    # LIKELY_REAL needs one usable modality from EACH group (e.g. a face one and a voice one). [] = no requirement
    real_coverage: list[list[Modality]] = Field(default_factory=list)
    per_modality: dict[Modality, Thresholds] = Field(default_factory=dict)   # filled from calibration
    expected_modalities: list[Modality] = Field(
        default_factory=lambda: [Modality.VISUAL, Modality.TEMPORAL, Modality.AUDIO, Modality.LIPSYNC])


class FusionConfig(BaseModel):
    aggregation: AggregationConfig
    decision: DecisionConfig
