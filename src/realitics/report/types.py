from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from ..explain.types import Explanation
from ..fusion.types import CoOccurrence, Persistence, TimelineEntry
from ..schemas import Decision, MediaInfo, Modality, ModalityResult


class ForensicReport(BaseModel):
    """Canonical output (report.json). The HTML page is rendered from this and nothing else."""
    schema_version: str = "1"
    pipeline_version: str
    status: Literal["complete", "error"]
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    media_info: Optional[MediaInfo] = None
    warnings: list[str] = Field(default_factory=list)
    modality_results: list[ModalityResult] = Field(default_factory=list)
    modalities_not_run: list[Modality] = Field(default_factory=list)
    decision: Optional[Decision] = None          # None for an error report: failures are not verdicts
    timeline: list[TimelineEntry] = Field(default_factory=list)
    persistence: dict[Modality, Persistence] = Field(default_factory=dict)
    co_occurrences: list[CoOccurrence] = Field(default_factory=list)
    explanation: Optional[Explanation] = None
    config_hash: str = ""
    timings_s: dict[str, float] = Field(default_factory=dict)
