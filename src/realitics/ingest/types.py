"""Ingestion result types."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from ..schemas import MediaInfo, Modality


class IngestResult(BaseModel):
    """Either a validated MediaInfo or a structured failure. Never a verdict."""
    ok: bool
    media: Optional[MediaInfo] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    # which modalities can be analyzed, with the reason when they cannot
    unavailable: dict[Modality, str] = Field(default_factory=dict)


class IngestConfig(BaseModel):
    allowed_extensions: list[str]
    max_size_mb: float
    min_duration_s: float
    warn_duration_s: float
    max_duration_s: float
    min_width: int
    min_height: int
    warn_width: int
    ffprobe_bin: str = "ffprobe"
    ffprobe_timeout_s: float = 30
