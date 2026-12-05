"""Core data contracts (see docs/architecture.md section 3).

Every explanation must trace to an Evidence record. Scores keep raw and
calibrated values separate: raw model confidence is not the probability
that a video is manipulated.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# Version of the audio preprocessing in nets.py. A calibration fitted under another version is not applied.
AUDIO_PREPROCESSING = "v3: frames under -45 dBFS removed, chunk rms -20 dBFS, noise floor 60 dB below, mel top_db 80"


class Modality(str, Enum):
    VISUAL = "visual"
    TEMPORAL = "temporal"
    AUDIO = "audio"
    LIPSYNC = "lipsync"
    CROSSMODAL = "crossmodal"
    VISUAL_TEMPORAL = "visual_temporal"   # one combined visual + temporal model (Xception + BiLSTM); not separable


class Status(str, Enum):
    OK = "OK"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


class Label(str, Enum):
    LIKELY_FAKE = "LIKELY_FAKE"
    LIKELY_REAL = "LIKELY_REAL"
    UNCERTAIN = "UNCERTAIN"


class MediaInfo(BaseModel):
    path: str
    sha256: str
    duration_s: float
    fps: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    has_audio: bool = False
    n_frames: Optional[int] = None


class Evidence(BaseModel):
    id: str
    modality: Modality
    type: str
    t_start: float
    t_end: float
    frame_start: Optional[int] = None
    frame_end: Optional[int] = None
    measured_value: float
    threshold: Optional[float] = None
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    source_model: str
    description_key: str
    raw_refs: dict = Field(default_factory=dict)


class ModalityResult(BaseModel):
    modality: Modality
    status: Status
    status_reason: Optional[str] = None
    raw_score: Optional[float] = None
    calibrated_score: Optional[float] = Field(default=None, ge=0, le=1)
    reliability: float = Field(default=0.0, ge=0, le=1)
    evidence: list[Evidence] = Field(default_factory=list)
    model_id: Optional[str] = None
    score_semantics: Optional[str] = None      # what raw_score means, incl. orientation (higher = ... )
    details: dict = Field(default_factory=dict)  # modality-specific measurements (segments, counts, skips)


class Decision(BaseModel):
    label: Label
    fused_score: Optional[float] = None
    confidence_note: str = ""
    contributing_evidence_ids: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    modalities_used: list[Modality] = Field(default_factory=list)
    modalities_missing: list[Modality] = Field(default_factory=list)
