"""Stage 2 types."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, PositiveFloat, PositiveInt

from ..schemas import MediaInfo


class FrameSamplingConfig(BaseModel):
    mode: Literal["all", "every_nth", "target_fps", "uniform_count"]
    value: PositiveFloat = 1
    max_frames: PositiveInt = 300


class AudioConfig(BaseModel):
    sample_rate: PositiveInt = 16000
    channels: PositiveInt = 1
    segment_length_s: PositiveFloat = 3.0
    segment_hop_s: PositiveFloat = 3.0
    min_last_segment_s: float = Field(default=1.0, ge=0)
    av_duration_tolerance_s: float = 0.5


class PreprocessConfig(BaseModel):
    frames: FrameSamplingConfig
    audio: AudioConfig
    ffmpeg_bin: str = "ffmpeg"
    ffmpeg_timeout_s: float = 300


class FrameRef(BaseModel):
    index: int
    t: float                       # seconds = index / fps


class AudioSegment(BaseModel):
    index: int
    t_start: float
    t_end: float
    partial: bool = False          # shorter than the nominal length (analyzers must pad)


class PreparedMedia(BaseModel):
    media: MediaInfo
    work_dir: str
    audio_path: Optional[str] = None
    audio_sample_rate: Optional[int] = None
    audio_duration_s: Optional[float] = None
    sampled_frames: list[FrameRef] = Field(default_factory=list)
    audio_segments: list[AudioSegment] = Field(default_factory=list)


class PreprocessResult(BaseModel):
    ok: bool
    prepared: Optional[PreparedMedia] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
