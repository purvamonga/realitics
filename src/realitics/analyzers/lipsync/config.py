from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel


class LipSyncConfig(BaseModel):
    checkpoint: str
    wav2lip_repo: str
    device: str = "auto"
    profile: str = "sync"
    crop_fraction: float = 0.65
    face_size: int = 96
    win_frames: int = 5
    mel_steps: int = 16
    max_offset: int = 15
    window_stride_s: float = 0.5
    max_windows: int = 120
    windows_per_batch: int = 8
    segment_s: float = 2.0
    min_windows_per_segment: int = 3
    full_reliability_windows: int = 40
    speech_rms_threshold: float = 0.01
    mismatch_confidence_threshold: Optional[float] = None
    threshold_calibrated: bool = False


def load_config(path: str | Path = "configs/lipsync.yaml") -> LipSyncConfig:
    return LipSyncConfig(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
