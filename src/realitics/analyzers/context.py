"""Everything an analyzer may need, assembled once by the pipeline (stages 1-3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ..faces.types import FaceAnalysis
from ..preprocess.types import PreparedMedia


@dataclass
class AnalysisContext:
    prepared: PreparedMedia
    frame_source: Any                          # has .read(indices) -> (index, BGR frame)
    faces: Optional[FaceAnalysis] = None       # None when no usable face was found
    face_error: Optional[str] = None           # reason, e.g. "no face was found consistently enough"
