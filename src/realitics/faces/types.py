"""Stage 3 types."""
from __future__ import annotations

import bisect
from typing import Optional

from pydantic import BaseModel, Field


class BBox(BaseModel):
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float: return self.x + self.w / 2
    @property
    def cy(self) -> float: return self.y + self.h / 2
    @property
    def area(self) -> float: return max(self.w, 0) * max(self.h, 0)


class RawDetection(BaseModel):
    bbox: BBox
    score: Optional[float] = None
    landmarks: Optional[list[tuple[float, float]]] = None   # 5 points: right eye, left eye, nose, right mouth, left mouth


class FaceQuality(BaseModel):
    size_px: float
    blur: Optional[float] = None
    brightness: Optional[float] = None
    roll_deg: Optional[float] = None
    yaw_proxy: Optional[float] = None
    clipped: bool = False
    usable: bool = True
    reasons: list[str] = Field(default_factory=list)


class FaceDetection(BaseModel):
    frame_index: int
    t: float
    bbox: BBox                            # possibly smoothed
    raw_bbox: BBox                        # as detected
    score: Optional[float] = None
    landmarks: Optional[list[tuple[float, float]]] = None
    quality: Optional[FaceQuality] = None


class FaceTrack(BaseModel):
    id: int
    detections: list[FaceDetection] = Field(default_factory=list)
    coverage: float = 0.0                 # fraction of read sampled frames containing this face
    usable_fraction: float = 0.0          # fraction of its detections that pass the quality checks

    @property
    def mean_size(self) -> float:
        return sum((d.bbox.w * d.bbox.h) ** 0.5 for d in self.detections) / max(len(self.detections), 1)

    def box_at(self, frame_index: int) -> Optional[BBox]:
        """Box for any frame inside the track (linear interpolation between detections); None outside."""
        idx = [d.frame_index for d in self.detections]
        if not idx or frame_index < idx[0] or frame_index > idx[-1]:
            return None
        j = bisect.bisect_left(idx, frame_index)
        if idx[j] == frame_index:
            return self.detections[j].bbox
        a, b = self.detections[j - 1], self.detections[j]
        u = (frame_index - a.frame_index) / (b.frame_index - a.frame_index)
        return BBox(x=a.bbox.x + u * (b.bbox.x - a.bbox.x), y=a.bbox.y + u * (b.bbox.y - a.bbox.y),
                    w=a.bbox.w + u * (b.bbox.w - a.bbox.w), h=a.bbox.h + u * (b.bbox.h - a.bbox.h))


class FaceAnalysis(BaseModel):
    tracks: list[FaceTrack]
    valid_track_ids: list[int]
    primary_track_id: Optional[int] = None
    ambiguous: bool = False               # several prominent faces: the primary choice is a guess
    frames_read: int = 0
    frames_with_face: int = 0


class FaceResult(BaseModel):
    ok: bool
    analysis: Optional[FaceAnalysis] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)


class CropProfile(BaseModel):
    margin: float = 0.3                   # fraction of the box size added on every side
    size: int = 224
    square: bool = True


class DetectorConfig(BaseModel):
    name: str
    model_config = {"extra": "allow"}


class TrackingConfig(BaseModel):
    iou_threshold: float = 0.3
    max_gap_s: float = 1.0
    min_track_detections: int = 2
    smooth_alpha: float = Field(default=1.0, gt=0, le=1)


class SelectionConfig(BaseModel):
    min_track_coverage: float = 0.2
    ambiguity_coverage: float = 0.3


class QualityConfig(BaseModel):
    min_face_px: float = 48
    min_blur: float = 20.0
    min_brightness: float = 30
    max_brightness: float = 230
    max_abs_roll_deg: float = 35
    max_abs_yaw_proxy: float = 0.5
    measure_size: int = 112


class FacesConfig(BaseModel):
    detector: DetectorConfig
    tracking: TrackingConfig
    selection: SelectionConfig
    quality: QualityConfig
    profiles: dict[str, CropProfile]
