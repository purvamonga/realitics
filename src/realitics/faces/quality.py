"""Quality flags for a face. They mark unreliable inputs; they are never evidence of manipulation."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .types import BBox, FaceQuality, QualityConfig, RawDetection


def laplacian_variance(gray: np.ndarray) -> float:
    g = gray.astype(np.float64)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def _roll_yaw(lm) -> tuple[Optional[float], Optional[float]]:
    if not lm or len(lm) < 3:
        return None, None
    (rx, ry), (lx, ly), (nx, _) = lm[0], lm[1], lm[2]          # image-left eye, image-right eye, nose
    dist = math.hypot(lx - rx, ly - ry)
    if dist < 1e-6:
        return None, None
    return math.degrees(math.atan2(ly - ry, lx - rx)), (nx - (rx + lx) / 2) / dist


def assess(det: RawDetection, face_crop: Optional[np.ndarray], frame_size: tuple[int, int],
           cfg: QualityConfig) -> FaceQuality:
    """face_crop: the already-resized crop of this face (BGR/RGB/gray), or None to skip pixel checks."""
    b: BBox = det.bbox
    W, H = frame_size
    size = min(b.w, b.h)
    clipped = b.x < 0 or b.y < 0 or b.x + b.w > W or b.y + b.h > H
    blur = bright = None
    if face_crop is not None:
        gray = face_crop.mean(axis=2) if face_crop.ndim == 3 else face_crop
        blur, bright = laplacian_variance(gray), float(gray.mean())
    roll, yaw = _roll_yaw(det.landmarks)
    reasons = []
    if size < cfg.min_face_px: reasons.append("small face")
    if clipped: reasons.append("face cut by the frame edge")
    if blur is not None and blur < cfg.min_blur: reasons.append("blurry")
    if bright is not None and bright < cfg.min_brightness: reasons.append("too dark")
    if bright is not None and bright > cfg.max_brightness: reasons.append("too bright")
    if roll is not None and abs(roll) > cfg.max_abs_roll_deg: reasons.append("head strongly tilted")
    if yaw is not None and abs(yaw) > cfg.max_abs_yaw_proxy: reasons.append("face turned away")
    return FaceQuality(size_px=size, blur=blur, brightness=bright, roll_deg=roll, yaw_proxy=yaw,
                       clipped=clipped, usable=not reasons, reasons=reasons)
