"""Box and crop geometry (pure) plus a numpy-only crop. Resizing is injected (cv2 in production)."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .types import BBox, CropProfile

Resizer = Callable[[np.ndarray, int], np.ndarray]      # (image, size) -> size x size image


def cv2_resizer(img: np.ndarray, size: int) -> np.ndarray:
    import cv2                                         # default interpolation (bilinear), as in the SyncNet notebook
    return cv2.resize(img, (size, size))


def iou(a: BBox, b: BBox) -> float:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2, y2 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def crop_box(b: BBox, profile: CropProfile) -> BBox:
    """Box to cut out: expanded by the margin, optionally made square around the same centre."""
    w, h = b.w * (1 + 2 * profile.margin), b.h * (1 + 2 * profile.margin)
    if profile.square:
        w = h = max(w, h)
    return BBox(x=b.cx - w / 2, y=b.cy - h / 2, w=w, h=h)


def crop(frame: np.ndarray, box: BBox, size: int, resize: Resizer = cv2_resizer) -> np.ndarray:
    """Cut `box` out of `frame`. Parts outside the frame are filled with black so the face stays
    centred at a constant scale; then resize to size x size."""
    x0, y0 = round(box.x), round(box.y)
    x1, y1 = max(x0 + 1, round(box.x + box.w)), max(y0 + 1, round(box.y + box.h))
    H, W = frame.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0) + frame.shape[2:], dtype=frame.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return resize(out, size)
