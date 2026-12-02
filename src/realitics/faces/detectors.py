"""Face detector adapters behind one interface. Add a detector with @register_detector."""
from __future__ import annotations

import os
from typing import Any, Protocol

from ..errors import ModelLoadError, ToolMissingError
from .types import BBox, DetectorConfig, RawDetection


class FaceDetector(Protocol):
    def detect(self, frame: Any) -> list[RawDetection]: ...


def _cv2():
    try:
        import cv2
        return cv2
    except ImportError as ex:
        raise ToolMissingError("opencv-python is required for face detection") from ex


class HaarDetector:
    """OpenCV's bundled Haar cascade: zero setup, no landmarks, no scores. A baseline only."""

    def __init__(self, scale_factor=1.1, min_neighbors=5, min_size=40, **_):
        cv2 = _cv2()
        self.cv2, self.sf, self.mn, self.ms = cv2, scale_factor, min_neighbors, min_size
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.cascade.empty():
            raise ModelLoadError("could not load the Haar cascade")

    def detect(self, frame):
        gray = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=self.sf, minNeighbors=self.mn,
                                              minSize=(self.ms, self.ms))
        return [RawDetection(bbox=BBox(x=float(x), y=float(y), w=float(w), h=float(h))) for x, y, w, h in boxes]


class YuNetDetector:
    """OpenCV YuNet (cv2.FaceDetectorYN): gives scores and 5 landmarks. Needs an ONNX model file."""

    def __init__(self, model_path="", score_threshold=0.7, nms_threshold=0.3, top_k=20, **_):
        if not model_path or not os.path.isfile(model_path):
            raise ModelLoadError("YuNet model file not found; set detector.model_path in configs/faces.yaml")
        cv2 = _cv2()
        if not hasattr(cv2, "FaceDetectorYN"):
            raise ToolMissingError("this OpenCV build has no FaceDetectorYN; upgrade opencv-python")
        self.det = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_threshold, nms_threshold, top_k)

    def detect(self, frame):
        h, w = frame.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(frame)
        out = []
        for f in (faces if faces is not None else []):
            lm = [(float(f[4 + 2 * i]), float(f[5 + 2 * i])) for i in range(5)]
            out.append(RawDetection(bbox=BBox(x=float(f[0]), y=float(f[1]), w=float(f[2]), h=float(f[3])),
                                    score=float(f[14]), landmarks=lm))
        return out


DETECTORS: dict[str, type] = {"haar": HaarDetector, "yunet": YuNetDetector}


def register_detector(name: str):
    def deco(cls):
        DETECTORS[name] = cls
        return cls
    return deco


def build_detector(cfg: DetectorConfig) -> FaceDetector:
    params = {k: v for k, v in cfg.model_dump().items() if k != "name"}
    if cfg.name not in DETECTORS:
        raise ModelLoadError(f"unknown face detector '{cfg.name}'; available: {sorted(DETECTORS)}")
    return DETECTORS[cfg.name](**params)
