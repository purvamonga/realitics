"""Frame sampling (pure) and frame access (lazy, OpenCV, BGR like the SyncNet notebook)."""
from __future__ import annotations

from typing import Any, Callable, Iterable, Iterator, Optional

from ..errors import CorruptMediaError, ToolMissingError
from .types import FrameRef, FrameSamplingConfig


def sample_frames(n_frames: Optional[int], fps: Optional[float], cfg: FrameSamplingConfig) -> list[FrameRef]:
    """Choose frame indices; every frame keeps its timestamp t = index / fps."""
    if not n_frames or n_frames <= 0 or not fps:
        return []
    n = n_frames
    if cfg.mode == "all":
        idx = list(range(n))
    elif cfg.mode == "every_nth":
        idx = list(range(0, n, max(1, int(cfg.value))))
    elif cfg.mode == "target_fps":
        count = int((n - 1) / fps * cfg.value) + 1
        idx = [min(n - 1, round(k * fps / cfg.value)) for k in range(count)]
    else:                                                    # uniform_count
        k = min(int(cfg.value), n)
        idx = [0] if k == 1 else [round(i * (n - 1) / (k - 1)) for i in range(k)]
    idx = list(dict.fromkeys(idx))                           # dedupe, keep order
    if len(idx) > cfg.max_frames:
        m = cfg.max_frames
        idx = [idx[0]] if m == 1 else [idx[round(i * (len(idx) - 1) / (m - 1))] for i in range(m)]
        idx = list(dict.fromkeys(idx))
    return [FrameRef(index=i, t=i / fps) for i in idx]


class OpenCVFrameSource:
    """Sequential, lazy frame reader. Nothing is held in memory beyond what the caller keeps."""

    def __init__(self, path: str, cap_factory: Optional[Callable[[str], Any]] = None):
        self.path, self._factory = path, cap_factory

    def _open(self):
        if self._factory:
            return self._factory(self.path)
        try:
            import cv2
        except ImportError as ex:
            raise ToolMissingError("opencv-python is required to read frames") from ex
        return cv2.VideoCapture(self.path)

    def read(self, indices: Iterable[int]) -> Iterator[tuple[int, Any]]:
        """Yield (index, BGR frame) for the requested indices that exist, in increasing order."""
        wanted = sorted(set(indices))
        if not wanted:
            return
        cap = self._open()
        try:
            if not cap.isOpened():
                raise CorruptMediaError("could not open video for frame reading")
            last, i, w = wanted[-1], 0, 0
            while i <= last:
                ok, frame = cap.read()
                if not ok:
                    break                                    # fewer frames than the probe estimated
                if i == wanted[w]:
                    yield i, frame
                    w += 1
                i += 1
        finally:
            cap.release()
