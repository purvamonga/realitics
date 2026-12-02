"""Greedy IoU tracker over the sampled frames (deterministic) and optional box smoothing."""
from __future__ import annotations

from ..preprocess.types import FrameRef
from .geometry import iou
from .types import BBox, FaceDetection, FaceTrack, RawDetection, TrackingConfig


def build_tracks(per_frame: list[tuple[FrameRef, list[tuple[RawDetection, object]]]],
                 cfg: TrackingConfig) -> list[FaceTrack]:
    """per_frame: (frame, [(detection, quality)]) in time order. A detection joins the track whose last
    box overlaps it most (IoU >= threshold, track seen within max_gap_s); otherwise it starts a new track."""
    tracks: list[FaceTrack] = []
    for ref, dets in per_frame:
        active = [t for t in tracks if ref.t - t.detections[-1].t <= cfg.max_gap_s]
        pairs = sorted(((iou(t.detections[-1].raw_bbox, d.bbox), ti, di)
                        for ti, t in enumerate(active) for di, (d, _) in enumerate(dets)),
                       key=lambda p: (-p[0], p[1], p[2]))
        used_t, used_d, assign = set(), set(), {}
        for score, ti, di in pairs:
            if score < cfg.iou_threshold:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti); used_d.add(di); assign[di] = active[ti]
        for di, (d, q) in enumerate(dets):
            tr = assign.get(di)
            if tr is None:
                tr = FaceTrack(id=len(tracks)); tracks.append(tr)
            tr.detections.append(FaceDetection(frame_index=ref.index, t=ref.t, bbox=d.bbox, raw_bbox=d.bbox,
                                               score=d.score, landmarks=d.landmarks, quality=q))
    return tracks


def smooth(track: FaceTrack, alpha: float) -> FaceTrack:
    """Exponential smoothing of centre and size. alpha = 1 returns the track unchanged."""
    if alpha >= 1 or len(track.detections) < 2:
        return track
    out, prev = [], None
    for d in track.detections:
        b = d.raw_bbox
        cur = (b.cx, b.cy, b.w, b.h) if prev is None else tuple(
            alpha * c + (1 - alpha) * p for c, p in zip((b.cx, b.cy, b.w, b.h), prev))
        prev = cur
        out.append(d.model_copy(update={"bbox": BBox(x=cur[0] - cur[2] / 2, y=cur[1] - cur[3] / 2, w=cur[2], h=cur[3])}))
    return track.model_copy(update={"detections": out})
