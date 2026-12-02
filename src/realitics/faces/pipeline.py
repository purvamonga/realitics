"""Stage 3: detect, track, assess and select faces on the sampled frames. Never raises."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Optional

import yaml

from ..errors import NoFaceError, RealiticsError
from ..preprocess.types import PreparedMedia
from .geometry import Resizer, cv2_resizer, crop, crop_box
from .quality import assess
from .tracker import build_tracks, smooth
from .types import (BBox, CropProfile, FaceAnalysis, FacesConfig, FaceResult, FaceTrack)


def load_config(path: str | Path = "configs/faces.yaml") -> FacesConfig:
    return FacesConfig(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def analyze_faces(prepared: PreparedMedia, source: Any, detector: Any, cfg: FacesConfig,
                  resizer: Resizer = cv2_resizer) -> FaceResult:
    try:
        return _analyze(prepared, source, detector, cfg, resizer)
    except RealiticsError as ex:
        return FaceResult(ok=False, error_code=ex.code, error_message=str(ex))


def _analyze(prepared, source, detector, cfg: FacesConfig, resizer: Resizer) -> FaceResult:
    refs = {r.index: r for r in prepared.sampled_frames}
    per_frame, read, with_face = [], 0, 0
    qprofile = CropProfile(margin=0.0, size=cfg.quality.measure_size, square=False)
    for idx, frame in source.read(sorted(refs)):                 # streamed: one frame in memory at a time
        read += 1
        H, W = frame.shape[:2]
        dets = []
        for d in detector.detect(frame):
            face = crop(frame, crop_box(d.bbox, qprofile), qprofile.size, resizer)
            dets.append((d, assess(d, face, (W, H), cfg.quality)))
        with_face += bool(dets)
        per_frame.append((refs[idx], dets))
    warnings = []
    if read < len(refs):
        warnings.append(f"{len(refs) - read} of {len(refs)} sampled frames could not be read")
    if read == 0:
        raise NoFaceError("no frames could be read for face detection")

    tracks = [t for t in build_tracks(per_frame, cfg.tracking) if len(t.detections) >= cfg.tracking.min_track_detections]
    out: list[FaceTrack] = []
    for new_id, t in enumerate(tracks):
        t = smooth(t, cfg.tracking.smooth_alpha)
        usable = sum(1 for d in t.detections if d.quality and d.quality.usable)
        out.append(t.model_copy(update={"id": new_id, "coverage": len(t.detections) / read,
                                        "usable_fraction": usable / len(t.detections)}))
    valid = [t for t in out if t.coverage >= cfg.selection.min_track_coverage]
    if not valid:
        raise NoFaceError("no face was found consistently enough to analyze")
    valid.sort(key=lambda t: (-(t.coverage * t.mean_size), t.id))
    ambiguous = len(valid) > 1 and valid[1].coverage >= cfg.selection.ambiguity_coverage
    if ambiguous:
        warnings.append("multiple prominent faces: results describe the primary face only")
    return FaceResult(ok=True, warnings=warnings, analysis=FaceAnalysis(
        tracks=out, valid_track_ids=[t.id for t in valid], primary_track_id=valid[0].id,
        ambiguous=ambiguous, frames_read=read, frames_with_face=with_face))


def iter_track_crops(source: Any, track: FaceTrack, frame_indices: list[int], profile: CropProfile,
                     resizer: Resizer = cv2_resizer) -> Iterator[tuple[int, Any]]:
    """Yield (frame_index, face crop) for frames the track covers (boxes are interpolated between detections)."""
    boxes: dict[int, BBox] = {}
    for i in frame_indices:
        b = track.box_at(i)
        if b is not None:
            boxes[i] = crop_box(b, profile)
    for i, frame in source.read(sorted(boxes)):
        yield i, crop(frame, boxes[i], profile.size, resizer)
