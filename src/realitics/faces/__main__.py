"""Smoke test (needs opencv + ffmpeg, e.g. on Kaggle):
   python -m realitics.faces <video> <work_dir>
Prints the face analysis and saves a few crops of the primary face to <work_dir>/crops for visual inspection."""
import os
import sys

from ..ingest import ingest, load_config as load_ingest
from ..preprocess import OpenCVFrameSource, load_config as load_pre, prepare
from . import analyze_faces, build_detector, iter_track_crops, load_config

if len(sys.argv) != 3:
    sys.exit("usage: python -m realitics.faces <video> <work_dir>")
video, work = sys.argv[1:]
pre = prepare(ingest(video, load_ingest()), work, load_pre())
if not pre.ok:
    sys.exit(f"preprocess failed: {pre.error_code}: {pre.error_message}")
cfg = load_config()
src = OpenCVFrameSource(video)
res = analyze_faces(pre.prepared, src, build_detector(cfg.detector), cfg)
print(res.model_dump_json(indent=2, exclude={"analysis": {"tracks": {"__all__": {"detections"}}}}))
if res.ok:
    import cv2
    a = res.analysis
    track = next(t for t in a.tracks if t.id == a.primary_track_id)
    os.makedirs(os.path.join(work, "crops"), exist_ok=True)
    picks = [d.frame_index for d in track.detections][:: max(1, len(track.detections) // 6)][:6]
    for name, prof in cfg.profiles.items():
        for i, img in iter_track_crops(src, track, picks, prof):
            cv2.imwrite(os.path.join(work, "crops", f"{name}_{i:06d}.png"), img)
    print("saved crops to", os.path.join(work, "crops"))
