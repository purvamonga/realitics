"""Smoke test: python -m realitics.ingest path/to/video.mp4  (needs ffprobe on PATH, e.g. on Kaggle)."""
import sys

from . import ingest, load_config

if len(sys.argv) != 2:
    sys.exit("usage: python -m realitics.ingest <video>")
print(ingest(sys.argv[1], load_config()).model_dump_json(indent=2))
