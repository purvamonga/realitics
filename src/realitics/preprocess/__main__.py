"""Smoke test: python -m realitics.preprocess <video> <work_dir>   (needs ffprobe + ffmpeg, e.g. on Kaggle)."""
import sys

from ..ingest import ingest, load_config as load_ingest
from . import load_config, prepare

if len(sys.argv) != 3:
    sys.exit("usage: python -m realitics.preprocess <video> <work_dir>")
res = prepare(ingest(sys.argv[1], load_ingest()), sys.argv[2], load_config())
print(res.model_dump_json(indent=2))
