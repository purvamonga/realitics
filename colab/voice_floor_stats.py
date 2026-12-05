"""Limits for the voice abstention rule, from GENUINE (RealVideo-RealAudio) VALIDATION clips only:
  max zero share = 99th percentile of their share of exactly-zero samples
  min floor      = 1st percentile of their 5th-percentile 25 ms frame level
A clip above the first or below the second is one the voice analysis does not vote on. Trains nothing.
Prints the limits, then which validation and test clips fall outside them. Needs the dataset (REALITICS_INPUT).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
import evaluate as E  # noqa: E402
import train_audio as T  # noqa: E402

E.ensure_deps()
from realitics.analyzers.audio import floor_stats  # noqa: E402

rows, waves = T.load_dataset()
stats = [(E.clip_id(r), r["category"], r["split"], *floor_stats(w))
         for r, w in zip(rows, waves) if r["split"] != "train"]
genuine = np.array([s[3:] for s in stats if s[2] == "val" and s[1] == "RealVideo-RealAudio"])
max_zero, min_floor = float(np.percentile(genuine[:, 0], 99)), float(np.percentile(genuine[:, 1], 1))
print(f"genuine validation clips {len(genuine)}")
print(f"LIMITS max_zero_share={max_zero!r} min_floor_dbfs={min_floor!r}")
for split in ("val", "test"):
    sub = [s for s in stats if s[2] == split]
    out = [s for s in sub if s[3] > max_zero or s[4] < min_floor]
    for cat in sorted({s[1] for s in sub}):
        print(f"{split} outside limits, {cat}: {sum(s[1] == cat for s in out)}/{sum(s[1] == cat for s in sub)}")
    print(f"OUTSIDE {split} " + json.dumps([s[0] for s in out]))
