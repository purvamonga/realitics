"""python -m realitics <video> <out_dir> [--no-lipsync]   ->  out_dir/report.json + report.html
Run from the repository root (configs/ and models/ are read from there)."""
import argparse

from .pipeline import build_default_pipeline
from .report import write_report

ap = argparse.ArgumentParser(prog="realitics")
ap.add_argument("video")
ap.add_argument("out_dir")
ap.add_argument("--no-lipsync", action="store_true", help="skip the SyncNet lip-sync analyzer")
a = ap.parse_args()
report = build_default_pipeline(lipsync=False if a.no_lipsync else None).run(a.video, a.out_dir + "/work")
j, h = write_report(report, a.out_dir)
print(f"{report.status}: {report.decision.label.value if report.decision else report.error_code}")
print("wrote", j, "and", h)
