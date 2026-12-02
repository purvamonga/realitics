"""python -m realitics <video> <out_dir> [--lipsync]   ->  out_dir/report.json + report.html"""
import argparse

from .pipeline import build_default_pipeline
from .report import write_report

ap = argparse.ArgumentParser(prog="realitics")
ap.add_argument("video")
ap.add_argument("out_dir")
ap.add_argument("--lipsync", action="store_true", help="run the SyncNet lip-sync analyzer (needs torch + Wav2Lip clone)")
a = ap.parse_args()
report = build_default_pipeline(lipsync=a.lipsync).run(a.video, a.out_dir + "/work")
j, h = write_report(report, a.out_dir)
print(f"{report.status}: {report.decision.label.value if report.decision else report.error_code}")
print("wrote", j, "and", h)
