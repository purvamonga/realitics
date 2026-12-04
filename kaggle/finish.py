"""Finish an evaluation from an earlier run's visual scores, in stages that survive a cancelled session.

Needs the datasets used by evaluate.py plus the earlier run's output (scores.csv, xception_favc.pt,
bilstm_favc.pt). Stage 1 scores the voice model (a few minutes) and prints calibration and the E1-E3
results. Stage 2 scores lip-sync and prints results for the clips done so far every 50 clips. Clips are
visited in a fixed random order, so any prefix is an unbiased sample. Everything is printed to the log,
because a cancelled Kaggle run keeps its log but not its output files.

    !python /kaggle/temp/realitics/kaggle/finish.py

With --lipsync-only it skips the voice stage and prints the lip-sync analysis's own validation and test AUC
every 25 clips, which is enough to tell whether it may vote.
"""
import csv
import glob
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402  (sets up paths and shared helpers)


CAVEAT = ("Calibrated on FakeAVCeleb talking-face clips only. Behaviour on other kinds of video is barely tested, "
          "and false alarms are possible.")


def find(name):
    found = glob.glob(f"{E.INPUT}/**/{name}", recursive=True)
    assert found, f"{name} from the earlier run is not attached"
    return found[0]


def report(rows, mods, counts, label, lipsync):
    """Fit on validation, evaluate on test, print and save. mods: modalities that have scores so far."""
    import yaml

    from realitics.evaluation import experiments as ex
    from realitics.fusion import load_config as load_fusion

    base = load_fusion(E.ROOT / "configs" / "fusion.yaml").decision
    names = ["xception_ft.pt", "bilstm.pt", "audio_cnn.pt"] + (["lipsync_expert.pth"] if lipsync else [])
    checkpoints = {n: E.sha(n) for n in names}
    source = ("rashikasehgal/realitics-fakeavceleb-2000 validation split; visual model: retrained on the "
              "FakeAVCeleb train split (in-domain)")
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    variants, cal = {}, None
    for name, wanted in ex.VARIANTS.items():
        if not set(wanted) <= set(mods):
            continue
        c = ex.fit_calibration(val, wanted, source)
        c.checkpoints = checkpoints
        c.caveat = CAVEAT
        variants[name], cal = ex.evaluate_variant(test, wanted, c, base), c
        variants[name]["val_fpr"] = ex.evaluate_variant(val, wanted, c, base)["fpr"]     # budget check, val only
    text = ("# Written by kaggle/finish.py from the VALIDATION split. Do not edit by hand.\n"
            + yaml.safe_dump(cal.model_dump(mode="json"), sort_keys=False, width=1000))
    md = ex.report_markdown(ex.per_modality(test, cal), variants, counts, f"{source}; checkpoints {checkpoints}")
    (E.OUT / "calibration.yaml").write_text(text, encoding="utf-8")
    (E.OUT / "results.md").write_text(md, encoding="utf-8")
    E.write_csv(E.OUT / "scores.csv", rows)
    print(f"##### BEGIN {label} calibration.yaml\n{text}##### END calibration")
    print(f"##### BEGIN {label} results.md\n{md}##### END results", flush=True)


def ex_min():
    from realitics.evaluation.experiments import MIN_RELIABILITY
    return MIN_RELIABILITY


def lipsync_auc(part):
    """Own-label AUC (manipulated vs genuine) of the lip-sync score alone, on the clips scored so far."""
    from sklearn.metrics import roc_auc_score

    from realitics.evaluation import experiments as ex
    for split in ("val", "test"):
        sub = [x for x in part if x["split"] == split]
        for gate, rows in (("all scored", [x for x in sub if x.get("lipsync_raw") not in (None, "")]),
                           ("passing quality gate", [x for x in sub if x.get("lipsync_raw") not in (None, "")
                                                      and float(x["lipsync_rel"]) >= ex_min()])):
            y = [x["category"] != ex.REAL for x in rows]
            if len(set(y)) == 2:                      # higher sync confidence means more likely genuine
                auc = roc_auc_score(y, [-float(x["lipsync_raw"]) for x in rows])
                print(f"LIPSYNC-AUC {split} ({gate}): {auc:.3f} on {len(rows)} clips, {sum(y)} manipulated", flush=True)


def put(rec, result, factor=1.0):
    k = result.modality.value
    rec[f"{k}_status"], rec[f"{k}_rel"] = result.status.value, round(result.reliability * factor, 4)
    rec[f"{k}_raw"] = "" if result.raw_score is None else result.raw_score


def main():
    E.ensure_deps()
    E.OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(E.ROOT)
    only_sync = "--lipsync-only" in sys.argv
    if not only_sync:                                     # lip-sync alone needs no face or voice weights
        E.collect_checkpoints()
        for src, dst in (("xception_favc.pt", "xception_ft.pt"), ("bilstm_favc.pt", "bilstm.pt")):
            shutil.copy(find(src), E.ROOT / "models" / dst)
    lipsync = os.environ.get("REALITICS_LIPSYNC", "1") != "0"

    from realitics.analyzers.audio import build_audio_analyzer
    from realitics.analyzers.context import AnalysisContext
    from realitics.faces import analyze_faces, build_detector
    from realitics.faces import load_config as load_faces
    from realitics.ingest import ingest
    from realitics.ingest import load_config as load_ingest
    from realitics.preprocess import OpenCVFrameSource, prepare
    from realitics.preprocess import load_config as load_pre
    from realitics.schemas import Modality

    # the earlier run already removed duplicate clips, so its ids define the set (no re-hashing needed)
    earlier = {r["id"]: r for r in csv.DictReader(open(find("scores.csv"), newline="", encoding="utf-8"))}
    meta = find("development_2000/metadata.csv")
    rows = list(csv.DictReader(open(meta, newline="", encoding="utf-8")))
    for r in rows:
        r["path"] = str(Path(meta).parent / r["relative_path"])
    held = [r for r in rows if r["split"] in ("val", "test") and E.clip_id(r) in earlier]
    assert len(held) == len(earlier), f"{len(earlier)} earlier scores but {len(held)} matching clips"
    ids = {s: {r["identity"] for r in rows if r["split"] == s} for s in ("train", "val", "test")}
    assert ids["val"].isdisjoint(ids["test"]) and ids["train"].isdisjoint(ids["val"] | ids["test"]), "identity leakage"
    random.Random(0).shuffle(held)
    counts = Counter(f"{r['split']}/{r['category']}" for r in held)
    print(f"{len(held)} validation and test clips; identity-disjoint splits confirmed", flush=True)
    scored = []
    for r in held:
        old = earlier[E.clip_id(r)]
        keep = {k: v for k, v in old.items() if k.startswith("visual") and not k.endswith("_why")}
        scored.append({"id": E.clip_id(r), "category": r["category"], "identity": r["identity"], "split": r["split"],
                       "multiple_faces": old.get("multiple_faces", ""), **keep})

    icfg, pcfg = load_ingest("configs/ingest.yaml"), load_pre("configs/preprocess.yaml")
    audio = None if only_sync else build_audio_analyzer(str(E.ROOT / "models" / "audio_cnn.pt"))

    def prepared(r):
        pre = prepare(ingest(r["path"], icfg), str(E.WORK / "media"), pcfg)
        return pre.prepared if pre.ok else None

    t0 = time.time()
    for n, (r, rec) in enumerate([] if only_sync else zip(held, scored), 1):
        p = prepared(r)
        if p is not None:
            put(rec, audio.analyze(AnalysisContext(p, None)))
        shutil.rmtree(E.WORK / "media", ignore_errors=True)
        if n % 50 == 0 or n == len(held):
            print(f"voice: {n}/{len(held)} clips, {time.time() - t0:.0f} s", flush=True)
    visual = [Modality.VISUAL, Modality.VISUAL_TEMPORAL]
    if not only_sync:
        report(scored, visual + [Modality.AUDIO], counts, "STAGE1", lipsync=False)
    if not lipsync:
        return

    subprocess.run([sys.executable, str(E.ROOT / "scripts" / "setup_lipsync.py")], check=True)
    from realitics.analyzers.lipsync import build_lipsync_analyzer
    sync = build_lipsync_analyzer("configs/lipsync.yaml", "configs/faces.yaml")
    faces_cfg = load_faces("configs/faces.yaml")
    detector = build_detector(faces_cfg.detector)
    for n, (r, rec) in enumerate(zip(held, scored), 1):
        p = prepared(r)
        if p is not None:
            source = OpenCVFrameSource(r["path"])
            faces = analyze_faces(p, source, detector, faces_cfg)
            result = sync.analyze(AnalysisContext(p, source, faces.analysis if faces.ok else None, faces.error_message))
            put(rec, result)
            print(f"LS {n} {rec['id']} {result.status.value} {rec['lipsync_rel']} {rec['lipsync_raw']}", flush=True)
        shutil.rmtree(E.WORK / "media", ignore_errors=True)
        if only_sync:
            if n % 25 == 0 or n == len(held):
                lipsync_auc(scored[:n])
            continue
        if n % 50 == 0 or n == len(held):
            part = scored[:n]
            voting = sum(float(x.get("lipsync_rel") or 0) >= ex_min() for x in part)
            print(f"lip-sync: {voting} of {n} clips pass the input-quality gate", flush=True)
            report(part, visual + [Modality.AUDIO, Modality.LIPSYNC],
                   Counter(f"{x['split']}/{x['category']}" for x in part), f"AFTER-{n}", lipsync=True)


if __name__ == "__main__":
    main()
