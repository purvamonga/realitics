"""Score FakeAVCeleb val and test clips through the deployment pipeline, calibrate on val, evaluate on test.

Run on Kaggle (GPU, internet on) with the dataset rashikasehgal/realitics-fakeavceleb-2000 and a dataset
holding the checkpoints (xception_ft.pt, bilstm.pt, audio_cnn.pt; each may be split into *.partNN) attached:

    !git clone -q https://github.com/purvamonga/realitics.git /kaggle/temp/realitics
    !python /kaggle/temp/realitics/kaggle/evaluate.py

Outputs in /kaggle/working: scores.csv, calibration.yaml, results.md, results.json and, only if the visual
model had to be retrained, xception_favc.pt and bilstm_favc.pt.
"""
import csv
import gc
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("REALITICS_OUT", "/kaggle/working"))
WORK = Path(os.environ.get("REALITICS_WORK", "/kaggle/temp/work"))
INPUT = os.environ.get("REALITICS_INPUT", "/kaggle/input")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "kaggle")]
RETRAIN_BELOW = 0.80          # retrain the visual model on FakeAVCeleb train if both visual val AUCs are below this
NEEDED = ("xception_ft.pt", "bilstm.pt", "audio_cnn.pt")


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


def ensure_deps():
    try:
        import facenet_pytorch  # noqa: F401
    except ImportError:
        pip("--no-deps", "facenet-pytorch")
    for mod, name in (("timm", "timm"), ("librosa", "librosa"), ("pydantic", "pydantic")):
        try:
            __import__(mod)
        except ImportError:
            pip(name)


def collect_checkpoints():
    (ROOT / "models").mkdir(exist_ok=True)
    for name in NEEDED:
        dest = ROOT / "models" / name
        if dest.is_file():
            continue
        whole = glob.glob(f"{INPUT}/**/{name}", recursive=True)
        parts = sorted(glob.glob(f"{INPUT}/**/{name}.part*", recursive=True), key=os.path.basename)
        if whole:
            shutil.copy(whole[0], dest)
        elif parts:
            with open(dest, "wb") as f:
                for p in parts:
                    f.write(Path(p).read_bytes())
        else:
            raise SystemExit(f"checkpoint {name} not found under {INPUT}")
        print(name, dest.stat().st_size, "bytes", hashlib.sha256(dest.read_bytes()).hexdigest()[:16])


def load_metadata():
    found = glob.glob(f"{INPUT}/**/development_2000/metadata.csv", recursive=True)
    assert found, "dataset realitics-fakeavceleb-2000 is not attached"
    base = Path(found[0]).parent
    rows = list(csv.DictReader(open(found[0], newline="", encoding="utf-8")))
    for r in rows:
        r["path"] = str(base / r["relative_path"])
    # drop byte-identical clips that carry conflicting categories, and exact duplicates
    digest = {r["path"]: hashlib.md5(Path(r["path"]).read_bytes()).hexdigest() for r in rows}
    cats = {}
    for r in rows:
        cats.setdefault(digest[r["path"]], set()).add(r["category"])
    seen, keep = set(), []
    for r in rows:
        d = digest[r["path"]]
        if len(cats[d]) == 1 and d not in seen:
            seen.add(d)
            keep.append(r)
    ids = {s: {r["identity"] for r in keep if r["split"] == s} for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert ids[a].isdisjoint(ids[b]), f"identity leakage between {a} and {b}"
    counts = Counter(f"{r['split']}/{r['category']}" for r in keep)
    print(f"{len(rows)} rows, {len(keep)} after removing duplicates; identity-disjoint splits confirmed")
    print(dict(sorted(counts.items())))
    return keep, counts


def mem_gb(path, key):
    try:
        for line in open(path):
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return float("nan")


def clip_id(row):
    return row["path"].replace("\\", "/").split("development_2000/")[-1]


def score_one(r, pipeline):
    rec = {"id": clip_id(r), "category": r["category"], "identity": r["identity"], "split": r["split"]}
    report = pipeline.run(r["path"], str(WORK / "media"))
    if report.status == "error":
        rec["error"] = report.error_code
    else:
        rec["multiple_faces"] = any("multiple prominent faces" in w for w in report.warnings)
        for m in report.modality_results:
            k = m.modality.value
            rec[f"{k}_status"], rec[f"{k}_rel"] = m.status.value, round(m.reliability, 4)
            rec[f"{k}_raw"] = "" if m.raw_score is None else m.raw_score
            if m.status.value == "UNAVAILABLE":
                rec[f"{k}_why"] = m.status_reason
    shutil.rmtree(WORK / "media", ignore_errors=True)
    return rec


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if Path(path).is_file() else []


def worker(todo_path, out_path, lipsync):
    """Child process: score the listed clips, appending one JSON line per clip as soon as it is done."""
    from realitics.pipeline import build_default_pipeline
    os.chdir(ROOT)
    pipeline = build_default_pipeline(root=str(ROOT), lipsync=lipsync)
    rows = json.loads(Path(todo_path).read_text())
    for n, r in enumerate(rows, 1):
        Path(out_path + ".current").write_text(clip_id(r))
        print(f"  clip {n}/{len(rows)} {clip_id(r)} | process {mem_gb('/proc/self/status', 'VmRSS'):.2f} GB, "
              f"machine free {mem_gb('/proc/meminfo', 'MemAvailable'):.1f} GB", flush=True)
        rec = score_one(r, pipeline)
        broken = [f"{k}: {v}" for k, v in rec.items() if k.endswith("_why") and str(v).startswith("analyzer error")]
        if broken and n <= 20:                                  # a code fault, not a property of the clip
            print("stopping early, an analyzer is failing:", broken, flush=True)
            sys.exit(3)
        with open(out_path, "a", encoding="utf-8") as f:
            print(json.dumps(rec), file=f)


def score(rows, lipsync, label, shard=100):
    """Score in child processes so that a crash or memory kill costs one clip, not the whole run."""
    WORK.mkdir(parents=True, exist_ok=True)
    out, todo = str(WORK / f"{label}.jsonl"), str(WORK / f"{label}.todo.json")
    t0, killed = time.time(), 0
    while True:
        done = {r["id"] for r in read_jsonl(out)}
        left = [r for r in rows if clip_id(r) not in done]
        if not left:
            break
        Path(todo).write_text(json.dumps(left[:shard]))
        code = subprocess.run([sys.executable, __file__, "--worker", todo, out, str(int(lipsync))]).returncode
        print(f"{label}: {len(read_jsonl(out))}/{len(rows)} clips, {time.time() - t0:.0f} s, worker exit {code}", flush=True)
        if code == 3:
            raise SystemExit("an analyzer is failing; see the message above")
        if code != 0:
            bad = Path(out + ".current").read_text()
            killed += 1
            assert killed <= 10, "too many workers died"
            print(f"worker died (exit {code}) while scoring {bad}; recording that clip as failed", flush=True)
            row = next(r for r in left if clip_id(r) == bad)
            with open(out, "a", encoding="utf-8") as f:
                print(json.dumps({"id": bad, "category": row["category"], "identity": row["identity"],
                                  "split": row["split"], "error": f"worker_died_{code}"}), file=f)
    by_id = {r["id"]: r for r in read_jsonl(out)}
    return [by_id[clip_id(r)] for r in rows]


def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("id", "category", "identity", "split"), k))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def memory(label):
    try:
        info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
        print(f"memory at {label}: {int(info['MemAvailable'].split()[0]) / 1e6:.1f} GB free", flush=True)
    except OSError:
        pass


def rescore_visual(scored, rows, ingest_cfg):
    """Re-run only the two visual analyzers (same code as deployment) with the weights now in models/."""
    from realitics.analyzers.context import AnalysisContext
    from realitics.analyzers.visual import build_visual_analyzers
    from realitics.ingest import ingest
    from realitics.preprocess import OpenCVFrameSource
    from realitics.preprocess.types import PreparedMedia

    analyzers = build_visual_analyzers(str(ROOT / "models" / "xception_ft.pt"), str(ROOT / "models" / "bilstm.pt"))
    paths = {clip_id(r): r["path"] for r in rows}
    out, t0 = [], time.time()
    for n, old in enumerate(scored, 1):
        rec = dict(old)
        media = ingest(paths[old["id"]], ingest_cfg).media
        if media is not None:
            ctx = AnalysisContext(PreparedMedia(media=media, work_dir=old["id"]), OpenCVFrameSource(media.path))
            for a in analyzers:
                m = a.analyze(ctx)
                k = m.modality.value
                several = str(old.get("multiple_faces")) == "True"
                rec[f"{k}_status"] = m.status.value
                rec[f"{k}_rel"] = round(m.reliability * (0.5 if several else 1.0), 4)
                rec[f"{k}_raw"] = "" if m.raw_score is None else m.raw_score
        out.append(rec)
        if n % 50 == 0 or n == len(scored):
            print(f"rescoring visual: {n}/{len(scored)} clips, {time.time() - t0:.0f} s", flush=True)
    return out


def sha(name):
    return hashlib.sha256((ROOT / "models" / name).read_bytes()).hexdigest()[:16]


def main():
    ensure_deps()
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    collect_checkpoints()
    lipsync = os.environ.get("REALITICS_LIPSYNC", "1") != "0"
    if lipsync:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "setup_lipsync.py")], check=True)

    import yaml

    from realitics.evaluation import experiments as ex
    from realitics.fusion import load_config as load_fusion
    from realitics.ingest import load_config as load_ingest
    from realitics.schemas import Modality

    rows, counts = load_metadata()
    held = [r for r in rows if r["split"] in ("val", "test")]
    limit = int(os.environ.get("REALITICS_LIMIT", "0"))
    if limit:                                                   # smoke runs only
        held = held[::max(1, len(held) // limit)]
    (ROOT / "configs" / "calibration.yaml").unlink(missing_ok=True)          # scoring must be uncalibrated
    ingest_cfg = load_ingest(ROOT / "configs" / "ingest.yaml")
    base = load_fusion(ROOT / "configs" / "fusion.yaml").decision
    scored = score(held, lipsync, "scoring")
    write_csv(OUT / "scores.csv", scored)

    all_mods = list(ex.VARIANTS["E4 + lip-sync (full fusion)"])
    visual_mods = [Modality.VISUAL, Modality.VISUAL_TEMPORAL]
    val = [r for r in scored if r["split"] == "val"]
    cal = ex.fit_calibration(val, all_mods, "")
    aucs = {m.value: c.val_auc for m, c in cal.modalities.items()}
    print("validation AUC with the FaceForensics++-trained visual model:", aucs)

    visual_source = "FaceForensics++-style notebook model (cross-dataset on FakeAVCeleb)"
    extra = {}
    best_visual = max(aucs.get("visual", 0), aucs.get("visual_temporal", 0))
    if best_visual < RETRAIN_BELOW and not limit:
        print(f"both visual AUCs below {RETRAIN_BELOW}: retraining on the FakeAVCeleb train split", flush=True)
        print("FaceForensics++-trained model on the FakeAVCeleb test split:",
              json.dumps(ex.per_modality([r for r in scored if r["split"] == "test"], cal)), flush=True)
        import train_visual

        extra["FaceForensics++ visual model, test"] = ex.per_modality([r for r in scored if r["split"] == "test"], cal)
        gc.collect()
        memory("before training")
        earlier = {n: glob.glob(f"{INPUT}/**/{n}", recursive=True) for n in ("xception_favc.pt", "bilstm_favc.pt")}
        if all(earlier.values()):                              # reuse an earlier run's retrained weights
            for n, found in earlier.items():
                shutil.copy(found[0], OUT / n)
                print("reusing retrained weights from", found[0])
        else:
            train_visual.train(rows, ROOT / "models", OUT)
        for name in ("xception_ft.pt", "bilstm.pt"):
            shutil.copy(ROOT / "models" / name, ROOT / "models" / f"ffpp_{name}")
        shutil.copy(OUT / "xception_favc.pt", ROOT / "models" / "xception_ft.pt")
        shutil.copy(OUT / "bilstm_favc.pt", ROOT / "models" / "bilstm.pt")
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        memory("before rescoring")
        merged = rescore_visual(scored, rows, ingest_cfg)
        memory("after rescoring")
        cal_new = ex.fit_calibration([r for r in merged if r["split"] == "val"], all_mods, "")
        new_aucs = {m.value: c.val_auc for m, c in cal_new.modalities.items()}
        print("validation AUC with the retrained visual model:", new_aucs)
        if new_aucs.get("visual", 0) + new_aucs.get("visual_temporal", 0) > aucs.get("visual", 0) + aucs.get("visual_temporal", 0):
            scored, cal = merged, cal_new                      # selected on validation, before test is read
            visual_source = "retrained on the FakeAVCeleb train split (in-domain)"
            write_csv(OUT / "scores.csv", scored)

    if visual_source.startswith("FaceForensics") and (ROOT / "models" / "ffpp_xception_ft.pt").is_file():
        for name in ("xception_ft.pt", "bilstm.pt"):           # retrained model lost on validation: restore
            shutil.copy(ROOT / "models" / f"ffpp_{name}", ROOT / "models" / name)
    names = ["xception_ft.pt", "bilstm.pt", "audio_cnn.pt"] + (["lipsync_expert.pth"] if lipsync else [])
    checkpoints = {n: sha(n) for n in names}
    source = f"rashikasehgal/realitics-fakeavceleb-2000 validation split; visual model: {visual_source}"
    cal.source, cal.checkpoints = source, checkpoints
    val = [r for r in scored if r["split"] == "val"]
    test = [r for r in scored if r["split"] == "test"]
    variants = {}
    for name, mods in ex.VARIANTS.items():
        c = ex.fit_calibration(val, mods, source)               # budget depends on how many modalities may vote
        variants[name] = ex.evaluate_variant(test, mods, c, base)
        if name.startswith("E4"):
            c.checkpoints = checkpoints
            cal = c

    yaml_text = ("# Written by kaggle/evaluate.py from the VALIDATION split. Do not edit by hand.\n"
                 + yaml.safe_dump(cal.model_dump(mode="json"), sort_keys=False, width=1000))
    (OUT / "calibration.yaml").write_text(yaml_text, encoding="utf-8")
    per_mod = ex.per_modality(test, cal)
    md = ex.report_markdown(per_mod, variants, counts, f"{source}; checkpoints {checkpoints}")
    for title, table in extra.items():
        md += f"\n## {title}\n\n```json\n{json.dumps(table, indent=1)}\n```\n"
    (OUT / "results.md").write_text(md, encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps({"per_modality": per_mod, "variants": variants, "extra": extra}, indent=1))
    for m in cal.modalities.values():
        assert m.n_val > 0
    absent = [m.value for m in all_mods if (lipsync or m.value != "lipsync") and m not in cal.modalities]
    if absent:
        print("WARNING: no calibration could be fitted for:", absent)
    errors = Counter(r.get("error") for r in scored if r.get("error"))
    whys = Counter(v for r in scored for k, v in r.items() if k.endswith("_why"))
    print("pipeline errors:", dict(errors))
    print("unavailable reasons:", dict(whys.most_common(8)))
    print("=== calibration.yaml ===\n" + yaml_text)
    print("=== results.md ===\n" + md)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], sys.argv[3], bool(int(sys.argv[4])))
    else:
        main()
