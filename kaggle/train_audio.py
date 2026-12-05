"""Retrain the AudioCNN so that digital silence, noise floor, level and bandwidth carry no label information.

The earlier voice model had learned "near-silent gaps mean synthetic": silencing the quietest parts of a
genuine clip moved its score from 0.00 to 1.00. Here every augmentation is applied to genuine and synthetic
speech alike, and nets.condition_chunk fixes the level and noise floor in training and inference.
Recipe, epochs and parameters were fixed before training; the last epoch is kept (no early stopping).

Needs the FakeAVCeleb dataset (on Kaggle, or on Colab through colab/train_audio.ipynb):

    !python /kaggle/temp/realitics/kaggle/train_audio.py

Writes audio_cnn_v5.pt, calibration.yaml (validation-fitted) and scores.csv. If the visual evaluation's
scores.csv is attached, the face columns are merged and results.md gets the E1-E3 table; without it only the
voice entry of the calibration is refitted. audio_export.zip bundles the outputs. Only validation numbers are
printed: test results are read after the acceptance checks have passed.
"""
import copy
import csv
import glob
import hashlib
import os
import random
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402  (sets up paths and shared helpers)

SEED, EPOCHS, BATCH, LR = 0, int(os.environ.get("REALITICS_AUDIO_EPOCHS", "30")), 64, 1e-3
N = 48000
DEMO_IDS = ("id01051", "id01210", "id00842", "id06807")
DEMO_MD5 = {"id01051 genuine": "f2bbcb4b11afb0e1b45901d95ffee76d", "id01210 genuine": "5504f8f9614b7b507ed998b577d66d39",
            "id00842 fake": "e63bb43d7dfc5e27c98f3d120918e209", "id06807 fake": "f1da95e818aaf18664247200dda2dd28"}


def machine(label):
    """No worker processes are started (parallel decoding kept getting the session killed); report what there is."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    print(f"{label}: usable cpus {cpus} (host {os.cpu_count()}), "
          f"memory free {E.mem_gb('/proc/meminfo', 'MemAvailable'):.1f} GB", flush=True)
    return cpus


def load_clip(path):
    """(md5 of the file, mono 16 kHz float32 audio)."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    wave = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).copy()
    return hashlib.md5(Path(path).read_bytes()).hexdigest(), wave


def load_dataset():
    """Metadata rows and their audio, read once each, one clip at a time (runs that decoded in parallel were
    killed by the platform). Same duplicate rule and split check as evaluate.py."""
    meta = glob.glob(f"{E.INPUT}/**/development_2000/metadata.csv", recursive=True)
    assert meta, "dataset realitics-fakeavceleb-2000 is not attached"
    rows = list(csv.DictReader(open(meta[0], newline="", encoding="utf-8")))
    for r in rows:
        r["path"] = str(Path(meta[0]).parent / r["relative_path"])
    t0, clips = time.time(), []
    for r in rows:
        clips.append(load_clip(r["path"]))
        if len(clips) % 100 == 0:
            print(f"decoded {len(clips)}/{len(rows)} clips, {time.time() - t0:.0f} s, "
                  f"{E.mem_gb('/proc/meminfo', 'MemAvailable'):.1f} GB free", flush=True)
    for name, digest in DEMO_MD5.items():                      # are the exact demo files in the dataset?
        where = sorted({r["split"] for r, (d, _) in zip(rows, clips) if d == digest})
        print(f"demo file {name}: {'identical clip in ' + ', '.join(where) if where else 'exact file not in the dataset'}")
    cats = {}
    for r, (digest, _) in zip(rows, clips):
        cats.setdefault(digest, set()).add(r["category"])
    seen, keep, waves = set(), [], []
    for r, (digest, wave) in zip(rows, clips):
        if len(cats[digest]) == 1 and digest not in seen:
            seen.add(digest)
            keep.append(r)
            waves.append(wave)
    ids = {s: {r["identity"] for r in keep if r["split"] == s} for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert ids[a].isdisjoint(ids[b]), f"identity leakage between {a} and {b}"
    print(f"{len(rows)} rows, {len(keep)} after removing duplicates; identity-disjoint splits confirmed", flush=True)
    return keep, waves


def augment(x, rng):
    """A whole clip, both classes alike. x: float32."""
    from scipy import signal
    x = x[:len(x) // 800 * 800].astype(np.float64)                   # whole 10 ms and 25 ms frames
    rms = np.sqrt(np.mean(x ** 2))
    if rms > 1e-6:
        x *= 10 ** (rng.uniform(-35, -15) / 20) / rms
    if rng.random() < 0.8:                                           # noise floor, white or pink
        noise = rng.standard_normal(len(x))
        if rng.random() < 0.5:
            spec = np.fft.rfft(noise)
            spec /= np.sqrt(np.maximum(np.arange(len(spec)), 1.0))
            noise = np.fft.irfft(spec, len(x))
        level = np.sqrt(np.mean(x ** 2)) / 10 ** (rng.uniform(30, 70) / 20)
        x += noise * level / (np.std(noise) + 1e-12)
    if rng.random() < 0.3:                                           # silence the quietest 25 ms frames
        fr = x.reshape(-1, 400)
        e = (fr ** 2).mean(1)
        fr[e <= np.quantile(e, rng.uniform(0.05, 0.30))] = 0.0
    if rng.random() < 0.3:                                           # noise gate on 10 ms frames
        fr = x.reshape(-1, 160)
        below = 10 * np.log10((fr ** 2).mean(1) + 1e-20) < rng.uniform(-50, -40)
        fr[below] *= 10 ** (-rng.uniform(20, 60) / 20)
    if rng.random() < 0.2:                                           # spectral subtraction (denoiser)
        _, _, z = signal.stft(x, nperseg=512, noverlap=384)
        mag = np.abs(z)
        floor = np.percentile(mag, 10, axis=1, keepdims=True)
        gain = np.maximum(mag - rng.uniform(1, 3) * floor, 0.02 * mag) / (mag + 1e-12)
        size = len(x)
        x = signal.istft(z * gain, nperseg=512, noverlap=384)[1][:size]
        x = np.pad(x, (0, size - len(x)))
    if rng.random() < 0.3:
        x = signal.sosfilt(signal.butter(8, rng.uniform(3500, 7000), "low", fs=16000, output="sos"), x)
    if rng.random() < 0.15:
        x = signal.sosfilt(signal.butter(4, rng.uniform(100, 300), "high", fs=16000, output="sos"), x)
    return x.astype(np.float32)


class Chunks:
    """One item per full 3 s of training audio. In the order inference sees it: augment the whole clip
    (standing in for whatever processed the recording), remove quiet frames, take 3 s, fix level and floor.
    `epoch` changes the augmentation."""

    def __init__(self, clips, labels):
        self.clips, self.labels, self.epoch = clips, labels, 0

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        from realitics import nets
        rng = np.random.default_rng([SEED, self.epoch, i])
        speech = nets.speech_only(augment(self.clips[i], rng))[0]
        start = int(rng.integers(0, max(len(speech) - N, 0) + 1))
        piece = speech[start:start + N]
        return nets.condition_chunk(np.pad(piece, (0, N - len(piece))), len(piece)), self.labels[i]


def label_of(row):
    return int(row["category"].endswith("FakeAudio"))


def main():
    E.ensure_deps()
    E.OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(E.ROOT)

    import torch
    import yaml
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader

    from realitics import nets
    from realitics.analyzers.audio import SILENCE_RMS
    from realitics.evaluation import experiments as ex
    from realitics.fusion import load_config as load_fusion
    from realitics.fusion.calibration import load_calibration
    from realitics.schemas import Modality

    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(machine("start"))

    rows, waves = load_dataset()
    machine("after decoding")
    for ident in DEMO_IDS:                        # are the demo clips' identities part of training?
        splits = Counter(r["split"] for r in rows if r["identity"] == ident)
        print(f"demo identity {ident}: {dict(splits) or 'not in this dataset'}")

    train, labels = [], []
    for r, w in zip(rows, waves):
        if r["split"] == "train":
            for _ in range(len(w) // N):                       # one item per full 3 s of the clip
                train.append(w)
                labels.append(label_of(r))
    print(f"training chunks {len(train)} ({sum(labels)} synthetic); device {dev}", flush=True)

    data = Chunks(train, labels)
    model = nets.AudioCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(EPOCHS):
        data.epoch, t0, total, right = epoch, time.time(), 0.0, 0
        model.train()
        for x, y in DataLoader(data, BATCH, shuffle=True, num_workers=0, generator=gen):
            y = y.to(dev)
            out = model(nets.log_mel(x).to(dev))
            loss = torch.nn.functional.cross_entropy(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            right += int((out.argmax(1) == y).sum())
        print(f"audio epoch {epoch + 1}/{EPOCHS}: loss {total / len(data):.4f} accuracy {right / len(data):.3f} "
              f"{time.time() - t0:.0f} s", flush=True)
        torch.save(copy.deepcopy(model.state_dict()), E.OUT / "audio_cnn_v5.pt")
    model.eval()
    print("training done", flush=True)
    machine("after training")

    found = glob.glob(f"{E.INPUT}/**/scores.csv", recursive=True)
    visual = {r["id"]: r for r in csv.DictReader(open(found[0], newline="", encoding="utf-8"))} if found else None
    scored = []
    for r, w in zip(rows, waves):
        cid = E.clip_id(r)
        if r["split"] == "train" or (visual is not None and cid not in visual):
            continue
        rec = {"id": cid, "category": r["category"], "identity": r["identity"], "split": r["split"]}
        if visual is not None:
            rec["multiple_faces"] = visual[cid].get("multiple_faces", "")
            rec.update({k: v for k, v in visual[cid].items() if k.startswith("visual") and not k.endswith("_why")})
        silent = len(w) == 0 or float(np.sqrt(np.mean(np.square(w, dtype=np.float64)))) < SILENCE_RMS
        spans, clip = ([], None) if silent else nets.audio_scores(w, model)
        if clip is None:
            rec.update(audio_status="UNAVAILABLE", audio_rel=0.0, audio_raw="")
        else:
            rec.update(audio_status="OK", audio_raw=clip, audio_rel=1.0 if any(not s[2] for s in spans) else 0.6)
        scored.append(rec)

    val = [r for r in scored if r["split"] == "val"]
    test = [r for r in scored if r["split"] == "test"]
    previous = load_calibration(E.ROOT / "configs" / "calibration.yaml")
    source = ("rashikasehgal/realitics-fakeavceleb-2000 validation split; visual model: retrained on the FakeAVCeleb "
              "train split (in-domain); voice model: retrained with symmetric augmentation")
    mods = [Modality.VISUAL, Modality.VISUAL_TEMPORAL, Modality.AUDIO]
    if visual is not None:
        cal = ex.fit_calibration(val, mods, source)
    else:       # face entries are unchanged; the voice shares the same false-alarm budget with the two of them
        cal = ex.fit_calibration(val, [Modality.AUDIO], source, voting=len(mods))
        cal.modalities = {**{m: c for m, c in previous.modalities.items() if m is not Modality.AUDIO}, **cal.modalities}
    cal.caveat = previous.caveat
    cal.checkpoints = {**{k: v for k, v in previous.checkpoints.items() if k.startswith(("xception", "bilstm"))},
                       "audio_cnn.pt": hashlib.sha256((E.OUT / "audio_cnn_v5.pt").read_bytes()).hexdigest()[:16]}
    text = ("# Written by kaggle/train_audio.py from the VALIDATION split. Do not edit by hand.\n"
            + yaml.safe_dump(cal.model_dump(mode="json"), sort_keys=False, width=1000))
    (E.OUT / "calibration.yaml").write_text(text, encoding="utf-8")
    E.write_csv(E.OUT / "scores.csv", scored)

    if visual is not None:
        base = load_fusion(E.ROOT / "configs" / "fusion.yaml").decision
        variants = {}
        for name, wanted in ex.VARIANTS.items():
            if not set(wanted) <= set(mods):
                continue
            c = ex.fit_calibration(val, wanted, source)
            variants[name] = ex.evaluate_variant(test, wanted, c, base)
            variants[name]["val_fpr"] = ex.evaluate_variant(val, wanted, c, base)["fpr"]
        counts = Counter(f"{r['split']}/{r['category']}" for r in scored)
        (E.OUT / "results.md").write_text(ex.report_markdown(ex.per_modality(test, cal), variants, counts, source),
                                          encoding="utf-8")
    with zipfile.ZipFile(E.OUT / "audio_export.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("audio_cnn_v5.pt", "calibration.yaml", "scores.csv", "results.md"):
            if (E.OUT / name).is_file():
                z.write(E.OUT / name, name)
    print(f"export: audio_export.zip, {(E.OUT / 'audio_export.zip').stat().st_size} bytes")

    usable = [r for r in val if r["audio_raw"] != ""]
    auc = roc_auc_score([label_of(r) for r in usable], [r["audio_raw"] for r in usable])
    print(f"voice validation AUC {auc:.4f} on {len(usable)} clips")
    a = cal.modalities[Modality.AUDIO]
    for cat in sorted({r["category"] for r in usable}):
        got = [a.apply(float(r["audio_raw"])) >= a.fake_threshold for r in usable if r["category"] == cat]
        print(f"validation, flagged by voice, {cat}: {sum(got)}/{len(got)}")
    print("##### BEGIN calibration.yaml\n" + text + "##### END calibration", flush=True)


if __name__ == "__main__":
    main()
