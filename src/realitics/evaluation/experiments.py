"""Calibration fitting on the VALIDATION split and the E1-E5 ablation on the TEST split.

Input is one row per clip: {"id", "category", "identity", "split", "multiple_faces",
"<modality>_status", "<modality>_raw", "<modality>_rel"}. Needs numpy and scikit-learn.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..fusion.calibration import Calibration, ModalityCalibration, calibrate, decision_config
from ..fusion.decide import decide
from ..fusion.types import DecisionConfig
from ..schemas import AUDIO_PREPROCESSING, Label, Modality, ModalityResult, Status

REAL = "RealVideo-RealAudio"
MIN_AUC = 0.75               # a modality below this validation AUC is shown but may not vote
FPR_BUDGET = 0.05            # target share of genuine validation clips flagged, over all voting modalities
MIN_RELIABILITY = 0.3

# which categories count as manipulated *for that modality's own evidence*
OWN_LABEL = {
    Modality.VISUAL: lambda c: c.startswith("FakeVideo"),
    Modality.VISUAL_TEMPORAL: lambda c: c.startswith("FakeVideo"),
    Modality.AUDIO: lambda c: c.endswith("FakeAudio"),
    Modality.LIPSYNC: lambda c: c != REAL,
}
VARIANTS = {
    "E1 visual only": [Modality.VISUAL],
    "E2 visual + temporal": [Modality.VISUAL, Modality.VISUAL_TEMPORAL],
    "E3 + audio": [Modality.VISUAL, Modality.VISUAL_TEMPORAL, Modality.AUDIO],
    "E4 + lip-sync (full fusion)": [Modality.VISUAL, Modality.VISUAL_TEMPORAL, Modality.AUDIO, Modality.LIPSYNC],
}


def _usable(row: dict, m: Modality) -> bool:
    return (row.get(f"{m.value}_status") not in (None, "", "UNAVAILABLE") and row.get(f"{m.value}_raw") not in (None, "")
            and float(row.get(f"{m.value}_rel") or 0) >= MIN_RELIABILITY)


def _data(rows, m):
    sub = [r for r in rows if _usable(r, m)]
    return (np.array([float(r[f"{m.value}_raw"]) for r in sub]),
            np.array([OWN_LABEL[m](r["category"]) for r in sub], int), sub)


def fit_platt(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=1e4, class_weight="balanced", max_iter=10000).fit(raw[:, None], y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def fake_threshold(genuine: np.ndarray, budget: float) -> float:
    """Smallest threshold such that at most `budget` of genuine clips score at or above it."""
    desc = np.sort(genuine)[::-1]
    allowed = int(math.floor(budget * len(desc)))
    return float(min(1.0, np.nextafter(desc[allowed], 2.0)))


def real_threshold(manipulated: np.ndarray, budget: float = FPR_BUDGET) -> float:
    """Largest threshold such that at most `budget` of manipulated clips score at or below it."""
    asc = np.sort(manipulated)
    allowed = int(math.floor(budget * len(asc)))
    return float(max(0.0, np.nextafter(asc[allowed], -1.0)))


def fit_calibration(val_rows: list[dict], modalities: list[Modality], source: str,
                    voting: int | None = None) -> Calibration:
    """voting: how many modalities share the false-alarm budget; counted from the gates when None."""
    fits = {}
    for m in modalities:
        raw, y, sub = _data(val_rows, m)
        if len(set(y.tolist())) < 2:
            continue
        a, b = fit_platt(raw, y)
        p = 1 / (1 + np.exp(-np.clip(a * raw + b, -60, 60)))
        auc = float(roc_auc_score(y, p))
        fits[m] = dict(a=a, b=b, p=p, y=y, sub=sub, auc=auc, gate=auc >= MIN_AUC)
    voting = voting or max(1, sum(f["gate"] for f in fits.values()))
    out = {}
    for m, f in fits.items():
        genuine = f["p"][np.array([r["category"] == REAL for r in f["sub"]])]
        if len(genuine) == 0:
            continue
        ft = fake_threshold(genuine, FPR_BUDGET / voting)
        rt = min(real_threshold(f["p"][f["y"] == 1]), ft)
        out[m] = ModalityCalibration(a=f["a"], b=f["b"], fake_threshold=ft, real_threshold=rt, gate=bool(f["gate"]),
                                     val_auc=round(f["auc"], 4), n_val=len(f["y"]))
    return Calibration(frozen=True, source=source, audio_preprocessing=AUDIO_PREPROCESSING, modalities=out)


def variant_config(base: DecisionConfig, mods: list[Modality]) -> DecisionConfig:
    coverage = [g for g in ([m for m in group if m in mods] for group in base.real_coverage) if g]
    return base.model_copy(update={"expected_modalities": mods, "real_coverage": coverage,
                                   "min_agreeing_for_real": min(base.min_agreeing_for_real, len(mods))})


def row_results(row: dict, mods: list[Modality]) -> list[ModalityResult]:
    out = []
    for m in mods:
        status = row.get(f"{m.value}_status") or "UNAVAILABLE"
        raw = row.get(f"{m.value}_raw")
        out.append(ModalityResult(modality=m, status=Status(status), status_reason="not available",
                                  raw_score=None if raw in (None, "") else float(raw),
                                  reliability=float(row.get(f"{m.value}_rel") or 0)))
    return out


def judge(row: dict, mods, cal: Calibration, base: DecisionConfig):
    results = calibrate(row_results(row, mods), cal)
    multi = str(row.get("multiple_faces")) in ("True", "1")
    d = decide(results, decision_config(variant_config(base, mods), cal), multiple_faces=multi)
    scores = [r.calibrated_score for r in results if r.calibrated_score is not None and r.reliability >= MIN_RELIABILITY]
    return d.label, max(scores) if scores else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (mid - half) / d), min(1.0, (mid + half) / d))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def evaluate_variant(test_rows, mods, cal, base) -> dict:
    judged = [(r["category"], *judge(r, mods, cal, base)) for r in test_rows]
    y = np.array([c != REAL for c, _, _ in judged])
    flag = np.array([label is Label.LIKELY_FAKE for _, label, _ in judged])
    cleared = np.array([label is Label.LIKELY_REAL for _, label, _ in judged])
    unsure = ~flag & ~cleared
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(int(y.sum()), 1)
    decided = ~unsure
    scored = [(c != REAL, s) for c, _, s in judged if s is not None]
    auc = roc_auc_score([a for a, _ in scored], [s for _, s in scored]) if len({a for a, _ in scored}) == 2 else float("nan")
    cats = sorted({c for c, _, _ in judged})
    return {
        "n": len(judged), "auc": float(auc), "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / max(prec + rec, 1e-12),
        "fpr": fp / max(int((~y).sum()), 1), "fpr_ci": wilson(fp, int((~y).sum())), "recall_ci": wilson(tp, int(y.sum())),
        "missed_as_real": float((cleared & y).sum() / max(int(y.sum()), 1)),
        "uncertain_rate": float(unsure.mean()),
        "accuracy_decided": float((flag[decided] == y[decided]).mean()) if decided.any() else float("nan"),
        "confusion": {("manipulated" if t else "genuine"): {"LIKELY_FAKE": int((flag & (y == t)).sum()),
                                                            "LIKELY_REAL": int((cleared & (y == t)).sum()),
                                                            "UNCERTAIN": int((unsure & (y == t)).sum())}
                      for t in (False, True)},
        "flagged_by_category": {c: float(flag[[x == c for x, _, _ in judged]].mean()) for c in cats},
    }


def per_modality(test_rows, cal) -> dict:
    out = {}
    for m, c in cal.modalities.items():
        raw, y, _ = _data(test_rows, m)
        if len(set(y.tolist())) < 2:
            continue
        p = np.array([c.apply(v) for v in raw])
        flag = p >= c.fake_threshold
        out[m.value] = {"n": len(y), "auc": float(roc_auc_score(y, p)), "ece": ece(p, y),
                        "brier": float(np.mean((p - y) ** 2)), "recall_at_threshold": float(flag[y == 1].mean()),
                        "fpr_at_threshold_own_label": float(flag[y == 0].mean()), "gate": c.gate, "val_auc": c.val_auc}
    return out


def report_markdown(per_mod: dict, variants: dict, counts: dict, source: str) -> str:
    f = lambda v: "n/a" if v != v else f"{v:.3f}"                              # noqa: E731  (nan check)
    lines = ["# Evaluation results", "", f"Source: {source}", "",
             "Clips per split and category: " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())), "",
             "Calibration and thresholds were fitted on the validation split only; the table below is the test split.", "",
             "## Each modality on its own label (test)", "",
             "| Modality | n | AUC | val AUC | may vote | recall at threshold | FPR at threshold | ECE | Brier |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m, r in per_mod.items():
        lines.append(f"| {m} | {r['n']} | {f(r['auc'])} | {f(r['val_auc'])} | {'yes' if r['gate'] else 'no'} | "
                     f"{f(r['recall_at_threshold'])} | {f(r['fpr_at_threshold_own_label'])} | {f(r['ece'])} | {f(r['brier'])} |")
    lines += ["", "## Ablation: any manipulation versus genuine (test)", "",
              "UNCERTAIN counts as not flagged. FPR = genuine clips called LIKELY_FAKE.", "",
              "| Variant | AUC | precision | recall (95% CI) | F1 | FPR (95% CI) | fakes called real | UNCERTAIN | accuracy when decided | validation FPR |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in variants.items():
        lines.append(f"| {name} | {f(r['auc'])} | {f(r['precision'])} | {f(r['recall'])} ({f(r['recall_ci'][0])}-{f(r['recall_ci'][1])}) | "
                     f"{f(r['f1'])} | {f(r['fpr'])} ({f(r['fpr_ci'][0])}-{f(r['fpr_ci'][1])}) | {f(r['missed_as_real'])} | "
                     f"{f(r['uncertain_rate'])} | {f(r['accuracy_decided'])} | {f(r.get('val_fpr', float('nan')))} |")
    lines += ["", "E5 (adding the cross-modal comparison) is numerically identical to E4: it explains disagreement and never votes.",
              "", "## Share of test clips flagged LIKELY_FAKE, by category", "", "| Variant | " +
              " | ".join(next(iter(variants.values()))["flagged_by_category"]) + " |",
              "|---|" + "---|" * len(next(iter(variants.values()))["flagged_by_category"])]
    for name, r in variants.items():
        lines.append(f"| {name} | " + " | ".join(f(v) for v in r["flagged_by_category"].values()) + " |")
    lines += ["", "## Confusion counts (test)", ""]
    for name, r in variants.items():
        lines.append(f"- {name}: {r['confusion']}")
    return "\n".join(lines) + "\n"
