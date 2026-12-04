"""Calibration fitting and the ablation, on synthetic score rows."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")

from realitics.evaluation import experiments as ex  # noqa: E402
from realitics.fusion import load_config  # noqa: E402
from realitics.schemas import Modality  # noqa: E402

BASE = load_config(Path(__file__).resolve().parents[1] / "configs/fusion.yaml").decision
CATS = ["RealVideo-RealAudio", "FakeVideo-RealAudio", "RealVideo-FakeAudio", "FakeVideo-FakeAudio"]


def rows(n=100, seed=0):
    rng, out = np.random.default_rng(seed), []
    for c in CATS:
        for _ in range(n):
            vf, af = c.startswith("FakeVideo"), c.endswith("FakeAudio")
            r = {"category": c, "multiple_faces": "False"}
            for m, fake, informative in (("visual", vf, True), ("visual_temporal", vf, True), ("audio", af, True),
                                         ("lipsync", c != CATS[0], False)):
                r[f"{m}_status"], r[f"{m}_rel"] = "OK", 1.0
                r[f"{m}_raw"] = float(np.clip(rng.normal(0.85 if (fake and informative) else 0.15, 0.08), 0, 1))
            out.append(r)
    return out


def test_thresholds_respect_their_budgets():
    g = np.linspace(0, 1, 101)
    assert (g >= ex.fake_threshold(g, 0.05)).mean() <= 0.05
    assert (g <= ex.real_threshold(g, 0.05)).mean() <= 0.05


def test_fit_gates_uninformative_modalities_and_fusion_beats_visual_only():
    mods = ex.VARIANTS["E4 + lip-sync (full fusion)"]
    cal = ex.fit_calibration(rows(seed=1), mods, "synthetic")
    assert cal.frozen and cal.modalities[Modality.AUDIO].gate and not cal.modalities[Modality.LIPSYNC].gate
    test = rows(seed=2)
    r = {k: ex.evaluate_variant(test, v, ex.fit_calibration(rows(seed=1), v, ""), BASE) for k, v in ex.VARIANTS.items()}
    assert r["E4 + lip-sync (full fusion)"]["recall"] > r["E1 visual only"]["recall"] + 0.2
    assert r["E1 visual only"]["flagged_by_category"]["RealVideo-FakeAudio"] < 0.2     # blind to voice-only fakes
    assert r["E4 + lip-sync (full fusion)"]["fpr"] <= 0.12
    md = ex.report_markdown(ex.per_modality(test, cal), r, {"test/x": 1}, "synthetic")
    assert "E4 + lip-sync" in md and "| audio |" in md
