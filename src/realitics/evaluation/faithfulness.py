"""Faithfulness evaluation of the explanation layer.

Measures whether generated text is *traceable and numerically consistent with the
evidence it cites* (and uses only verbatim knowledge-base background). It does NOT
measure whether the evidence itself is correct, nor how readable the text is.

Run:  python -m realitics.evaluation.faithfulness --config configs/explain.yaml --cases 200
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from ..explain import ExplanationEngine, build_engine
from ..schemas import Evidence, Modality

KEYS = [("visual.face_artifact", Modality.VISUAL), ("temporal.instability", Modality.TEMPORAL),
        ("audio.synthetic_speech", Modality.AUDIO), ("lipsync.mismatch", Modality.LIPSYNC),
        ("made.up_key", Modality.CROSSMODAL)]          # unknown key exercises the default template


def synthetic_cases(n: int, seed: int = 0) -> list[list[Evidence]]:
    """Synthetic evidence sets, incl. edge cases. Values are random: this tests the
    explanation layer's honesty, not any detector."""
    rng = random.Random(seed)
    cases: list[list[Evidence]] = [[]]                  # no evidence at all
    while len(cases) < n:
        ev = []
        for i in range(rng.randint(1, 6)):
            key, mod = rng.choice(KEYS)
            t0 = round(rng.uniform(0, 30), 3)
            ev.append(Evidence(
                id=f"e{i + 1}", modality=mod, type=key.split(".")[-1], t_start=t0,
                t_end=t0 + (0 if rng.random() < 0.1 else round(rng.uniform(0.04, 5), 3)),
                measured_value=round(rng.random(), 4),
                confidence=None if rng.random() < 0.2 else round(rng.random(), 4),
                threshold=None if rng.random() < 0.5 else round(rng.random(), 4),
                source_model=rng.choice(["audio_cnn_v1", "syncnet_ft", "bilstm_v2", "detector-x1"]),
                description_key=key))
        cases.append(ev)
    return cases


def _category(issue: str) -> str:
    for needle, cat in [("banned phrase", "banned_phrase"), ("unknown evidence id", "unknown_evidence_id"),
                        ("not in cited evidence", "unsupported_number"), ("cites no", "missing_citation"),
                        ("unknown kb id", "unknown_kb_id"), ("differs from cited note", "background_not_verbatim"),
                        ("contains a number", "number_in_background")]:
        if needle in issue:
            return cat
    return "other"


def evaluate(engine: ExplanationEngine, cases: list[list[Evidence]]) -> dict:
    n_stmts = n_bad = n_err = n_fallback = 0
    cats: Counter = Counter()
    ev_total = ev_covered = final_issues = 0
    for evidence in cases:
        stmts, bad, err = engine.raw(evidence)
        n_stmts += len(stmts)
        n_bad += len(bad)
        n_err += err is not None
        for problems in bad.values():
            cats.update(_category(p) for p in problems)
        final = engine.explain(evidence)
        n_fallback += final.used_fallback
        final_issues += len([i for i in final.verification_issues if i.startswith("statement")])
        cited = {x for s in final.findings for x in s.evidence_ids}
        ev_total += len(evidence)
        ev_covered += sum(e.id in cited for e in evidence)
    return {
        "cases": len(cases),
        "primary_statements": n_stmts,
        "primary_statement_failure_rate": round(n_bad / n_stmts, 4) if n_stmts else 0.0,
        "primary_failure_categories": dict(cats),
        "primary_generator_error_rate": round(n_err / len(cases), 4),
        "fallback_rate": round(n_fallback / len(cases), 4),
        "final_finding_coverage": round(ev_covered / ev_total, 4) if ev_total else 1.0,
        "final_unverified_statements": final_issues,       # must be 0: shipped text is always verified
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/explain.yaml")
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(evaluate(build_engine(a.config), synthetic_cases(a.cases, a.seed)), indent=2))
