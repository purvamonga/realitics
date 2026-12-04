"""XAI quality fixes: number precision, background-note relevance, evidence-linked findings,
source-strength ranking and research presentation."""
import copy
import json
from pathlib import Path

import pytest

from realitics.analyzers.inference_output import from_inference_output
from realitics.explain import build_engine
from realitics.explain.generator import fmt
from realitics.explain.research_kb import (SOURCE_BASIS, ResearchDataError, load_research_claims,
                                           load_source_strength)
from realitics.explain.research_retriever import ResearchRetriever
from realitics.explain.research_selection import select_context
from realitics.explain.types import Statement
from realitics.explain.verifier import verify
from realitics.fusion import aggregate, decide, load_config
from realitics.report import build_report, render_html
from realitics.schemas import Evidence, MediaInfo, Modality

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((ROOT / "tests" / "fixtures" / "inference_output_sample.json").read_text(encoding="utf-8"))
CLAIMS = load_research_claims(ROOT / "research_data" / "research_claims.jsonl")
STRENGTH = ROOT / "research_data" / "research_claim_strength.json"
BASIS = load_source_strength(STRENGTH, {c.id for c in CLAIMS})


@pytest.fixture(scope="module")
def engine():
    return build_engine(root=ROOT)


def explain(engine, data=SAMPLE):
    ev = [e for r in from_inference_output(data) for e in r.evidence]
    return ev, engine.explain(ev)


def finding(out, eid):
    return next(s.text for s in out.findings if s.evidence_ids == [eid])


# --- defect 1: precision --------------------------------------------------------------------------

@pytest.mark.parametrize("v, text", [(0.2941, "0.29"), (-0.001146654, "-0.0011"), (-0.00039213, "-0.00039"),
                                     (0.0, "0.00"), (0.01, "0.01"), (-0.0045042, "-0.0045"), (12.5, "12.50")])
def test_fmt_keeps_meaningful_precision(v, text):
    assert fmt(v) == text


def test_sync_finding_shows_real_value_not_minus_zero(engine):
    _, out = explain(engine)
    t = finding(out, "lipsync-0")
    assert "-0.0011" in t and "-0.00 " not in t and "-0.00:" not in t
    assert not out.used_fallback and not [i for i in out.verification_issues if i.startswith("statement")]


def test_verifier_checks_the_sign_of_numbers():
    e = Evidence(id="s", modality=Modality.LIPSYNC, type="sync_confidence", t_start=0, t_end=1,
                 measured_value=-0.0011, source_model="syncnet", description_key="lipsync.sync_confidence")
    ok = Statement(text="Confidence was -0.0011 in audio-0.", kind="finding", evidence_ids=["s"])
    flipped = Statement(text="Confidence was 0.0011.", kind="finding", evidence_ids=["s"])
    assert verify([ok, flipped], [e], [], []) == {1: ["number 0.0011 not in cited evidence"]}


def test_verifier_accepts_raw_ref_measurements_but_not_invented_numbers():
    e = Evidence(id="v", modality=Modality.VISUAL_TEMPORAL, type="fake_score", t_start=0, t_end=13.33,
                 measured_value=0.29, source_model="m", description_key="visual_temporal.fake_score",
                 raw_refs={"faces_detected": 13, "frames_sampled": 17, "face_gaps": [[1.6667, 3.3333]]})
    good = Statement(text="13 of 17 frames; gap 1.67 s to 3.33 s.", kind="finding", evidence_ids=["v"])
    bad = Statement(text="14 of 17 frames.", kind="finding", evidence_ids=["v"])
    assert verify([good, bad], [e], [], []) == {1: ["number 14 not in cited evidence"]}


# --- defect 2: background notes -------------------------------------------------------------------

def test_visual_temporal_background_is_visual_and_temporal_only(engine):
    ev, _ = explain(engine)
    notes = engine.retriever.retrieve(ev[0], engine.notes)
    assert {n.id for n in notes} == {"visual-quality-not-evidence", "temporal-persistence"}


def test_other_keys_keep_their_background(engine):
    ev, _ = explain(engine)
    by = {e.description_key: e for e in ev}
    audio = {n.id for n in engine.retriever.retrieve(by["audio.synthetic_speech"], engine.notes)}
    sync = {n.id for n in engine.retriever.retrieve(by["lipsync.sync_confidence"], engine.notes)}
    assert audio == {"audio-not-speaker-id", "audio-recording-conditions"}
    assert sync == {"lipsync-mismatch-causes", "lipsync-what-it-measures"}


# --- evidence-linked findings ---------------------------------------------------------------------

def test_visual_temporal_finding_is_combined_with_face_coverage_and_gaps(engine):
    _, out = explain(engine)
    t = finding(out, "visual_temporal-0")
    assert "combined visual-temporal model (Xception frame features with a BiLSTM" in t
    assert "cannot be split into separate visual and temporal results" in t
    assert "13 of 17 sampled frames" in t
    assert "between 1.67 s and 3.33 s and between 7.50 s and 10.83 s" in t


def test_audio_summary_explains_overall_score_without_claiming_patterns(engine):
    _, out = explain(engine)
    t = finding(out, "audio-summary")
    for part in ("mean synthetic-speech score was 0.19", "across 5 segments", "(median 0.16)",
                 "marks 0 of 5 segments as suspicious", "highest-scoring segment was 0.00 s to 3.00 s (score 0.27)",
                 "not a probability", "do not identify the speaker"):
        assert part in t
    assert all("patterns" not in s.text for s in out.findings)
    assert finding(out, "audio-4").startswith("Audio segment 12.00 s to 15.00 s: synthetic-speech score 0.22")


def test_sync_finding_reports_offset_in_frames_and_ms(engine):
    _, out = explain(engine)
    t = finding(out, "lipsync-0")
    for part in ("score at zero offset (-0.0045)", "median score across offsets (-0.0034)",
                 "best-matching offset was -3 frames (-125 ms at 24 fps)", "with score -0.00039",
                 "not a probability of manipulation"):
        assert part in t
    assert "flat" not in t                                               # no forensic reading of curve shape


def test_missing_measurements_fall_back_to_default_template(engine):
    data = copy.deepcopy(SAMPLE)
    del data["video_metadata"]["fps"]
    _, out = explain(engine, data)
    t = finding(out, "lipsync-0")
    assert t.startswith("lipsync analysis (syncnet) measured sync_confidence = -0.0011") and "ms" not in t
    assert not out.used_fallback and not [i for i in out.verification_issues if i.startswith("statement")]


# --- source strength --------------------------------------------------------------------------------

def test_every_claim_has_a_valid_basis():
    assert set(BASIS) == {c.id for c in CLAIMS} and set(BASIS.values()) <= set(SOURCE_BASIS)


@pytest.mark.parametrize("edit, expected", [
    (lambda d: d["claims"].pop("ffpp-2019-xception-face-crop-best"), "has no source-strength basis"),
    (lambda d: d["claims"].update({"ffpp-2019-xception-face-crop-best": "vibes"}), "unknown basis 'vibes'"),
    (lambda d: d["claims"].update({"made-up": "premise"}), "basis given for unknown claim made-up"),
])
def test_strength_file_is_validated(tmp_path, edit, expected):
    d = json.loads(STRENGTH.read_text(encoding="utf-8"))
    edit(d)
    p = tmp_path / "s.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ResearchDataError) as ei:
        load_source_strength(p, {c.id for c in CLAIMS})
    assert any(expected in x for x in ei.value.problems)


def test_measured_ranks_above_stated_above_weak_within_direct_claims():
    r = ResearchRetriever(CLAIMS, BASIS)
    ev = [e for m in from_inference_output(SAMPLE) for e in m.evidence]
    order = {"measured": 0, "stated": 1, "weak": 2}
    for e in ev:
        ctx = r.retrieve(e)
        for group in (ctx.support, ctx.limitation):
            weak = [x.source_strength == "weak" for x in group]
            assert weak == sorted(weak)                                   # weak claims rank below all others
            direct = [x for x in group if "(direct)" in x.rank_reason and x.source_strength != "weak"]
            ranks = [order[x.source_strength] for x in direct]
            assert ranks == sorted(ranks)
            assert all(x.source_strength in x.rank_reason for x in group)


def test_strength_changes_the_visual_temporal_selection():
    ev = from_inference_output(SAMPLE)[0].evidence[0]
    before = select_context(ResearchRetriever(CLAIMS).retrieve(ev))
    after = select_context(ResearchRetriever(CLAIMS, BASIS).retrieve(ev))
    ids = lambda xs: {x.retrieved.claim.id for x in xs}
    assert {"budati-2025-robustness-unvalidated", "guera-2018-unseen-techniques-untested"} <= ids(before.limitation)
    assert not ids(after.limitation) & {"budati-2025-robustness-unvalidated", "guera-2018-unseen-techniques-untested"}
    assert "sabir-2019-rigid-motion-confound" in ids(after.limitation)          # temporal coverage, stated
    assert all(x.retrieved.source_strength != "weak" for x in after.support + after.limitation)


def test_weak_sources_only_fill_slots_when_no_stronger_distinct_point_exists():
    ev = next(e for m in from_inference_output(SAMPLE) for e in m.evidence if e.id == "lipsync-0")
    sel = select_context(ResearchRetriever(CLAIMS, BASIS).retrieve(ev))
    strengths = [x.retrieved.source_strength for x in sel.support]
    assert "zhou-lim-2021-sync-stream-improves-detection" in {x.retrieved.claim.id for x in sel.support}
    assert strengths.count("weak") <= 1 and strengths[-1] == "weak"            # only the last slot, if at all


def test_retriever_without_strength_keeps_previous_order():
    ev = from_inference_output(SAMPLE)[0].evidence[0]
    ctx = ResearchRetriever(CLAIMS).retrieve(ev)
    assert all(x.source_strength is None and "source " not in x.rank_reason for x in ctx.support + ctx.limitation)


# --- research presentation --------------------------------------------------------------------------

def test_research_statements_use_interpretations_and_keep_claims_as_references(engine):
    _, out = explain(engine)
    refs = {c.id: c for c in out.research_references}
    for s in out.research_support + out.research_limitations:
        c = refs[s.research_ids[0]]
        assert s.text == c.realitics_interpretation and s.text != c.claim
        assert out.research_strength[c.id] in ("measured", "stated", "weak")


def test_report_shows_basis_strength_conditions_and_not_run_reason(engine):
    fc = load_config(ROOT / "configs" / "fusion.yaml")
    results = from_inference_output(SAMPLE)
    ev = [e for r in results for e in r.evidence]
    meta = SAMPLE["video_metadata"]
    media = MediaInfo(path=SAMPLE["video_path"], sha256="", duration_s=meta["duration"], fps=meta["fps"],
                      width=meta["width"], height=meta["height"], has_audio=True)
    d = decide(results, fc.decision)
    rep = build_report(media, [], results, aggregate(results, meta["duration"], fc.aggregation), d,
                       engine.explain(ev, d), fc.decision.expected_modalities, "t", {})
    h = render_html(rep)
    assert "Research basis [1] (measured result): " in h and "Conditions: " in h and "Datasets: " in h
    assert "not the performance of the Realitics models" in h
    assert h.count("covered only by the combined visual_temporal result") == 1      # the frame-level visual row
