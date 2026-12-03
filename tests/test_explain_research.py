import json
from pathlib import Path

import pytest
import yaml

from realitics.analyzers.inference_output import from_inference_output
from realitics.explain import build_engine, research_selection
from realitics.explain.types import ClaimType, Statement
from realitics.explain.verifier import verify
from realitics.fusion import decide
from realitics.fusion.types import DecisionConfig
from realitics.schemas import Evidence, Modality

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((ROOT / "tests" / "fixtures" / "inference_output_sample.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def engine():
    return build_engine(root=ROOT)


@pytest.fixture(scope="module")
def results():
    return from_inference_output(SAMPLE)


@pytest.fixture(scope="module")
def evidence(results):
    return [e for r in results for e in r.evidence]


def engine_with(tmp_path, **research):
    cfg = yaml.safe_load((ROOT / "configs" / "explain.yaml").read_text(encoding="utf-8"))
    if research.get("drop"):
        cfg.pop("research")
    else:
        cfg["research"].update(research)
    p = tmp_path / "explain.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return build_engine(config_path=p.resolve(), root=ROOT)


# --- grounded research statements ---------------------------------------------------------------

def test_sample_gets_grounded_support_and_limitation_per_evidence_key(engine, evidence):
    out = engine.explain(evidence)
    refs = {c.id: c for c in out.research_references}
    for key in ("visual_temporal.fake_score", "audio.synthetic_speech", "lipsync.sync_confidence"):
        ids = {e.id for e in evidence if e.description_key == key}
        sup = [s for s in out.research_support if set(s.evidence_ids) == ids]
        lim = [s for s in out.research_limitations if set(s.evidence_ids) == ids]
        assert 1 <= len(sup) <= 3 and 1 <= len(lim) <= 3
    for s in out.research_support + out.research_limitations:
        [rid] = s.research_ids
        claim = refs[rid]                                         # provenance travels with the explanation
        assert s.text == claim.realitics_interpretation and claim.paper_title and claim.page and claim.source_text
        expected = ClaimType.SUPPORT if s.kind == "research_support" else ClaimType.LIMITATION
        assert claim.claim_type is expected
    assert set(refs) == {s.research_ids[0] for s in out.research_support + out.research_limitations}
    assert not any(i.startswith("research statement") for i in out.verification_issues)


def test_audio_segments_share_one_research_context(engine, evidence):
    out = engine.explain(evidence)
    audio_ids = {e.id for e in evidence if e.modality is Modality.AUDIO}
    audio = [s for s in out.research_support + out.research_limitations if set(s.evidence_ids) & audio_ids]
    assert audio and all(set(s.evidence_ids) == audio_ids for s in audio)          # 5 segments, one context
    ids = [s.research_ids[0] for s in audio]
    assert len(ids) == len(set(ids))


def test_research_is_separate_and_changes_nothing_else(engine, results, evidence, tmp_path):
    d = decide(results, DecisionConfig())
    with_r = engine.explain(evidence, d)
    without = engine_with(tmp_path, drop=True).explain(evidence, d)
    base = ("decision_label", "uncertainty_reasons", "findings", "background", "limitations", "used_fallback",
            "verification_issues")
    assert with_r.model_dump(include=set(base)) == without.model_dump(include=set(base))
    assert not any(s.research_ids for s in with_r.findings + with_r.background + with_r.limitations)
    assert without.research_support == without.research_limitations == without.research_references == []
    assert [r.raw_score for r in results] == [r.raw_score for r in from_inference_output(SAMPLE)]


def test_unchanged_behaviour_for_existing_evidence_keys(engine):
    e = Evidence(id="e1", modality=Modality.LIPSYNC, type="sync_drop", t_start=4.2, t_end=6.8, measured_value=0.31,
                 confidence=0.82, source_model="syncnet_v2", description_key="lipsync.mismatch")
    out = engine.explain([e])
    assert out.findings[0].evidence_ids == ["e1"] and out.verification_issues == [] and not out.used_fallback
    assert out.research_support and out.research_limitations          # lipsync.mismatch maps to itself


def test_no_evidence_means_no_research(engine):
    out = engine.explain([])
    assert out.research_support == out.research_limitations == out.research_notes == []


# --- unavailable research ----------------------------------------------------------------------

def test_missing_research_file_falls_back_to_explanation_without_research(tmp_path, evidence):
    eng = engine_with(tmp_path, claims="research_data/does_not_exist.jsonl")
    out = eng.explain(evidence)
    assert out.findings and out.research_support == [] and out.research_references == []
    assert out.research_notes and out.research_notes[0].startswith("research context unavailable")


def test_research_section_absent_means_research_disabled_silently(tmp_path, evidence):
    out = engine_with(tmp_path, drop=True).explain(evidence)
    assert out.research_support == [] and out.research_notes == []


def test_unmapped_evidence_key_gets_a_note_not_research(engine):
    e = Evidence(id="x1", modality=Modality.CROSSMODAL, type="t", t_start=0, t_end=1, measured_value=0.4,
                 source_model="m", description_key="crossmodal.unknown")
    out = engine.explain([e])
    assert out.research_support == [] and any("x1" in n and "no research mapping" in n for n in out.research_notes)


def test_research_crash_never_breaks_the_explanation(engine, evidence, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("selector exploded")
    monkeypatch.setattr(research_selection, "select_context", boom)
    out = engine.explain(evidence)
    assert out.findings and out.research_support == []
    assert any("selector exploded" in n for n in out.research_notes)


# --- verifier ------------------------------------------------------------------------------------

def research_stmt(engine, rid="asvspoof-2021-la-cm-low-eer", kind="research_support", text=None, eids=("audio-0",)):
    c = engine.research_claims.get(rid)
    return Statement(text=text if text is not None else (c.realitics_interpretation if c else "x"), kind=kind,
                     evidence_ids=list(eids), research_ids=[rid])


def check(engine, evidence, stmt, eligible=None):
    if eligible is None:
        _, eligible, _ = engine.research_statements(evidence)
    return verify([stmt], evidence, engine.notes, engine.banned, engine.research_claims, eligible).get(0, [])


def test_verifier_accepts_a_grounded_statement(engine, evidence):
    assert check(engine, evidence, research_stmt(engine)) == []


@pytest.mark.parametrize("change, expected", [
    (dict(rid="made-up-claim"), "unknown research id made-up-claim"),
    (dict(text="Spoofing countermeasures reached 0.1% EER on this video."), "text differs from the interpretation"),
    (dict(kind="research_limitation"), "research_limitation cites a SUPPORT claim"),
    (dict(rid="ffpp-2019-xception-face-crop-best"), "was not retrieved for evidence audio-0"),
    (dict(eids=("ghost-1",)), "unknown evidence id ghost-1"),
    (dict(eids=()), "not attached to any evidence"),
])
def test_verifier_rejects_ungrounded_research(engine, evidence, change, expected):
    assert any(expected in p for p in check(engine, evidence, research_stmt(engine, **change)))


def test_verifier_rejects_multiple_or_missing_research_ids(engine, evidence):
    s = research_stmt(engine)
    for ids in ([], [s.research_ids[0], "asvspoof-2021-df-overfitting-gap"]):
        assert any("exactly one research claim" in p for p in check(engine, evidence, s.model_copy(update={"research_ids": ids})))


def test_verifier_rejects_research_without_a_knowledge_base(engine, evidence):
    issues = verify([research_stmt(engine)], evidence, engine.notes, engine.banned)
    assert issues[0] == ["research statement but no research knowledge base is loaded"]


def test_research_banned_phrases_match_whole_words_only(engine, evidence):
    rid = "zhou-lim-2021-viseme-phoneme-sync-breaks"
    c = engine.research_claims[rid]
    research = {**engine.research_claims, rid: c.model_copy(update={"realitics_interpretation": "When a modality is faked, sync may break."})}
    _, eligible, _ = engine.research_statements(evidence)
    s = Statement(text="When a modality is faked, sync may break.", kind="research_support",
                  evidence_ids=["lipsync-0"], research_ids=[rid])
    assert verify([s], evidence, engine.notes, engine.banned, research, eligible) == {}
    bad = s.model_copy(update={"text": "The video is fake."})
    research[rid] = c.model_copy(update={"realitics_interpretation": "The video is fake."})
    assert any("banned phrase 'is fake'" in p for p in verify([bad], evidence, engine.notes, engine.banned, research, eligible)[0])


def test_findings_may_not_cite_research(engine, evidence):
    s = Statement(text="x", kind="finding", evidence_ids=["audio-0"], research_ids=["asvspoof-2021-la-cm-low-eer"])
    assert any("cites a research claim" in p for p in check(engine, evidence, s))


def test_engine_drops_tampered_research_and_reports_it(engine, evidence, monkeypatch):
    real = research_selection.select_context

    def tamper(ctx, *a, **k):
        sel = real(ctx, *a, **k)
        if sel.support:
            first = sel.support[0]
            claim = first.retrieved.claim.model_copy(update={
                "realitics_interpretation": first.retrieved.claim.realitics_interpretation + " Confirmed here."})
            sel.support[0] = first.model_copy(update={"retrieved": first.retrieved.model_copy(update={"claim": claim})})
        return sel
    monkeypatch.setattr(research_selection, "select_context", tamper)
    out = engine.explain(evidence)
    assert not any(s.text.endswith("Confirmed here.") for s in out.research_support)
    assert any(i.startswith("research statement") and "text differs" in i for i in out.verification_issues)
    assert out.research_limitations and out.findings                # everything else still ships
