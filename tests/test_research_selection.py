import json
from pathlib import Path

import pytest

from realitics.analyzers.inference_output import from_inference_output
from realitics.explain.research_kb import load_research_claims
from realitics.explain.research_retriever import ResearchRetriever
from realitics.explain.research_selection import select_context
from realitics.explain.types import ClaimType, ResearchClaim, ResearchContext, RetrievedClaim

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((ROOT / "tests" / "fixtures" / "inference_output_sample.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def contexts():
    r = ResearchRetriever(load_research_claims(ROOT / "research_data" / "research_claims.jsonl"))
    ev = {e.description_key: e for m in from_inference_output(SAMPLE) for e in m.evidence}
    return {k: r.retrieve(e) for k, e in ev.items()}


def rc(i, group, claim_type="SUPPORT", modality="audio"):
    c = ResearchClaim(id=i, modality=modality, evidence_type=group, description_keys=["audio.synthetic_speech"],
                      claim_type=claim_type, source_text="s", claim="c", realitics_interpretation="r",
                      conditions=None, datasets=[], manipulation_types=[], paper_title="P", authors=["A"],
                      year=2020, venue=None, section=None, page=1, doi=None, source_url=None)
    return RetrievedClaim(claim=c, matched_via=["description_key:audio.synthetic_speech"], rank_reason="r",
                          overlap_group=group)


def ctx(support=(), limitation=(), key="audio.synthetic_speech"):
    return ResearchContext(evidence_id="e", evidence_key=key,
                           research_keys=["audio.synthetic_speech"], support=list(support), limitation=list(limitation))


def ids(items):
    return [s.retrieved.claim.id for s in items]


def test_at_most_three_support_and_three_limitation(contexts):
    for c in contexts.values():
        sel = select_context(c)
        assert len(sel.support) <= 3 and len(sel.limitation) <= 3
        assert sel.support_candidates == len(c.support) and sel.limitation_candidates == len(c.limitation)
    sel = select_context(contexts["visual_temporal.fake_score"])
    assert len(sel.support) == 3 and len(sel.limitation) == 3


def test_custom_limits_are_respected(contexts):
    sel = select_context(contexts["audio.synthetic_speech"], max_support=1, max_limitation=2)
    assert len(sel.support) == 1 and len(sel.limitation) == 2


def test_support_and_limitation_stay_separate(contexts):
    for c in contexts.values():
        sel = select_context(c)
        assert all(s.retrieved.claim.claim_type is ClaimType.SUPPORT for s in sel.support)
        assert all(s.retrieved.claim.claim_type is ClaimType.LIMITATION for s in sel.limitation)


def test_distinct_overlap_groups_preferred_over_higher_ranked_repeat():
    sel = select_context(ctx(support=[rc("a", "g1"), rc("b", "g1"), rc("c", "g2"), rc("d", "g3")]))
    assert ids(sel.support) == ["a", "c", "d"] and not any(s.repeats_overlap_group for s in sel.support)
    assert [s.candidate_rank for s in sel.support] == [1, 3, 4]


def test_real_audio_support_skips_repeated_countermeasure_point(contexts):
    c = contexts["audio.synthetic_speech"]
    assert [r.overlap_group for r in c.support[:2]] == ["synthetic_speech_countermeasure"] * 2
    sel = select_context(c)
    groups = [s.retrieved.overlap_group for s in sel.support]
    assert len(groups) == len(set(groups)) == 3


def test_repeats_only_fill_when_no_new_group_is_left():
    sel = select_context(ctx(support=[rc("a", "g1"), rc("b", "g1"), rc("c", "g2")]))
    assert ids(sel.support) == ["a", "b", "c"]
    assert [s.repeats_overlap_group for s in sel.support] == [False, True, False]
    assert "not independent confirmation" in sel.support[1].selection_reason


def test_fewer_candidates_than_limit():
    sel = select_context(ctx(support=[rc("a", "g1")], limitation=[rc("l1", "h1", "LIMITATION")]))
    assert ids(sel.support) == ["a"] and ids(sel.limitation) == ["l1"]


def test_empty_and_unmapped_results():
    empty = select_context(ctx())
    assert empty.support == [] and empty.limitation == [] and empty.support_candidates == 0
    unmapped = ResearchContext(evidence_id="x", evidence_key="unknown.key", unmapped_reason="no research mapping")
    sel = select_context(unmapped)
    assert sel.support == [] and sel.limitation == [] and sel.unmapped_reason == "no research mapping"


def test_selection_is_deterministic(contexts):
    for c in contexts.values():
        assert select_context(c).model_dump() == select_context(c).model_dump()


def test_provenance_and_reasons_are_preserved(contexts):
    for c in contexts.values():
        for s in select_context(c).support + select_context(c).limitation:
            claim = s.retrieved.claim
            assert claim.paper_title and claim.source_text and claim.page
            assert s.retrieved.matched_via and s.retrieved.rank_reason
            assert s.selection_reason.startswith(f"rank {s.candidate_rank} of ")


VT = "visual_temporal.fake_score"


def test_real_visual_temporal_selection_covers_visual_and_temporal(contexts):
    sel = select_context(contexts[VT])
    for items in (sel.support, sel.limitation):
        mods = [s.retrieved.claim.modality for s in items]
        assert len(items) == 3 and "visual" in mods and "temporal" in mods
        assert len({s.retrieved.overlap_group for s in items}) == 3
        assert [s.candidate_rank for s in items] == sorted(s.candidate_rank for s in items)
    temporal = [s for s in sel.limitation if s.retrieved.claim.modality == "temporal"]
    assert "selected to cover temporal research" in temporal[0].selection_reason


def test_low_ranked_temporal_claim_is_pulled_in_for_coverage():
    sel = select_context(ctx(support=[rc("v1", "g1", modality="visual"), rc("v2", "g2", modality="visual"),
                                      rc("v3", "g3", modality="visual"), rc("t1", "g4", modality="temporal")], key=VT))
    assert ids(sel.support) == ["v1", "v2", "t1"]


def test_coverage_prefers_a_temporal_claim_with_a_new_overlap_group():
    sel = select_context(ctx(support=[rc("v1", "g1", modality="visual"), rc("t1", "g1", modality="temporal"),
                                      rc("t2", "g2", modality="temporal"), rc("v2", "g3", modality="visual")], key=VT))
    assert ids(sel.support) == ["v1", "t2", "v2"] and not any(s.repeats_overlap_group for s in sel.support)


def test_coverage_is_not_forced_when_a_modality_has_no_claim():
    sel = select_context(ctx(support=[rc("v1", "g1", modality="visual"), rc("v2", "g1", modality="visual"),
                                      rc("v3", "g2", modality="visual"), rc("m1", "g3", modality="multimodal")], key=VT))
    assert ids(sel.support) == ["v1", "v3", "m1"]


def test_coverage_rule_does_not_apply_to_audio_or_sync():
    claims = [rc("v1", "g1", modality="visual"), rc("v2", "g2", modality="visual"),
              rc("v3", "g3", modality="visual"), rc("t1", "g4", modality="temporal")]
    for key in ("audio.synthetic_speech", "lipsync.sync_confidence"):
        assert ids(select_context(ctx(support=claims, key=key)).support) == ["v1", "v2", "v3"]
