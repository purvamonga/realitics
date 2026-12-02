import pytest

from realitics.fusion import aggregate, decide, load_config
from realitics.fusion.types import AggregationConfig, DecisionConfig
from realitics.schemas import Evidence, Label, Modality, ModalityResult, Status

AGG = AggregationConfig(merge_gap_s=1.0)


def ev(i, mod, t0, t1, key="lipsync.mismatch", v=0.2):
    return Evidence(id=i, modality=mod, type="x", t_start=t0, t_end=t1, measured_value=v,
                    source_model="m", description_key=key)


def res(mod, evs=(), status=Status.OK, cal=None, rel=0.9, reason=None):
    return ModalityResult(modality=mod, status=status, status_reason=reason, calibrated_score=cal,
                          reliability=rel, evidence=list(evs))


L, A, V, T = Modality.LIPSYNC, Modality.AUDIO, Modality.VISUAL, Modality.TEMPORAL


# ---------- stage 6 ----------
def test_nearby_evidence_merges_and_distant_does_not():
    r = res(L, [ev("a", L, 1, 2), ev("b", L, 2.5, 3.5), ev("c", L, 8, 9)])
    tl = aggregate([r], 10, AGG).timeline
    assert [(t.t_start, t.t_end, t.evidence_ids) for t in tl] == [(1, 3.5, ["a", "b"]), (8, 9, ["c"])]


def test_different_kinds_stay_separate_and_timeline_is_time_ordered():
    r = res(A, [ev("x", A, 5, 6, "audio.synthetic_speech")])
    r2 = res(L, [ev("y", L, 1, 2)])
    tl = aggregate([r, r2], 10, AGG).timeline
    assert [t.evidence_ids for t in tl] == [["y"], ["x"]] and [t.id for t in tl] == ["ev-0", "ev-1"]


def test_persistence_uses_union_of_overlapping_intervals():
    r = res(L, [ev("a", L, 0, 4), ev("b", L, 2, 6, "other.key")])
    p = aggregate([r], 10, AGG).persistence[L]
    assert p.affected_s == 6 and p.affected_fraction == pytest.approx(0.6) and p.longest_event_s == 4 and p.n_events == 2


def test_co_occurrence_across_modalities_only():
    agg = aggregate([res(L, [ev("a", L, 1, 3), ev("a2", L, 20, 21)]),
                     res(A, [ev("b", A, 2, 4, "audio.synthetic_speech")])], 30, AGG)
    assert len(agg.co_occurrences) == 1
    c = agg.co_occurrences[0]
    assert set(c.modalities) == {L, A} and (c.t_start, c.t_end) == (2, 3)


def test_no_evidence_gives_empty_aggregation():
    agg = aggregate([res(L)], 10, AGG)
    assert agg.timeline == [] and agg.persistence == {} and agg.co_occurrences == []


# ---------- stage 8 ----------
FROZEN = DecisionConfig(thresholds_frozen=True)


def test_shipped_config_cannot_produce_a_verdict():
    cfg = load_config("configs/fusion.yaml").decision
    d = decide([res(A, cal=0.99), res(L, cal=0.99)], cfg)
    assert d.label is Label.UNCERTAIN and any("not been validated and frozen" in r for r in d.uncertainty_reasons)


def test_degraded_lipsync_today_gives_uncertain_with_reason():
    d = decide([res(L, status=Status.DEGRADED, reason="mismatch threshold not set")], FROZEN)
    assert d.label is Label.UNCERTAIN
    assert any("lipsync: degraded" in r and "threshold not set" in r for r in d.uncertainty_reasons)
    assert {Modality.VISUAL, Modality.TEMPORAL, Modality.AUDIO} <= set(d.modalities_missing)


def test_two_agreeing_fake_votes_give_likely_fake_with_evidence_ids():
    e = [ev("e1", A, 1, 2)]
    d = decide([res(A, e, cal=0.9), res(L, [ev("e2", L, 1, 2)], cal=0.8), res(V, cal=0.5)], FROZEN)
    assert d.label is Label.LIKELY_FAKE and set(d.contributing_evidence_ids) == {"e1", "e2"} and d.uncertainty_reasons == []


def test_one_fake_vote_is_not_enough():
    d = decide([res(A, cal=0.95), res(L, cal=0.5)], FROZEN)
    assert d.label is Label.UNCERTAIN


def test_all_usable_real_gives_likely_real_but_not_with_inconclusive_mix():
    assert decide([res(A, cal=0.1), res(L, cal=0.2)], FROZEN).label is Label.LIKELY_REAL
    assert decide([res(A, cal=0.1), res(L, cal=0.2), res(V, cal=0.5)], FROZEN).label is Label.UNCERTAIN


def test_contradiction_is_uncertain_and_names_both_sides():
    d = decide([res(A, cal=0.95), res(L, cal=0.05)], FROZEN)
    assert d.label is Label.UNCERTAIN and any("contradict" in r and "audio" in r and "lipsync" in r for r in d.uncertainty_reasons)


def test_too_few_usable_modalities():
    d = decide([res(A, cal=0.99)], FROZEN)
    assert d.label is Label.UNCERTAIN and any("only 1 usable" in r for r in d.uncertainty_reasons)


def test_unreliable_modality_cannot_vote_and_raw_only_cannot_vote():
    d = decide([res(A, cal=0.99, rel=0.1), res(L, cal=None)], FROZEN)
    assert d.label is Label.UNCERTAIN
    assert any("reliability 0.10" in r for r in d.uncertainty_reasons) and any("no calibrated score" in r for r in d.uncertainty_reasons)


def test_multiple_faces_block_real_but_not_fake():
    assert decide([res(A, cal=0.1), res(L, cal=0.1)], FROZEN, multiple_faces=True).label is Label.UNCERTAIN
    assert decide([res(A, cal=0.9), res(L, cal=0.9)], FROZEN, multiple_faces=True).label is Label.LIKELY_FAKE


def test_unavailable_modality_is_listed_as_missing_with_reason():
    d = decide([res(A, status=Status.UNAVAILABLE, reason="no audio track")], FROZEN)
    assert Modality.AUDIO in d.modalities_missing and any("no audio track" in r for r in d.uncertainty_reasons)


def test_note_never_claims_proof():
    d = decide([res(A, cal=0.9), res(L, cal=0.9)], FROZEN)
    assert "not proof" in d.confidence_note and d.fused_score == pytest.approx(0.9)
