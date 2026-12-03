import copy
import json
from pathlib import Path

import pytest

from realitics.analyzers.inference_output import from_inference_output
from realitics.fusion import aggregate, decide
from realitics.fusion.types import AggregationConfig, DecisionConfig
from realitics.schemas import Modality, Status

SAMPLE = json.loads((Path(__file__).parent / "fixtures" / "inference_output_sample.json").read_text(encoding="utf-8"))


@pytest.fixture
def data():
    return copy.deepcopy(SAMPLE)


def by(results):
    return {r.modality: r for r in results}


def test_normal_output_gives_three_ok_uncalibrated_results(data):
    rs = by(from_inference_output(data))
    assert set(rs) == {Modality.VISUAL_TEMPORAL, Modality.AUDIO, Modality.LIPSYNC}
    for r in rs.values():
        assert r.status is Status.OK and r.calibrated_score is None and r.reliability == 0.0
        assert r.model_id and r.score_semantics
    assert rs[Modality.VISUAL_TEMPORAL].raw_score == SAMPLE["visual_temporal"]["fake_score"]
    assert rs[Modality.AUDIO].raw_score == SAMPLE["audio"]["fake_score"]
    assert rs[Modality.LIPSYNC].raw_score == SAMPLE["sync"]["confidence"]


def test_visual_temporal_stays_combined_and_is_never_split(data):
    results = from_inference_output(data)
    keys = {e.description_key for r in results for e in r.evidence}
    assert not any(k.startswith(("visual.", "temporal.")) for k in keys)
    assert not any(r.modality in (Modality.VISUAL, Modality.TEMPORAL) for r in results)
    vt = by(results)[Modality.VISUAL_TEMPORAL]
    [e] = vt.evidence
    ts = SAMPLE["visual_temporal"]["timestamps"]
    assert (e.modality, e.description_key, e.source_model) == (Modality.VISUAL_TEMPORAL, "visual_temporal.fake_score",
                                                              "xception+bilstm")
    assert (e.t_start, e.t_end, e.measured_value) == (ts[0], ts[-1], SAMPLE["visual_temporal"]["fake_score"])
    assert e.threshold is None and e.confidence is None
    assert e.raw_refs["timestamps"] == ts and e.raw_refs["faces_detected"] == 13 and e.raw_refs["faces_failed"] == 4
    assert vt.details["upstream_severity"] == "low"


def test_audio_segments_are_localized_evidence(data):
    a = by(from_inference_output(data))[Modality.AUDIO]
    segs = SAMPLE["audio"]["segments"]
    seg_ev = [e for e in a.evidence if e.type == "segment_fake_score"]
    assert [(e.t_start, e.t_end, e.measured_value) for e in seg_ev] == [(s["start"], s["end"], s["fake_score"])
                                                                      for s in segs]
    assert {e.description_key for e in a.evidence} == {"audio.synthetic_speech"}
    assert len({e.id for e in a.evidence}) == 6
    assert a.details["highest_scoring_segment"] == SAMPLE["audio"]["highest_scoring_segment"]
    assert a.details["fake_score_median"] == SAMPLE["audio"]["fake_score_median"]


def test_sync_measurements_are_preserved_without_a_mismatch_claim(data):
    s = by(from_inference_output(data))[Modality.LIPSYNC]
    [e] = s.evidence
    assert e.description_key == "lipsync.sync_confidence"          # not lipsync.mismatch: no calibrated threshold
    assert e.measured_value == SAMPLE["sync"]["confidence"] and e.threshold is None
    assert (e.t_start, e.t_end) == (0.0, SAMPLE["video_metadata"]["duration"])
    assert e.raw_refs["best_offset"] == -3 and len(e.raw_refs["offset_curve"]) == 31
    assert e.raw_refs["offset_curve"][0] == SAMPLE["sync"]["score_at_zero"]
    # confidence = score at zero offset minus the median over offsets (same definition as analyzers/lipsync)
    assert e.measured_value == pytest.approx(e.raw_refs["score_at_zero"] - e.raw_refs["median_offset_score"])
    assert s.details["sync_quality"] == "MODERATE"


def test_upstream_conclusions_are_not_turned_into_evidence(data):
    text = json.dumps([e.model_dump() for r in from_inference_output(data) for e in r.evidence])
    assert "authentic" not in text and "LIKELY_REAL" not in text and "No significant" not in text
    assert "MODERATE" not in text and '"low"' not in text                      # upstream labels stay out of evidence


@pytest.mark.parametrize("change, reason", [
    (lambda d: d["audio"].update(available=False, fake_score=None), "reported unavailable"),
    (lambda d: d["audio"].update(available=False, error="no audio stream"), "inference error: no audio stream"),
    (lambda d: d.pop("audio"), "missing from inference output"),
    (lambda d: d["audio"].update(fake_score=None), "no fake_score"),
])
def test_unavailable_modality_has_reason_and_no_evidence(data, change, reason):
    change(data)
    rs = by(from_inference_output(data))
    a = rs[Modality.AUDIO]
    assert a.status is Status.UNAVAILABLE and reason in a.status_reason and a.evidence == [] and a.raw_score is None
    assert rs[Modality.VISUAL_TEMPORAL].status is Status.OK and rs[Modality.LIPSYNC].status is Status.OK


def test_top_level_error_makes_everything_unavailable(data):
    data["error"] = "decoder crashed"
    assert all(r.status is Status.UNAVAILABLE and "decoder crashed" in r.status_reason
               for r in from_inference_output(data))


def test_missing_localization_keeps_score_but_emits_no_evidence(data):
    data["visual_temporal"]["timestamps"] = []
    del data["video_metadata"]["duration"]
    rs = by(from_inference_output(data))
    assert rs[Modality.VISUAL_TEMPORAL].raw_score is not None and rs[Modality.VISUAL_TEMPORAL].evidence == []
    assert rs[Modality.LIPSYNC].raw_score is not None and rs[Modality.LIPSYNC].evidence == []


def test_results_flow_through_aggregation_and_cannot_vote(data):
    results = from_inference_output(data)
    agg = aggregate(results, SAMPLE["video_metadata"]["duration"], AggregationConfig())
    assert Modality.VISUAL_TEMPORAL in agg.persistence
    d = decide(results, DecisionConfig(thresholds_frozen=True))
    assert d.label.value == "UNCERTAIN" and d.modalities_used == []
    assert any("visual: not analyzed" in r for r in d.uncertainty_reasons)


def test_audio_summary_evidence_carries_overall_measurements(data):
    a = by(from_inference_output(data))[Modality.AUDIO]
    summary = a.evidence[0]
    assert (summary.id, summary.type, summary.measured_value) == ("audio-summary", "mean_fake_score",
                                                                 SAMPLE["audio"]["fake_score"])
    assert (summary.t_start, summary.t_end) == (0.0, 15.0)
    assert summary.raw_refs == {k: SAMPLE["audio"][k] for k in ("fake_score_median", "segments_analyzed",
                                                                 "segments_suspicious", "highest_scoring_segment")}


def test_visual_face_gaps_are_interior_gaps_between_detections(data):
    [e] = by(from_inference_output(data))[Modality.VISUAL_TEMPORAL].evidence
    ts = SAMPLE["visual_temporal"]["timestamps"]
    assert e.raw_refs["face_gaps"] == [[ts[2], ts[3]], [ts[8], ts[9]]]      # 1.67->3.33 s and 7.5->10.83 s


def test_sync_offset_in_ms_uses_video_fps(data):
    [e] = by(from_inference_output(data))[Modality.LIPSYNC].evidence
    assert e.raw_refs["fps"] == 24.0 and e.raw_refs["best_offset_ms"] == -125.0
    del data["video_metadata"]["fps"]
    [e] = by(from_inference_output(data))[Modality.LIPSYNC].evidence
    assert "best_offset_ms" not in e.raw_refs and "fps" not in e.raw_refs     # never guessed
