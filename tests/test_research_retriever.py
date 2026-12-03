import json
from pathlib import Path

import pytest

from realitics.analyzers.inference_output import from_inference_output
from realitics.explain.research_kb import load_research_claims
from realitics.explain.research_retriever import ResearchRetriever
from realitics.explain.types import ClaimType
from realitics.schemas import Evidence, Modality

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((ROOT / "tests" / "fixtures" / "inference_output_sample.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def retriever():
    return ResearchRetriever(load_research_claims(ROOT / "research_data" / "research_claims.jsonl"))


@pytest.fixture(scope="module")
def evidence():
    ev = {e.description_key: e for r in from_inference_output(SAMPLE) for e in r.evidence}
    return ev


def ids(items):
    return [r.claim.id for r in items]


def all_items(ctx):
    return ctx.support + ctx.limitation + ctx.other


def test_visual_temporal_draws_on_both_visual_and_temporal_research(retriever, evidence):
    ctx = retriever.retrieve(evidence["visual_temporal.fake_score"])
    assert ctx.research_keys == ["visual.face_artifact", "temporal.instability"] and ctx.unmapped_reason is None
    keys = {k for r in all_items(ctx) for k in r.claim.description_keys}
    assert {"visual.face_artifact", "temporal.instability"} <= keys
    assert all(set(r.claim.description_keys) & {"visual.face_artifact", "temporal.instability"} for r in all_items(ctx))
    both = next(r for r in all_items(ctx) if r.claim.id == "li-lyu-2019-frame-labels-noisy")
    assert both.matched_via == ["description_key:visual.face_artifact", "description_key:temporal.instability"]
    assert ctx.support and ctx.limitation


def test_audio_retrieval_uses_audio_research_and_ranks_direct_modality_first(retriever, evidence):
    ctx = retriever.retrieve(evidence["audio.synthetic_speech"])
    items = all_items(ctx)
    assert items and all("audio.synthetic_speech" in r.claim.description_keys for r in items)
    for group in (ctx.support, ctx.limitation, ctx.other):
        direct = [r.claim.modality == "audio" for r in group]
        assert direct == sorted(direct, reverse=True)           # audio-modality claims before xai/cross_modal
    assert "asvspoof-2021-asv-vulnerable-to-spoofing" in ids(ctx.other)   # not speaker identification: context only


def test_sync_retrieval_includes_mismatch_research_and_keyless_sync_claims(retriever, evidence):
    ctx = retriever.retrieve(evidence["lipsync.sync_confidence"])
    items = all_items(ctx)
    assert any("lipsync.mismatch" in r.claim.description_keys for r in items)
    keyless = next(r for r in items if r.claim.id == "zhou-lim-2021-sync-stream-improves-detection")
    assert keyless.matched_via == ["evidence_type:joint_audio_visual_sync_modelling"]
    assert not any(r.claim.modality in ("visual", "temporal", "audio") and not r.claim.description_keys for r in items)
    assert "avff-2024-coherence-method-limitations" in ids(ctx.limitation)


def test_support_and_limitation_are_kept_separate(retriever, evidence):
    for e in evidence.values():
        ctx = retriever.retrieve(e)
        assert all(r.claim.claim_type is ClaimType.SUPPORT for r in ctx.support)
        assert all(r.claim.claim_type is ClaimType.LIMITATION for r in ctx.limitation)
        assert all(r.claim.claim_type not in (ClaimType.SUPPORT, ClaimType.LIMITATION) for r in ctx.other)


def test_overlapping_claims_count_as_one_point(retriever, evidence):
    ctx = retriever.retrieve(evidence["audio.synthetic_speech"])
    groups = [r.overlap_group for r in ctx.limitation]
    assert ctx.distinct_limitation_points == len(set(groups)) < len(groups)   # e.g. channel_codec_confound twice
    assert ctx.distinct_support_points == len({r.overlap_group for r in ctx.support})


def test_unknown_evidence_key_returns_empty_context_with_reason(retriever):
    e = Evidence(id="x-0", modality=Modality.CROSSMODAL, type="t", t_start=0, t_end=1, measured_value=0.5,
                 source_model="m", description_key="crossmodal.unknown")
    ctx = retriever.retrieve(e)
    assert ctx.unmapped_reason and "crossmodal.unknown" in ctx.unmapped_reason
    assert all_items(ctx) == [] and ctx.research_keys == []


def test_results_are_deterministic_and_ignore_scores(retriever, evidence):
    for e in evidence.values():
        first = retriever.retrieve(e).model_dump()
        assert retriever.retrieve(e).model_dump() == first
        changed = e.model_copy(update={"measured_value": 0.99, "threshold": 0.5, "confidence": 0.9})
        assert ids(all_items(retriever.retrieve(changed))) == ids(all_items(retriever.retrieve(e)))
    claims = load_research_claims(ROOT / "research_data" / "research_claims.jsonl")
    shuffled = ResearchRetriever(list(reversed(claims)))
    e = evidence["audio.synthetic_speech"]
    assert shuffled.retrieve(e).model_dump() == retriever.retrieve(e).model_dump()


def test_no_duplicate_claim_ids_in_a_context(retriever, evidence):
    for e in evidence.values():
        got = ids(all_items(retriever.retrieve(e)))
        assert len(got) == len(set(got))


def test_retrieve_all_covers_every_evidence_item(retriever):
    ev = [e for r in from_inference_output(SAMPLE) for e in r.evidence]
    out = retriever.retrieve_all(ev)
    assert list(out) == [e.id for e in ev] and len(out) == 8    # visual-temporal, audio summary + 5 segments, sync


def test_duplicate_claim_ids_are_rejected():
    claims = load_research_claims(ROOT / "research_data" / "research_claims.jsonl")
    with pytest.raises(ValueError, match="duplicate"):
        ResearchRetriever(claims + claims[:1])
