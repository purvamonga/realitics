import pytest

from realitics.explain import build_engine
from realitics.explain.generator import GENERATORS, register_generator
from realitics.explain.kb import load_notes
from realitics.explain.types import Statement
from realitics.schemas import Decision, Evidence, Label, Modality


def ev(i="e1", key="lipsync.mismatch", mod=Modality.LIPSYNC, **kw):
    base = dict(id=i, modality=mod, type="sync_drop", t_start=4.2, t_end=6.8, measured_value=0.31,
                confidence=0.82, source_model="syncnet_v2", description_key=key)
    base.update(kw)
    return Evidence(**base)


@pytest.fixture
def engine():
    return build_engine(root=".")


def test_kb_loads_and_ids_unique():
    notes = load_notes("knowledge_base")
    assert len(notes) >= 8 and len({n.id for n in notes}) == len(notes)


def test_findings_are_evidence_bound_and_verified(engine):
    out = engine.explain([ev()], Decision(label=Label.UNCERTAIN, uncertainty_reasons=["no face track"]))
    assert out.verification_issues == [] and not out.used_fallback
    assert out.findings[0].evidence_ids == ["e1"]
    assert "0.31" in out.findings[0].text and "4.20" in out.findings[0].text
    assert out.decision_label == "UNCERTAIN" and out.uncertainty_reasons == ["no face track"]


def test_background_comes_from_matching_notes_and_is_cited(engine):
    out = engine.explain([ev()])
    ids = {k for s in out.background for k in s.kb_ids}
    assert "lipsync-mismatch-causes" in ids
    assert all(s.kb_ids for s in out.background + out.limitations)


def test_limitations_always_present(engine):
    out = engine.explain([])
    assert out.findings == [] and len(out.limitations) >= 2


def test_unknown_key_uses_default_template(engine):
    out = engine.explain([ev(key="made.up_key")])
    assert out.findings and out.verification_issues == []


def test_dishonest_generator_is_rejected_and_falls_back(tmp_path):
    @register_generator("liar")
    class Liar:
        def generate(self, evidence, retrieved, global_notes):
            return [Statement(text="This video is fake with 99.9 certainty.", kind="finding", evidence_ids=["e1"]),
                    Statement(text="Invented timestamp 12.34 s.", kind="finding", evidence_ids=["nope"])]
    try:
        cfg = open("configs/explain.yaml").read().replace("name: template", "name: liar")
        p = tmp_path / "explain.yaml"; p.write_text(cfg)
        eng = build_engine(config_path=p.resolve(), root=".")
        out = eng.explain([ev()])
        assert out.used_fallback
        assert all("fake" not in s.text for s in out.findings)
        assert out.findings and out.findings[0].evidence_ids == ["e1"]
    finally:
        GENERATORS.pop("liar", None)


def test_verifier_blocks_unsupported_number(engine):
    from realitics.explain.verifier import verify
    bad = Statement(text="Score was 0.99 at 4.20 s.", kind="finding", evidence_ids=["e1"])
    assert 0 in verify([bad], [ev()], engine.notes, engine.banned)


def test_background_must_match_note_text(engine):
    from realitics.explain.verifier import verify
    s = Statement(text="Something else entirely.", kind="background", kb_ids=["lipsync-mismatch-causes"])
    assert 0 in verify([s], [ev()], engine.notes, engine.banned)
