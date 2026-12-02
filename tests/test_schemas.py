import pytest
from pydantic import ValidationError

from realitics.schemas import Decision, Evidence, Label, Modality, ModalityResult, Status


def test_uncertain_decision_with_reasons():
    d = Decision(label=Label.UNCERTAIN, uncertainty_reasons=["no audio track"])
    assert d.label is Label.UNCERTAIN


def test_confidence_bounds_enforced():
    with pytest.raises(ValidationError):
        Evidence(id="e1", modality=Modality.AUDIO, type="x", t_start=0, t_end=1,
                 measured_value=0.5, confidence=1.5, source_model="m", description_key="k")


def test_unavailable_modality_needs_no_score():
    r = ModalityResult(modality=Modality.AUDIO, status=Status.UNAVAILABLE,
                       status_reason="no audio track")
    assert r.raw_score is None and r.evidence == []
