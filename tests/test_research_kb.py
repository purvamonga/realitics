import json
from pathlib import Path

import pytest

from realitics.explain.research_kb import ResearchDataError, load_research_claims
from realitics.explain.types import ClaimType, ResearchClaim

REAL = Path(__file__).resolve().parents[1] / "research_data" / "research_claims.jsonl"


def rec(i="c1", **kw):
    base = dict(id=i, modality="audio", evidence_type="channel_codec_confound",
                description_keys=["audio.synthetic_speech"], claim_type="LIMITATION",
                source_text="Verbatim passage.", claim="Faithful summary.", realitics_interpretation="Cautious note.",
                conditions=None, datasets=[], manipulation_types=[], paper_title="A paper", authors=["A. Author"],
                year=2021, venue=None, section=None, page=3, doi=None, source_url=None)
    base.update(kw)
    return base


def write(tmp_path, *lines):
    p = tmp_path / "claims.jsonl"
    p.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return p


def problems(path):
    with pytest.raises(ResearchDataError) as ei:
        load_research_claims(path)
    return ei.value.problems


def test_current_research_claims_load():
    claims = load_research_claims(REAL)
    assert len(claims) == 74
    assert len({c.id for c in claims}) == 74
    assert all(isinstance(c, ResearchClaim) and isinstance(c.claim_type, ClaimType) for c in claims)
    assert {c.claim_type for c in claims} == set(ClaimType)


def test_valid_file_returns_claims_and_skips_blank_lines(tmp_path):
    claims = load_research_claims(write(tmp_path, rec("a"), "", rec("b", claim_type="SUPPORT")))
    assert [c.id for c in claims] == ["a", "b"] and claims[1].claim_type is ClaimType.SUPPORT


def test_invalid_claim_type_is_rejected(tmp_path):
    [p] = problems(write(tmp_path, rec("a"), rec("bad", claim_type="PROOF")))
    assert p.startswith("line 2 (id 'bad'): claim_type:")


def test_malformed_json_names_the_line(tmp_path):
    [p] = problems(write(tmp_path, rec("a"), '{"id": "b", "claim": '))
    assert p.startswith("line 2: malformed JSON")


def test_non_object_line_is_rejected(tmp_path):
    [p] = problems(write(tmp_path, "[1, 2]"))
    assert p == "line 1: expected a JSON object, got list"


def test_duplicate_ids_are_reported_with_first_occurrence(tmp_path):
    [p] = problems(write(tmp_path, rec("a"), rec("b"), rec("a")))
    assert p == "line 3 (id 'a'): duplicate id, first used on line 1"


@pytest.mark.parametrize("field", ["id", "claim_type", "source_text", "paper_title", "page", "doi", "conditions"])
def test_missing_field_is_rejected_even_if_nullable(tmp_path, field):
    r = rec("a")
    del r[field]
    [p] = problems(write(tmp_path, r))
    assert f"{field}: Field required" in p


@pytest.mark.parametrize("change", [dict(source_text=""), dict(authors=[]), dict(page=0),
                                    dict(modality="crossmodal"), dict(description_keys=["audio.fake"])])
def test_invalid_values_are_rejected(tmp_path, change):
    assert len(problems(write(tmp_path, rec("a", **change)))) == 1


def test_unknown_field_is_rejected(tmp_path):
    [p] = problems(write(tmp_path, rec("a", evidence_strength="high")))
    assert "evidence_strength: Extra inputs are not permitted" in p


def test_all_problems_are_reported_together(tmp_path):
    err = problems(write(tmp_path, "not json", rec("a", claim_type="X"), rec("b"), rec("b")))
    assert [p.split(":")[0] for p in err] == ["line 1", "line 2 (id 'a')", "line 4 (id 'b')"]
