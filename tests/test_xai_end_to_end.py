"""End-to-end XAI flow: inference output -> evidence adapter -> research retrieval/selection ->
ExplanationEngine/verifier -> report builder -> JSON/HTML."""
import json
from pathlib import Path

import pytest
import yaml

from realitics.analyzers.inference_output import from_inference_output
from realitics.explain import build_engine
from realitics.explain.research_kb import load_research_claims
from realitics.explain.research_retriever import ResearchRetriever
from realitics.explain.types import ClaimType
from realitics.fusion import aggregate, decide, load_config
from realitics.report import build_report, render_html, write_report
from realitics.report.builder import format_citation
from realitics.report.types import ForensicReport
from realitics.schemas import MediaInfo, Modality

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((ROOT / "tests" / "fixtures" / "inference_output_sample.json").read_text(encoding="utf-8"))
FC = load_config(ROOT / "configs" / "fusion.yaml")
CLAIMS = {c.id: c for c in load_research_claims(ROOT / "research_data" / "research_claims.jsonl")}


def engine(tmp_path=None, **research):
    if not research:
        return build_engine(root=ROOT)
    cfg = yaml.safe_load((ROOT / "configs" / "explain.yaml").read_text(encoding="utf-8"))
    if research.get("drop"):
        cfg.pop("research")
    else:
        cfg["research"].update(research)
    p = tmp_path / "explain.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return build_engine(config_path=p.resolve(), root=ROOT)


def run(eng):
    """The whole flow from the inference JSON to a ForensicReport."""
    meta = SAMPLE["video_metadata"]
    media = MediaInfo(path=SAMPLE["video_path"], sha256="", duration_s=meta["duration"], fps=meta["fps"],
                      width=meta["width"], height=meta["height"], has_audio=SAMPLE["audio"]["available"],
                      n_frames=meta["total_frames"])
    results = from_inference_output(SAMPLE)
    evidence = [e for r in results for e in r.evidence]
    agg = aggregate(results, media.duration_s, FC.aggregation)
    decision = decide(results, FC.decision)
    explanation = eng.explain(evidence, decision)
    return build_report(media, [], results, agg, decision, explanation, FC.decision.expected_modalities, "test", {})


@pytest.fixture(scope="module")
def report():
    return run(engine())


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    return run(engine(tmp_path_factory.mktemp("cfg"), drop=True))


def cited(r):
    ex = r.explanation
    return [x for s in ex.research_support + ex.research_limitations for x in s.research_ids]


def test_model_findings_verdict_and_scores_are_unchanged_by_research(report, plain):
    assert report.explanation.findings == plain.explanation.findings and report.explanation.findings
    assert report.explanation.background == plain.explanation.background
    assert report.explanation.limitations == plain.explanation.limitations
    assert report.decision == plain.decision
    assert report.modality_results == plain.modality_results and report.timeline == plain.timeline
    adapter = {r.modality: r.raw_score for r in from_inference_output(SAMPLE)}
    assert {r.modality: r.raw_score for r in report.modality_results} == adapter
    assert adapter[Modality.VISUAL_TEMPORAL] == SAMPLE["visual_temporal"]["fake_score"]


def test_support_and_limitation_stay_separate(report):
    ex = report.explanation
    assert ex.research_support and ex.research_limitations
    assert all(CLAIMS[s.research_ids[0]].claim_type is ClaimType.SUPPORT for s in ex.research_support)
    assert all(CLAIMS[s.research_ids[0]].claim_type is ClaimType.LIMITATION for s in ex.research_limitations)
    assert {x.claim_type for c in report.research_citations for x in c.claims} == {"SUPPORT", "LIMITATION"}


def test_only_verified_retrieved_claims_appear_with_verbatim_wording(report):
    ex = report.explanation
    assert not any(i.startswith("research statement") for i in ex.verification_issues)
    retriever = ResearchRetriever(list(CLAIMS.values()))
    evidence = {e.id: e for r in report.modality_results for e in r.evidence}
    for s in ex.research_support + ex.research_limitations:
        [rid] = s.research_ids
        assert s.text == CLAIMS[rid].realitics_interpretation                 # verbatim user-facing text
        for eid in s.evidence_ids:
            ctx = retriever.retrieve(evidence[eid])
            assert rid in {r.claim.id for r in ctx.support + ctx.limitation}


def test_references_match_exactly_the_claims_cited(report):
    ids = cited(report)
    refs = [c.id for c in report.explanation.research_references]
    assert sorted(refs) == sorted(set(ids)) and len(refs) == len(set(refs))
    assert [x.claim_id for c in report.research_citations for x in c.claims] == refs     # every cited claim, once
    assert [c.number for c in report.research_citations] == list(range(1, len(report.research_citations) + 1))
    for c in report.research_citations:
        for x in c.claims:
            claim = CLAIMS[x.claim_id]
            assert claim.paper_title in c.citation and x.source_text == claim.source_text and c.page == claim.page
    texts = [c.citation for c in report.research_citations]
    assert len(texts) == len(set(texts))                                  # no reference listed twice
    for c in report.research_citations:                                   # merged refs share paper, section, page
        assert len({(CLAIMS[x.claim_id].paper_title, CLAIMS[x.claim_id].section, CLAIMS[x.claim_id].page)
                    for x in c.claims}) == 1


def test_repeated_audio_segments_do_not_duplicate_research(report):
    audio_ids = {e.id for r in report.modality_results if r.modality is Modality.AUDIO for e in r.evidence}
    assert len(audio_ids) == 6                                         # summary + 5 segments
    audio = [s for s in report.explanation.research_support + report.explanation.research_limitations
             if set(s.evidence_ids) & audio_ids]
    assert 0 < len(audio) <= 6 and all(set(s.evidence_ids) == audio_ids for s in audio)
    assert len(cited(report)) == len(set(cited(report)))           # each claim cited once across the report


def test_json_report_separates_findings_research_and_references(report, tmp_path):
    j, _ = write_report(report, tmp_path)
    data = json.loads(j.read_text(encoding="utf-8"))
    ex = data["explanation"]
    assert ex["findings"] and ex["research_support"] and ex["research_limitations"] and ex["research_references"]
    assert all(not s["research_ids"] for s in ex["findings"])
    assert data["research_citations"][0]["citation"] and data["research_citations"][0]["claims"][0]["claim_id"]
    assert ForensicReport.model_validate(data).model_dump_json() == report.model_dump_json()


def test_html_shows_sections_and_readable_citations(report):
    h = render_html(report)
    for heading in ("Model findings", "Research context", "Research support", "Research limitations", "References"):
        assert f">{heading}<" in h
    assert h.index("Model findings") < h.index("Research context") < h.index("References")
    assert "not evidence about this video" in h
    for c in report.research_citations:
        assert format_citation(CLAIMS[c.claims[0].claim_id]).split(". ")[1].replace("&", "&amp;") in h   # title shown
        assert all(f"claim {x.claim_id}" in h for x in c.claims)
    assert "https://doi.org/10.21437/ASVSPOOF.2021-8" in h and "[1]" in h
    assert "Applies to: audio-summary, audio-0, audio-1, audio-2, audio-3, audio-4" in h


def test_report_without_research_still_works(plain):
    assert plain.research_citations == [] and plain.explanation.research_support == []
    h = render_html(plain)
    assert "Model findings" in h and "Research context" not in h and ">References<" not in h


def test_report_with_unavailable_research_shows_a_note(tmp_path):
    r = run(engine(tmp_path, claims="research_data/missing.jsonl"))
    assert r.research_citations == [] and r.explanation.findings
    h = render_html(r)
    assert "Research note: research context unavailable" in h and "Research context<" not in h


def test_citation_format_and_safe_links():
    c = next(iter(CLAIMS.values())).model_copy(update={
        "authors": ["A", "B", "C", "D"], "year": None, "venue": None, "section": None, "page": 2,
        "paper_title": "T <x>", "doi": None, "source_url": "javascript:alert(1)"})
    assert format_citation(c) == "A, B, C et al. (n.d.). T <x>. PDF p. 2."
    r = run(engine())
    first = r.research_citations[0].model_copy(update={"citation": format_citation(c), "url": c.source_url})
    h = render_html(r.model_copy(update={"research_citations": [first] + r.research_citations[1:]}))
    assert "T &lt;x&gt;" in h and "href='javascript" not in h
