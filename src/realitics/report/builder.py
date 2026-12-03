"""Stage 10: assemble the forensic report and write report.json / report.html."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Optional

from .. import __version__
from ..explain.types import Explanation, ResearchClaim
from ..fusion.types import Aggregation
from ..schemas import Decision, MediaInfo, Modality, ModalityResult
from .types import CitedClaim, ForensicReport, ReportCitation


def hash_configs(paths: Iterable[str | Path]) -> str:
    """Stable hash of the exact configuration used (reports must be reproducible)."""
    h = hashlib.sha256()
    for p in sorted(str(x) for x in paths):
        h.update(p.encode()); h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


def format_citation(c: ResearchClaim) -> str:
    """'Authors (year). Title. Venue. Section, PDF p. N.' from stored provenance only; missing parts are omitted."""
    authors = ", ".join(c.authors[:3]) + (" et al." if len(c.authors) > 3 else "")
    parts = [f"{authors} ({c.year if c.year else 'n.d.'})", c.paper_title, c.venue]
    where = ", ".join(x for x in (c.section, c.page and f"PDF p. {c.page}") if x)
    return ". ".join(p.rstrip(".") for p in parts + [where] if p) + "."


def research_citations(explanation: Optional[Explanation]) -> list[ReportCitation]:
    """Numbered references for the research claims the explanation actually cites, in reference order.
    Claims from the same paper, section and page share one reference."""
    if explanation is None:
        return []
    cited = {rid for s in explanation.research_support + explanation.research_limitations for rid in s.research_ids}
    out: dict[tuple, ReportCitation] = {}
    for c in explanation.research_references:
        if c.id not in cited:
            continue
        key = (c.paper_title, c.section, c.page)
        if key not in out:
            out[key] = ReportCitation(number=len(out) + 1, citation=format_citation(c),
                                      url=f"https://doi.org/{c.doi}" if c.doi else c.source_url,
                                      section=c.section, page=c.page, claims=[])
        out[key].claims.append(CitedClaim(claim_id=c.id, claim_type=c.claim_type.value, source_text=c.source_text))
    return list(out.values())


def build_report(media: MediaInfo, warnings: list[str], results: list[ModalityResult], agg: Aggregation,
                 decision: Decision, explanation: Explanation, expected: list[Modality],
                 config_hash: str, timings: dict[str, float]) -> ForensicReport:
    present = {r.modality for r in results}
    return ForensicReport(
        pipeline_version=__version__, status="complete", media_info=media, warnings=warnings,
        modality_results=results, modalities_not_run=[m for m in expected if m not in present],
        decision=decision, timeline=agg.timeline, persistence=agg.persistence, co_occurrences=agg.co_occurrences,
        explanation=explanation, research_citations=research_citations(explanation),
        config_hash=config_hash, timings_s=timings)


def build_error_report(code: str, message: str, warnings: Optional[list[str]] = None,
                       media: Optional[MediaInfo] = None, config_hash: str = "",
                       timings: Optional[dict[str, float]] = None) -> ForensicReport:
    """A failure to analyze is reported as an error, never as a verdict."""
    return ForensicReport(pipeline_version=__version__, status="error", error_code=code, error_message=message,
                          media_info=media, warnings=warnings or [], config_hash=config_hash, timings_s=timings or {})


def write_report(report: ForensicReport, out_dir: str | Path) -> tuple[Path, Path]:
    from .html import render_html
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    j, h = out / "report.json", out / "report.html"
    j.write_text(json.dumps(json.loads(report.model_dump_json()), indent=2), encoding="utf-8")
    h.write_text(render_html(report), encoding="utf-8")
    return j, h
