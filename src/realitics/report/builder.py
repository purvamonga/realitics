"""Stage 10: assemble the forensic report and write report.json / report.html."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Optional

from .. import __version__
from ..explain.types import Explanation
from ..fusion.types import Aggregation
from ..schemas import Decision, MediaInfo, Modality, ModalityResult
from .types import ForensicReport


def hash_configs(paths: Iterable[str | Path]) -> str:
    """Stable hash of the exact configuration used (reports must be reproducible)."""
    h = hashlib.sha256()
    for p in sorted(str(x) for x in paths):
        h.update(p.encode()); h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


def build_report(media: MediaInfo, warnings: list[str], results: list[ModalityResult], agg: Aggregation,
                 decision: Decision, explanation: Explanation, expected: list[Modality],
                 config_hash: str, timings: dict[str, float]) -> ForensicReport:
    present = {r.modality for r in results}
    return ForensicReport(
        pipeline_version=__version__, status="complete", media_info=media, warnings=warnings,
        modality_results=results, modalities_not_run=[m for m in expected if m not in present],
        decision=decision, timeline=agg.timeline, persistence=agg.persistence, co_occurrences=agg.co_occurrences,
        explanation=explanation, config_hash=config_hash, timings_s=timings)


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
