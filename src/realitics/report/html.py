"""Plain, dependency-free HTML view of a ForensicReport (test page; the real UI will read report.json).
Every dynamic value is escaped."""
from __future__ import annotations

import html
import json

from .types import ForensicReport

E = html.escape
CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#1b1b1b;background:#fff}
@media(prefers-color-scheme:dark){body{color:#e6e6e6;background:#151515}th{background:#262626}}
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:1.6rem;border-bottom:1px solid #8884}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #8886;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#eee}.label{font-size:1.6rem;font-weight:700;padding:.2rem .8rem;border-radius:6px;display:inline-block}
.LIKELY_FAKE{background:#fde0e0;color:#8a1111}.LIKELY_REAL{background:#dcf5e1;color:#14611f}.UNCERTAIN{background:#fff0c9;color:#6b4b00}
.muted{opacity:.75}.err{color:#b00020}"""


def _t(s: float) -> str:
    return f"{int(s // 60):02d}:{s % 60:06.3f}"


def render_html(r: ForensicReport) -> str:
    p = [f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
         f"<title>Realitics report</title><style>{CSS}</style><h1>Realitics forensic report</h1>"]
    if r.media_info:
        m = r.media_info
        p.append(f"<h2>Video</h2><p>{E(m.path.replace(chr(92), '/').split('/')[-1])} &middot; {m.duration_s:.1f} s &middot; "
                 f"{m.width}x{m.height} &middot; {m.fps and round(m.fps, 2)} fps &middot; audio: {'yes' if m.has_audio else 'no'} "
                 f"&middot; sha256 {E(m.sha256[:12])}</p>")
    for w in r.warnings:
        p.append(f"<p class=muted>&#9888; {E(w)}</p>")
    if r.status == "error":
        p.append(f"<h2>Could not analyze</h2><p class=err>{E(r.error_code or '')}: {E(r.error_message or '')}</p>"
                 "<p class=muted>This is a failure to analyze, not a verdict about the video.</p>")
        return "".join(p)
    d = r.decision
    p.append(f"<h2>Overall assessment</h2><p><span class='label {E(d.label.value)}'>{E(d.label.value)}</span></p>")
    if d.uncertainty_reasons:
        p.append("<p>Why uncertain:</p><ul>" + "".join(f"<li>{E(x)}</li>" for x in d.uncertainty_reasons) + "</ul>")
    p.append(f"<p class=muted>{E(d.confidence_note)}</p>")
    p.append("<h2>Modality results</h2><table><tr><th>Modality<th>Status<th>Reliability<th>Raw score<th>Notes")
    for x in r.modality_results:
        p.append(f"<tr><td>{E(x.modality.value)}<td>{E(x.status.value)}<td>{x.reliability:.2f}"
                 f"<td>{'' if x.raw_score is None else f'{x.raw_score:.3f}'}"
                 f"<td>{E(x.status_reason or '')}<br><span class=muted>{E(x.score_semantics or '')}</span>")
    for m in r.modalities_not_run:
        p.append(f"<tr><td>{E(m.value)}<td>NOT RUN<td><td><td class=muted>not implemented or not requested")
    p.append("</table><h2>Evidence timeline</h2>")
    if r.timeline:
        p.append("<table><tr><th>Time<th>Modality<th>Finding<th>Values<th>Evidence")
        for t in r.timeline:
            p.append(f"<tr><td>{_t(t.t_start)} &ndash; {_t(t.t_end)}<td>{E(t.modality.value)}<td>{E(t.description_key)}"
                     f"<td>{t.min_value:.3f}&ndash;{t.max_value:.3f}<td>{E(', '.join(t.evidence_ids))}")
        p.append("</table>")
    else:
        p.append("<p class=muted>No evidence events were recorded.</p>")
    for c in r.co_occurrences:
        p.append(f"<p class=muted>Co-occurring: {E(' + '.join(m.value for m in c.modalities))}, {_t(c.t_start)} &ndash; {_t(c.t_end)}</p>")
    ex = r.explanation
    if ex:
        p.append("<h2>Explanation</h2>")
        for title, items in (("Findings", ex.findings), ("Background", ex.background), ("Limitations", ex.limitations)):
            if items:
                p.append(f"<h3>{title}</h3><ul>" + "".join(
                    f"<li>{E(s.text)} <span class=muted>[{E(', '.join(s.evidence_ids + s.kb_ids))}]</span>" for s in items) + "</ul>")
        if ex.verification_issues:
            p.append("<p class=muted>Generation notes: " + E("; ".join(ex.verification_issues)) + "</p>")
    p.append("<h2>Technical details</h2><details><summary>Full report.json</summary><pre>"
             + E(json.dumps(json.loads(r.model_dump_json()), indent=2)) + "</pre></details>"
             f"<p class=muted>pipeline {E(r.pipeline_version)} &middot; config {E(r.config_hash)}</p>")
    return "".join(p)
