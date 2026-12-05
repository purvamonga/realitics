"use strict";
// Renders report.json only. All text goes through textContent; nothing from a report is parsed as HTML.
const $ = (id) => document.getElementById(id);
const NAMES = { visual: "Face (frames)", visual_temporal: "Face over time", temporal: "Temporal", audio: "Voice",
  lipsync: "Lip-sync", crossmodal: "Face vs voice" };
const VERDICTS = { LIKELY_FAKE: "Likely fake", LIKELY_REAL: "Likely real", UNCERTAIN: "Uncertain" };
const name = (m) => NAMES[m] || m;
const num = (v, d = 2) => (v === null || v === undefined ? "n/a" : Number(v).toFixed(d));

function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids.filter((k) => k !== null && k !== undefined));
  return e;
}
const fill = (id, nodes) => $(id).replaceChildren(...nodes);
const facts = (id, pairs) => fill(id, pairs.map(([k, v]) => el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: v }))));

let system = null;
fetch("/api/system").then((r) => r.json()).then((s) => {
  system = s;
  const missing = s.expected.filter((m) => !s.analyzers.includes(m) && m !== "temporal");
  const notes = [];
  if (missing.length) notes.push(`Not installed: ${missing.map(name).join(", ")}.`);
  if (!s.calibration) notes.push("No validation calibration is installed, so every assessment will be Uncertain.");
  $("system-note").textContent = notes.join(" ");
}).catch(() => { $("system-note").textContent = "The analysis server is not responding."; });

function show(view) {
  $("intake").hidden = view !== "intake";
  $("progress").hidden = view !== "progress";
  $("report").hidden = view !== "report";
  $("again").hidden = view === "intake";
}
function fail(message) {
  $("error").textContent = message;
  $("error").hidden = false;
  show("intake");
}
function step(current, text) {
  document.querySelectorAll(".steps li").forEach((li) => {
    if (li.dataset.step === current) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
  });
  if ($("progress-text").textContent !== text) $("progress-text").textContent = text;
}

let run = 0;
async function analyze(file) {
  if (!file) return;
  const mine = ++run;
  $("error").hidden = true;
  show("progress");
  step("upload", `Uploading ${file.name}`);
  try {
    const body = new FormData();
    body.append("video", file);
    const res = await fetch("/api/analyze", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "upload failed");
    for (;;) {
      const job = await (await fetch(`/api/jobs/${data.job_id}`)).json();
      if (mine !== run) return;                      // the user started over
      if (job.status === "done") return render(data.job_id, job);
      if (job.status === "failed") throw new Error(job.error);
      step(job.status, job.status === "queued" ? "Waiting for the previous analysis" : `Analyzing (${Math.round(job.elapsed_s)} s)`);
      await new Promise((r) => setTimeout(r, 1000));
    }
  } catch (e) {
    if (mine === run) fail(`Analysis did not complete: ${e.message}`);
  }
}

function seek(t) {
  const v = $("player");
  v.currentTime = t;
  v.scrollIntoView({ block: "nearest" });
}

function cardFor(r, report) {
  const cal = r.details && r.details.calibration;
  let state = ["novote", "Cannot vote"];
  if (r.status === "UNAVAILABLE") state = ["novote", "Not analyzed"];
  else if (r.modality === "crossmodal") state = r.details.agree ? ["inconclusive", "Face and voice agree"] : ["inconclusive", "Face and voice differ"];
  else if (!cal) state = ["novote", "Not calibrated"];
  else if (!cal.gate) state = ["novote", "Shown only: too weak on validation"];
  else if (r.status === "DEGRADED") state = ["novote", "Shown only: cannot vote"];
  else if (r.reliability < 0.3) state = ["novote", "Shown only: input quality too low"];
  else if (cal.calibrated_score >= cal.fake_threshold) state = ["suspicious", "Suspicious"];
  else if (cal.calibrated_score <= cal.real_threshold) state = ["unremarkable", "Nothing notable"];
  else state = ["inconclusive", "Inconclusive"];

  const card = el("article", { className: "card" }, el("h3", { textContent: name(r.modality) }),
    el("p", { className: `state ${state[0]}`, textContent: state[1] }));
  if (r.status === "UNAVAILABLE" || r.status === "DEGRADED") card.append(el("p", { className: "muted", textContent: r.status_reason || "" }));
  if (cal) {
    const meter = el("div", { className: "meter" });
    meter.setAttribute("role", "img");
    meter.setAttribute("aria-label", `Calibrated score ${num(cal.calibrated_score)}; flags at ${num(cal.fake_threshold)}`);
    const bar = el("i"), mark = el("b", { title: "flag threshold" });
    bar.style.width = `${cal.calibrated_score * 100}%`;
    mark.style.left = `${cal.fake_threshold * 100}%`;
    meter.append(bar, mark);
    card.append(meter);
  }
  if (r.raw_score !== null) {
    const rows = [["Raw model score", num(r.raw_score, 3)], ["Input reliability", num(r.reliability)]];
    if (cal) rows.push(["Calibrated", num(cal.calibrated_score, 3)], ["Validation AUC", num(cal.val_auc, 3)]);
    const dl = el("dl");
    dl.append(...rows.map(([k, v]) => el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: v }))));
    card.append(dl);
  }
  return card;
}

function timeline(report) {
  const dur = report.media_info.duration_s || 1;
  const lanes = [];
  for (const r of report.modality_results) {
    const marks = [];
    const series = (r.details && (r.details.series?.length ? r.details.series : r.details.segments)) || [];
    for (const s of series) {
      // lip-sync: a LOWER confidence is the notable direction, so no height encoding there
      // a zero-padded tail chunk is not part of the clip score, so it gets no height
      marks.push({ a: s.t_start, b: s.t_end, h: s.padded ? 0 : s.score ?? 0.4, flag: false,
        text: s.score === undefined ? `sync confidence ${num(s.confidence, 3)}`
          : `score ${num(s.score, 3)}${s.padded ? ", short final chunk, not counted" : ""}` });
    }
    for (const e of r.evidence) {
      const flag = e.type.startsWith("high_") || e.type === "sync_confidence_low" || e.type === "face_voice_disagreement";
      if (flag) marks.push({ a: e.t_start, b: e.t_end, h: 1, flag: true, text: `flagged, measured ${num(e.measured_value, 3)}` });
      else if (!series.length) marks.push({ a: e.t_start, b: e.t_end, h: 0, flag: false, summary: true, text: `one value for the whole span: ${num(e.measured_value, 3)}` });
    }
    if (!marks.length) continue;
    const track = el("div", { className: "track" });
    for (const m of marks) {
      const label = `${name(r.modality)}, ${num(m.a)} to ${num(m.b)} s, ${m.text}`;
      const b = el("button", { type: "button", className: `mark${m.flag ? " flag" : ""}${m.summary ? " summary" : ""}`, title: label });
      b.setAttribute("aria-label", label);
      b.style.left = `${Math.min(99, (m.a / dur) * 100)}%`;
      b.style.width = `${Math.max(0.6, ((m.b - m.a) / dur) * 100 - 0.3)}%`;
      b.style.height = `${Math.max(8, Math.min(1, m.h) * 100)}%`;
      b.onclick = () => { seek(m.a); $("mark-detail").textContent = label; };
      track.append(b);
    }
    lanes.push(el("div", { className: "lane" }, el("span", { textContent: name(r.modality) }), track));
  }
  lanes.push(el("div", { className: "axis" }, el("span", { textContent: "0 s" }), el("span", { textContent: `${num(dur)} s` })));
  fill("timeline", lanes);
  $("mark-detail").textContent = "";
}

function statements(id, list, evidence, empty) {
  if (!list.length) return fill(id, [el("li", { className: "muted", textContent: empty })]);
  fill(id, list.map((s) => {
    const li = el("li", {}, s.text);
    const first = evidence.get(s.evidence_ids[0]);
    if (first && s.kind === "finding") {
      li.append(" ", el("button", { type: "button", className: "link", textContent: `at ${num(first.t_start)} s`, onclick: () => seek(first.t_start) }));
    }
    return li;
  }));
}

function table(head, rows) {
  const t = el("table"), tr = (cells, tag) => el("tr", {}, ...cells.map((c) => el(tag, { textContent: c })));
  t.append(el("thead", {}, tr(head, "th")), el("tbody", {}, ...rows.map((r) => tr(r, "td"))));
  return t;
}

function render(jobId, job) {
  const r = job.report;
  show("report");
  $("player").src = `/api/jobs/${jobId}/video`;
  $("dl-json").href = `/api/jobs/${jobId}/report.json`;
  $("dl-html").href = `/api/jobs/${jobId}/report.html`;
  const verdict = $("verdict");
  if (r.status === "error") {
    verdict.className = "badge ERROR";
    verdict.textContent = "Could not analyze";
    $("verdict-note").textContent = `${r.error_code}: ${r.error_message}`;
    fill("verdict-reasons", []);
  } else {
    verdict.className = `badge ${r.decision.label}`;
    verdict.textContent = VERDICTS[r.decision.label];
    $("verdict-note").textContent = r.decision.confidence_note;
    fill("verdict-reasons", r.decision.uncertainty_reasons.map((t) => el("li", { textContent: t })));
  }
  const m = r.media_info;
  const face = r.modality_results.find((x) => x.modality === "visual");
  facts("facts", m ? [["File", job.name], ["Duration", `${num(m.duration_s)} s`], ["Resolution", `${m.width} x ${m.height}`],
    ["Frame rate", `${num(m.fps)} fps`], ["Audio", m.has_audio ? m.audio_codec || "present" : "none"],
    ["Face crops", face && face.details.faces_detected !== undefined ? `${face.details.faces_detected} of ${face.details.frames_sampled} sampled` : "n/a"],
    ["Processing", `finished in ${num(job.elapsed_s, 1)} s`]] : [["File", job.name]]);
  fill("warnings", r.warnings.map((t) => el("li", { textContent: t })));
  if (r.status === "error") { ["cards", "timeline", "findings", "background", "limitations", "research", "citations", "calibration", "series"].forEach((id) => fill(id, [])); facts("run", []); return; }

  const cards = r.modality_results.map((x) => cardFor(x, r));
  for (const missing of r.modalities_not_run.filter((x) => x !== "temporal")) {
    cards.push(el("article", { className: "card" }, el("h3", { textContent: name(missing) }), el("p", { className: "state novote", textContent: "Not installed" })));
  }
  fill("cards", cards);
  timeline(r);

  const evidence = new Map(r.modality_results.flatMap((x) => x.evidence).map((e) => [e.id, e]));
  const ex = r.explanation;
  statements("findings", ex.findings, evidence, "No measurements were produced.");
  statements("background", ex.background, evidence, "None.");
  statements("limitations", ex.limitations, evidence, "None.");
  statements("research", [...ex.research_support, ...ex.research_limitations], evidence, "No related research for this evidence.");
  fill("citations", r.research_citations.map((c) => el("li", {}, c.url && c.url.startsWith("https://")
    ? el("a", { href: c.url, target: "_blank", rel: "noopener noreferrer", textContent: c.citation }) : c.citation)));

  const cal = system && system.calibration;
  fill("calibration", cal ? [el("p", { className: "muted", textContent: cal.source }),
    table(["Modality", "May vote", "Flag at", "Clear at", "Validation AUC", "Validation clips"],
      Object.entries(cal.modalities).map(([k, c]) => [name(k), c.gate ? "yes" : "no", num(c.fake_threshold, 3), num(c.real_threshold, 3), num(c.val_auc, 3), String(c.n_val)]))]
    : [el("p", { className: "muted", textContent: "No calibration is installed." })]);
  const rows = r.modality_results.flatMap((x) => ((x.details.series?.length ? x.details.series : x.details.segments) || [])
    .map((s) => [name(x.modality), num(s.t_start), num(s.t_end), num(s.score ?? s.confidence, 4)]));
  fill("series", [rows.length ? table(["Modality", "From (s)", "To (s)", "Score"], rows) : el("p", { className: "muted", textContent: "None." })]);
  facts("run", [["Pipeline version", r.pipeline_version], ["Configuration hash", r.config_hash],
    ...Object.entries(r.timings_s).map(([k, v]) => [`Time: ${k}`, `${v} s`]),
    ...r.modality_results.map((x) => [`Model: ${name(x.modality)}`, x.model_id || "n/a"])]);
  verdict.focus();
}

$("file").addEventListener("change", (e) => { analyze(e.target.files[0]); e.target.value = ""; });
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => analyze(e.dataTransfer.files[0]));
$("again").addEventListener("click", () => { run++; $("player").removeAttribute("src"); $("player").load(); $("error").hidden = true; show("intake"); $("file").focus(); });
