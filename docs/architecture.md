# Realitics Architecture

This document describes the **intended** architecture. Nothing here is implemented yet. Items that depend on unrecorded facts are marked **TBD** and tracked in `guardrail.md`.

## 1. Design goals

- Modular: each modality is independently replaceable and testable.
- Evidence-first: each module emits structured, traceable `Evidence` records, not just a score.
- Honest uncertainty: failure and low reliability are first-class states.
- CPU-friendly inference, with GPU used only for training on Kaggle or Colab.
- Reproducible: pinned configs, fixed preprocessing and fixed dataset splits.

## 2. End-to-end pipeline flow

```
INPUT VIDEO (upload via test page / API / CLI)
   |
   v
[1] INGESTION & VALIDATION
    - file type/size check, ffprobe: duration, fps, resolution, codecs, has_audio
    - reject corrupt/unsupported -> error report (not a verdict)
   |
   v
[2] PREPROCESSING
    - video decode -> frame sampling policy (timestamps retained for every frame)
    - audio extract -> mono resample -> segmentation (timestamps retained)
   |
   +---------------------------+---------------------------+
   v                                                       v
[3V] VISUAL BRANCH                                    [3A] AUDIO BRANCH
 face detect -> track -> align/crop                    voice-activity detection
 (per-frame face quality flags)                        feature extraction (TBD per model)
   |                                                       |
   +--> [4a] VISUAL ARTIFACT ANALYZER                      +--> [4c] AUDIO AUTHENTICITY ANALYZER
   |        (pretrained detector, per-frame)                       (audio CNN, per-segment)
   |
   +--> [4b] TEMPORAL CONSISTENCY ANALYZER
   |        (BiLSTM over frame sequences, plus landmark/identity stability)
   |
   +--> mouth ROI + audio window --> [4d] LIP-SYNC ANALYZER
                                          (SyncNet, offset + confidence)
   |
   v
[5] CROSS-MODAL CONSISTENCY ANALYZER
    - compares modality findings (agree / conflict / one-sided)
    - checks speech activity vs mouth activity
   |
   v
[6] EVIDENCE AGGREGATION
    - collect Evidence records, merge adjacent in time, persistence scoring
   |
   v
[7] FUSION
    - calibrated per-modality scores + reliability weights + missing-modality handling
   |
   v
[8] DECISION ENGINE
    - LIKELY_FAKE / LIKELY_REAL / UNCERTAIN with explicit reasons
   |
   v
[9] EXPLANATION ENGINE
    - templated, evidence-bound text; timeline; limitations
   |
   v
[10] FORENSIC REPORT
    - report.json (canonical) -> HTML test page / later UI
```

## 3. Core data contracts

All modules communicate through these typed structures (to be defined in code with pydantic).

### 3.1 `MediaInfo`
`path, sha256, duration_s, fps, width, height, video_codec, audio_codec, has_audio, n_frames`

### 3.2 `ModalityResult` (one per modality)
| Field | Meaning |
|---|---|
| `modality` | `visual / temporal / audio / lipsync / crossmodal` |
| `status` | `OK / DEGRADED / UNAVAILABLE` |
| `status_reason` | e.g. "no face detected", "no audio track", "clip < min length" |
| `raw_score` | Model output as emitted (documented semantics) |
| `calibrated_score` | Output after calibration (null until a calibrator is fitted) |
| `reliability` | 0–1 estimate of how trustworthy this result is for this input (quality-driven) |
| `evidence` | list of `Evidence` |
| `model_id` | model name, version, checkpoint hash |

### 3.3 `Evidence`
`id, modality, type, t_start, t_end, frame_start, frame_end, measured_value, threshold, confidence, source_model, description_key, raw_refs`

Every explanation sentence is generated from one or more `Evidence` records via `description_key` templates. If a record doesn't exist, the sentence cannot exist.

### 3.4 `Decision`
`label (LIKELY_FAKE|LIKELY_REAL|UNCERTAIN), fused_score, confidence_note, contributing_evidence_ids, uncertainty_reasons, modalities_used, modalities_missing`

### 3.5 `ForensicReport` (`report/types.py`)
`schema_version, pipeline_version, status (complete|error), error_code/message, media_info, warnings, modality_results, modalities_not_run, decision (null for errors), timeline, persistence, co_occurrences, explanation, config_hash, timings_s`. `report.json` is canonical; the HTML view renders from it alone. A failure to analyze is an `error` report with no decision, never a verdict.

## 4. Module specifications

### 4.1 Ingestion & validation
- Validates container and streams, decides what is analyzable (e.g. `has_audio=false` -> audio, lip-sync and cross-modal marked `UNAVAILABLE`).
- Output: `MediaInfo` or a structured failure.

**Implemented (stage 1).** `ingest/probe.py` runs `ffprobe` (list-form command, `-protocol_whitelist file`, so local files only; extension is not trusted, content decides). `ingest/validate.py` applies the policy in `configs/ingest.yaml` and always returns an `IngestResult`: either a validated `MediaInfo` plus warnings (short clip, low resolution, unknown fps) and the modalities that are `unavailable` with a reason, or a structured error code (`input_not_found`, `unsupported_format`, `file_too_large`, `corrupt_media`, `clip_too_short`, `tool_missing`). It never produces a verdict.

### 4.2 Preprocessing
- **Video:** frame sampling policy is configurable. Timestamps are stored with every sampled frame. Exact policy **TBD**, since it depends on what the BiLSTM and SyncNet expect.
- **Audio:** extracted with ffmpeg, mono, resampled to the rate the audio model expects (**TBD from notebooks**). Segment length and hop **TBD**.

**Implemented (stage 2).** `preprocess/prepare.py` takes a validated `IngestResult` and returns a `PreparedMedia` manifest (or a structured error):
- **Frames:** `sample_frames` is a pure function (modes `all`, `every_nth`, `target_fps`, `uniform_count`, plus a `max_frames` cap). Every sampled frame keeps its timestamp `t = index / fps`. Frames are not stored: `OpenCVFrameSource` reads them lazily as BGR (matching the SyncNet notebook). Lip-sync and temporal analyzers read consecutive native-fps frames from the same source, not the sampled subset.
- **Audio:** ffmpeg decodes to mono float32 WAV at the configured rate (16 kHz), cached per content hash. The file's real rate and duration are checked, and an audio/video duration mismatch becomes a warning.
- **Segments:** `segment_audio` produces timestamped fixed windows; a short remainder is dropped, or kept and flagged `partial` (analyzers must pad).
- **Failures:** unknown frame rate, ffmpeg errors or a wrong sample rate give a structured error, never a guess.

### 4.3 Face detection, tracking and cropping
- Detect, track and select a primary face. Multiple faces: analyze each track, report per-track results, and flag the ambiguity. The decision engine must not silently pick one.
- Per-frame quality flags: size, blur, pose, occlusion. These feed `reliability`.
- Detector library: **TBD** (choice made in Phase 2, CPU-speed constraint).

**Implemented (stage 3).** `faces/pipeline.py::analyze_faces` streams the sampled frames, runs a pluggable detector (`faces/detectors.py`: `haar` baseline, `yunet` with landmarks; add more with `@register_detector`), assesses quality per detection (`faces/quality.py`), links detections into tracks (`faces/tracker.py`, greedy IoU, bridges gaps up to `max_gap_s`) and selects tracks:
- Tracks seen in too few frames are detector noise and are dropped. No consistent face gives a structured `no_face` error, which makes the face-dependent analyzers `UNAVAILABLE` while audio can still run.
- Every valid track is kept. The primary track is the one with the best coverage x size. If a second track is also prominent, `ambiguous = true` and the report must say results describe the primary face only.
- Quality flags (small, blurry, dark, tilted, turned away, cut by the frame edge) lower reliability. They are never evidence of manipulation.
- Boxes are optional-smoothed (off by default, because smoothing can hide real instability). `FaceTrack.box_at(frame)` interpolates boxes so analyzers needing native-fps frames can crop them via `iter_track_crops(source, track, frames, profile)`.
- Crop recipes live in `configs/faces.yaml` as named profiles (`visual`, `sync`). The `sync` profile must be calibrated so uploaded videos match the framing of the FakeAVCeleb 224x224 clips that SyncNet was trained on (open question Q13).

### 4.4 Visual artifact analyzer
- Pretrained published detector, adopted then evaluated and calibrated on project data (**model chosen in Phase 2**).
- Emits per-frame scores, then aggregates to segments. An isolated bad frame is not conclusive; persistence across frames is required before it becomes evidence.
- Compression, blur and low-light are handled via quality flags and a robustness evaluation, not treated as fake evidence.

### 4.5 Temporal consistency analyzer
- Uses the existing BiLSTM checkpoint `models/best_bilstm.pt.zip`. Role, input features, sequence length and output semantics are **TBD from notebooks**.
- May add model-free measurements (landmark jitter, identity-embedding drift) as additional, separately labelled evidence. These are added only if they are validated.

### 4.6 Audio authenticity analyzer
- Uses the existing audio CNN `models/realitics_audio_cnn_v1.pth.zip`. Features (e.g. spectrogram type), segment length and label convention are **TBD from notebooks**.
- Output is synthetic-speech evidence only. It makes **no** speaker-identity claims.
- Training provenance matters here (see Risks, section 8).

### 4.7 Lip-sync analyzer
- Uses the existing SyncNet fine-tune `models/syncnet_finetuned_best.zip`. Input crop format, window size and output (offset/confidence) are **TBD from notebooks**.
- Skips windows with no speech or no visible mouth. Silence, occlusion and dubbing are legitimate causes of mismatch and must lower `reliability` or be reported as caveats, not as automatic fake evidence.

**Implemented (lip-sync analyzer).** `analyzers/lipsync/`:
- Uses `AnalysisContext` (prepared media, frame source, face analysis) so every analyzer gets the same inputs.
- Replicates the notebook: sync-profile face crop -> central 65% -> 96x96 -> lower half (BGR) -> 5 frames stacked to (15,48,96); Wav2Lip mel (80 x 16 float16 round-trip); the 31-offset scan (-15..+15 frames) scored by cosine similarity, averaged over 2 s segments. Segment confidence = score(0) - median(scores); best offset = argmax.
- Silent windows, untracked faces and poor-quality faces are skipped and counted (silence is not a mismatch). Only the primary face is analyzed; multiple faces halve reliability and are flagged.
- `raw_score` is a sync measure (higher = more in sync), not a manipulation probability; `score_semantics` says so. Mismatch evidence is emitted only when `mismatch_confidence_threshold` is set. Status is `DEGRADED` until that threshold is set and marked calibrated, so the result cannot drive a verdict before it is validated.
- The model is behind the `SyncScorer` protocol (`SyncNetScorer` = real Wav2Lip SyncNet_color). Unavailable inputs (no audio, no face, no speech, too short) return `UNAVAILABLE` with a reason.

### 4.8 Cross-modal consistency analyzer
- Inputs are modality results (not raw media), plus speech-activity and mouth-activity timelines.
- Emits patterns such as: visual-clean/audio-suspicious, multiple-modalities-agree, sync-anomaly-only, speech-without-mouth-motion.
- Output feeds fusion as its own modality and also exposes the *conflict structure* to the decision engine.

### 4.9 Evidence aggregation
**Implemented (stage 6)** in `fusion/aggregate.py`: evidence records stay intact (explanations cite them); this adds a merged timeline (same modality and finding kind within `merge_gap_s`), per-modality persistence (union of affected time, fraction of the video, longest event) and cross-modal co-occurrence (overlapping events from different modalities). Settings: `configs/fusion.yaml`.
- Merges overlapping or adjacent evidence into events; computes persistence (fraction of analyzed duration affected, longest run).
- Produces the timeline.

### 4.10 Fusion
- Inputs: calibrated scores, reliabilities, status flags.
- Candidate methods compared in evaluation (not pre-decided): reliability-weighted logit pooling, a small learned fusion (e.g. logistic regression on calibrated scores), and a rule-based voting baseline.
- Calibration (e.g. Platt or isotonic) is fitted on a held-out calibration split only.
- Missing modalities: fused only from available ones. Lost coverage is reflected in the decision's confidence, not silently ignored.

### 4.11 Decision engine
**Implemented (stage 8, rules only; stage 7 fusion/calibration is not built)** in `fusion/decide.py`. Only modalities that are `OK`, have a **calibrated** score and meet `min_reliability` may vote; `DEGRADED`, `UNAVAILABLE`, uncalibrated or unreliable modalities are listed in `uncertainty_reasons` but cannot vote. Rules: `UNCERTAIN` unless thresholds are validated and frozen (`thresholds_frozen`), enough modalities are usable, and they do not contradict each other; `LIKELY_FAKE` needs `min_agreeing_for_fake` fake votes and no real vote; `LIKELY_REAL` needs every usable modality voting real (multiple faces block it, since only the primary face is analyzed). `fused_score` is a descriptive reliability-weighted mean. With the shipped config (`thresholds_frozen: false`, no calibrated scores) the engine can only answer `UNCERTAIN`, and says why.
- Maps fusion output to three labels with explicit thresholds learned or chosen on the validation split and reported in the report.
- `UNCERTAIN` is returned when any of the following holds: too few usable modalities, low reliability, contradictory modalities beyond a set margin, fused score in the abstention band, or poor input quality. Reasons are listed in `uncertainty_reasons`.

### 4.12 Explanation engine
- Template-based and deterministic. LLM-generated free text is **not** used for evidence claims.
- Each sentence cites evidence IDs. It states where (timestamps), which modality, how persistent, and confidence, and avoids overstating (e.g. "consistent with synthetic speech", not "is fake").
- Always appends a limitations section.

**Implemented design (knowledge-base RAG).** `explain/` is split into replaceable parts selected by name in `configs/explain.yaml`:
- `kb.py`: loads markdown notes (`knowledge_base/*.md`, YAML front matter: `id`, `applies_to` = evidence `description_key`s or `*`, `summary`). Only the one-sentence `summary` is ever shown.
- `retriever.py`: `Retriever` protocol; `keyword` implementation (key match first, word overlap second, deterministic). Add embeddings later via `register_retriever`.
- `generator.py`: `Generator` protocol; `template` implementation (`configs/explain_templates.yaml`). An LLM generator can be added via `register_generator`.
- `verifier.py`: a statement is kept only if it cites existing evidence/KB ids, every number matches the cited evidence, background text equals the cited note, and no banned phrase appears.
- `engine.py`: retrieve, generate, verify; on failure fall back to the template generator; unverified text is dropped, not shipped.
Output separates **findings** (evidence-bound), **background** (cited notes, context only) and **limitations**. The decision label and uncertainty reasons are copied from the Decision, never generated.

**Optional LLM writer.** `llm_generator.py` registers `llm`: any OpenAI-compatible chat endpoint (provider, model and URL set in config; no provider is assumed; free open-model APIs only, nothing hosted or paid). The LLM only rewords findings from pre-formatted facts; background and limitations stay verbatim from the knowledge base. The API key comes from an environment variable and is never stored. Only text measurements are sent, never video, audio or paths. Any API error, missing key, hallucinated number or overclaim triggers the template fallback. Example config: `configs/explain_llm.example.yaml`.

**Faithfulness evaluation.** `evaluation/faithfulness.py` reports primary-generator failure rate (by category), fallback rate, finding coverage and shipped-unverified count (must be 0). It measures traceability and numeric consistency with the evidence, not detector correctness or readability.

### 4.13 Report and delivery
**Implemented (stage 10)**: `report/builder.py` assembles the report and a config hash (`hash_configs`), `report/html.py` renders a dependency-free, fully escaped HTML page (overview, assessment, modality table, timeline, explanation, raw JSON), `write_report` writes `report.json` + `report.html`. `pipeline.py::Pipeline` runs stages 1-10 with injected components (a crashing analyzer becomes `UNAVAILABLE`; ingest/preprocess failures become error reports); `python -m realitics <video> <out_dir> [--lipsync]` runs it. The FastAPI endpoints are not built yet.
- `report.json` is canonical. HTML views render from it.
- Delivery: FastAPI.
  - `POST /analyze` (upload, returns job id)
  - `GET /jobs/{id}` (status/progress)
  - `GET /reports/{id}` (JSON)
  - a plain HTML test page served statically.
- The real UI is later work, and it should consume the same JSON.

## 5. Proposed repository layout (not yet created)

```
major/
  docs/                    README.md architecture.md plan.md guardrail.md
  models/                  checkpoints (large; track via hash, not git)
  notebooks/               author's original notebooks (reference)
  src/realitics/
    schemas.py             pydantic contracts
    ingest/  preprocess/   media probing, frame/audio extraction
    faces/                 detection, tracking, cropping
    analyzers/             visual.py temporal.py audio.py lipsync.py crossmodal.py
    fusion/                aggregate.py calibrate.py fuse.py decide.py
    explain/               templates.py engine.py
    report/                builder.py
    api/                   FastAPI app + static test page
    cli.py
  configs/                 versioned YAML (sampling, thresholds, model paths)
  eval/                    splits, experiment runners, metrics, plots
  tests/
```

## 6. Training vs inference separation

| Concern | Where |
|---|---|
| Inference (analysis of a user video) | Local CPU; must be tolerable on CPU, so a latency budget is set in Phase 0 |
| Dataset feature extraction, training, fine-tuning | Kaggle/Colab GPU |
| Calibration and fusion fitting | CPU-feasible, on cached per-video modality scores |
| Evaluation | CPU, on cached scores wherever possible |

## 7. Evaluation architecture

- **Splits:** identity- and source-disjoint train/val/test (FaceForensics++ splits by source video; FakeAVCeleb by subject). The calibration split is held out separately.
- **Cached scores:** each analyzer's per-video outputs are written to disk so experiments can be re-run without re-inference.
- **Experiments (E1–E5):** visual-only, visual+temporal, visual+audio, visual+audio+lip-sync, full fusion.
- **Metrics:** accuracy, precision, recall, F1, ROC-AUC, FPR, FNR, confusion matrix, calibration (ECE, reliability diagrams), plus abstention rate and accuracy-on-answered for the `UNCERTAIN` label.
- **Robustness:** compression levels, missing modality, unseen manipulation methods (leave-one-method-out on FF++), cross-dataset (train on one, test on the other).
- FF++ has no audio and FakeAVCeleb has limited method diversity. So which modalities can be evaluated on which dataset is mapped explicitly in the plan (Phase 5).

## 8. Known risks and constraints

| Risk | Mitigation |
|---|---|
| Unknown provenance of the 3 checkpoints (data, preprocessing, metrics) | Phase 1 documents them from notebooks before any integration |
| Possible train/test leakage in the existing checkpoints' data | Audit splits in Phase 1; re-evaluate on held-out data in Phase 5 |
| FF++ has no audio track. FakeAVCeleb's per-method labelling is coarse | Evaluation matrix per dataset and per modality; do not claim multimodal results where a modality is absent |
| CPU-only inference may be slow | Latency budget, frame-sampling policy, optional model quantization (only if accuracy is verified) |
| Pretrained visual detector may not generalize | Evaluate and calibrate on project data; report cross-dataset drop honestly |
| Dataset licensing/access | Verify terms and request access before download (user action) |
| Fusion overfitting on small data | Small fusion models, cross-validation, compare against a rule-based baseline |
| `torch.load` of untrusted pickles can execute code | Only load the project's own checkpoints. Prefer `weights_only=True` where the checkpoint allows |

## 9. Open items (see `guardrail.md` for the live list)

BiLSTM, audio CNN and SyncNet details; the pretrained visual detector choice; face-detector choice; frame sampling and audio window parameters; fusion method; thresholds.
