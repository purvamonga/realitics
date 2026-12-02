# Realitics Execution Plan

Status of each task is tracked in [`guardrail.md`](guardrail.md), which is updated as work proceeds. Each phase has an exit criterion, and the next phase does not start until it is met (or the deviation is logged in `guardrail.md`).

Legend: **[U]** = needs the user's action or decision. **[GPU]** = runs on Kaggle/Colab.

---

## Phase 0 — Project foundation
**Goal:** a working skeleton with contracts, no models yet.

| # | Task | Deliverable |
|---|---|---|
| 0.1 | Create repo layout (see `architecture.md` §5), Python env, dependency pinning, `git init` **[U to confirm git]** | `pyproject.toml`, lockfile |
| 0.2 | Confirm Python version compatibility with torch/OpenCV/audio libs (machine has Python 3.14.7, which may lack wheels; may need 3.10–3.12) | Decision logged |
| 0.3 | Install ffmpeg/ffprobe, verify on PATH | `ffprobe` works |
| 0.4 | Define pydantic schemas: `MediaInfo`, `ModalityResult`, `Evidence`, `Decision`, `Report` | `schemas.py` + unit tests |
| 0.5 | Config system (YAML, hashed into every report) | `configs/default.yaml` |
| 0.6 | Logging, error taxonomy (corrupt, no audio, no face, too short, …) | `errors.py` |
| 0.7 | Set CPU latency budget **[U to approve]** | Number in `guardrail.md` |

**Exit:** schemas import and validate, tests pass, ffprobe returns `MediaInfo` for a sample clip.

---

## Phase 1 — Existing model recovery and documentation
**Goal:** know exactly what the three checkpoints are before touching them.

| # | Task | Deliverable |
|---|---|---|
| 1.1 | **[U]** Copy the notebooks (or paste code) into `notebooks/` | Files present |
| 1.2 | For each of BiLSTM, audio CNN, SyncNet, document: role, architecture class, input shape, preprocessing (sample rate, mel params, crop size, fps, sequence length), label convention (which class is fake), training data, split method, reported metrics | `docs/models/<name>.md` ×3 |
| 1.3 | Audit for data leakage (split by subject/source?) and for dataset licensing | Findings in `guardrail.md` |
| 1.4 | Extract the checkpoints (zips), inspect state-dict keys/shapes, hash files | Hashes recorded |
| 1.5 | Rebuild each model class, load weights, check that the loaded model reproduces the notebooks' reported output on a few known samples | Load tests |
| 1.6 | Check weights for safe loading (`weights_only`) | Note in `guardrail.md` |

**Exit:** each model loads on CPU and reproduces notebook behaviour on reference inputs. Its model doc is complete. Anything unreproducible is logged as a blocker.

---

## Phase 2 — Preprocessing, face pipeline and visual model selection

> **Status (2.3-2.4):** pipeline stage 3 built in `src/realitics/faces/`, policy in `configs/faces.yaml`: pluggable detectors (Haar baseline, YuNet), IoU tracker with gap bridging, optional smoothing (off), quality flags, multi-face policy (all tracks kept, primary + `ambiguous` flag), named crop profiles. Detector choice (2.3) is still open for the user. Run `python -m realitics.faces <video> <work_dir>` on Kaggle to inspect crops. Tested with fakes only.

> **Status (2.2):** pipeline stage 2 built in `src/realitics/preprocess/`, policy in `configs/preprocess.yaml`: frame sampling with timestamps, lazy frame reader, audio extraction to 16 kHz mono float32 WAV, 3 s segmentation. Tested with fakes only; run `python -m realitics.preprocess <video> <work_dir>` on Kaggle. The segment hop and sampling rate are placeholders pending the notebooks.

> **Status:** 2.1 (ingestion and validation, pipeline stage 1) built ahead of schedule in `src/realitics/ingest/`, policy in `configs/ingest.yaml`. Tested with a faked ffprobe only; run the smoke test on Kaggle (`python -m realitics.ingest <video>`) before relying on it.
| # | Task | Deliverable |
|---|---|---|
| 2.1 | Ingestion and validation (probe, reject, structured failures) | `ingest/` + tests on good/corrupt/no-audio/short clips |
| 2.2 | Frame sampling and audio extraction with timestamps preserved | `preprocess/` |
| 2.3 | Face detection, tracking, alignment, cropping and quality flags; compare 2–3 CPU-viable detectors **[U to approve choice]** | `faces/` + comparison note |
| 2.4 | Multi-face policy (per-track analysis, flagged ambiguity) | Tests |
| 2.5 | Shortlist published pretrained visual deepfake detectors (check license, training data, input size, CPU speed, known limitations) **[U to pick]** | Shortlist table in `guardrail.md` |
| 2.6 | Wrap the chosen detector as the `visual` analyzer | `analyzers/visual.py` |

**Exit:** a video goes in; timestamped face crops and per-frame visual scores come out; failures are structured.

---

## Phase 3 — Modality analyzers

> **Status (3.3):** the lip-sync analyzer is built in `src/realitics/analyzers/lipsync/` (policy `configs/lipsync.yaml`). It reproduces the SyncNet notebook preprocessing and offset scan; the model sits behind a swappable `SyncScorer`. Verified with a fake scorer whose peak is placed at a known offset. NOT yet run with the real SyncNet or on a real video: run `notebooks/10_run_lipsync.py` on Kaggle. The mismatch threshold is intentionally unset until chosen on validation data.
Each analyzer is built against the shared interface (`analyze(media) -> ModalityResult`) and tested independently.

| # | Task | Deliverable |
|---|---|---|
| 3.1 | Temporal analyzer wrapping the BiLSTM (sequence building from face tracks), plus optional validated model-free measures | `analyzers/temporal.py` |
| 3.2 | Audio analyzer wrapping the audio CNN (VAD, segmentation, per-segment scores) | `analyzers/audio.py` |
| 3.3 | Lip-sync analyzer wrapping SyncNet (mouth ROI, audio windows, offset + confidence, skip silent/occluded windows) | `analyzers/lipsync.py` |
| 3.4 | Cross-modal analyzer (speech activity vs mouth activity, agreement/conflict patterns) | `analyzers/crossmodal.py` |
| 3.5 | Per-analyzer unit tests with synthetic and real clips, including missing-modality cases | tests |
| 3.6 | Latency measurement per analyzer on CPU against the Phase 0 budget | Table in `guardrail.md` |

**Exit:** every analyzer returns a valid `ModalityResult` with `Evidence` and handles `UNAVAILABLE` and `DEGRADED` states.

---

## Phase 4 — Data preparation and score caching
| # | Task | Deliverable |
|---|---|---|
| 4.1 | **[U]** Request/verify access and licensing for FaceForensics++ and FakeAVCeleb; download | Data on disk, terms noted |
| 4.2 | Build source/subject-disjoint splits: train / calibration / validation / test; check leakage programmatically | `eval/splits/*.csv` + leakage check |
| 4.3 | Dataset–modality coverage matrix (FF++ lacks audio; FakeAVCeleb has audio) | Table in `guardrail.md` |
| 4.4 | Run analyzers over datasets **[GPU]** where needed, cache per-video modality scores and evidence | `eval/cache/` |
| 4.5 | Compression variants (e.g. several quality levels) for robustness tests | Derived data |

**Exit:** cached scores exist for every evaluable (video, modality) pair, and the splits pass the leakage check.

---

## Phase 5 — Fusion, calibration and decision engine

> **Status:** 5.1 (aggregation) and a rules-only version of 5.6 (decision engine) are built in `src/realitics/fusion/`. Calibration (5.2), fusion comparison (5.3) and threshold selection (5.5) are NOT done, so the shipped decision config cannot produce a verdict. See `guardrail.md`.
| # | Task | Deliverable |
|---|---|---|
| 5.1 | Evidence aggregation (merge events, persistence metrics, timeline) | `fusion/aggregate.py` |
| 5.2 | Calibrate each modality on the calibration split (Platt/isotonic); report ECE | `fusion/calibrate.py` + plots |
| 5.3 | Implement and compare fusion candidates: rule-based baseline, reliability-weighted pooling, small learned fusion | `fusion/fuse.py` |
| 5.4 | Missing-modality handling and contradiction detection | Tests |
| 5.5 | Decision thresholds and the abstention band chosen on validation only; frozen before test | `configs/decision.yaml` |
| 5.6 | Decision engine with explicit `uncertainty_reasons` | `fusion/decide.py` + tests |

**Exit:** fusion beats or is honestly compared to baselines on validation. Thresholds are frozen. The test split is untouched so far.

---

## Phase 6 — Explanation engine and report

> **Status (6.4):** report builder, JSON schema (`ForensicReport`), HTML view and an end-to-end `Pipeline` + CLI are built in `src/realitics/report/` and `pipeline.py`. Tested with fakes.

> **Status:** 6.1–6.2 were built ahead of schedule as a model-independent layer (`src/realitics/explain/`): a knowledge base of cited notes (`knowledge_base/`), a pluggable retriever, a pluggable generator (template baseline; an LLM can be registered later), a verifier and an engine with fallback. Everything is chosen from `configs/explain.yaml`. Details: `architecture.md` §4.12.
| # | Task | Deliverable |
|---|---|---|
| 6.1 | Template library keyed to `Evidence.description_key`, with hedged wording | `explain/templates.py` |
| 6.2 | Explanation builder: every sentence cites evidence IDs; a test fails if a sentence has no backing evidence | `explain/engine.py` + traceability test |
| 6.3 | Limitations section (dubbing, compression, silence, multiple faces, uncalibrated domains) | Included in report |
| 6.4 | Report builder, `report.json` schema versioned | `report/builder.py` |

**Exit:** reports for sample clips contain only evidence-backed statements. The traceability test passes.

---

## Phase 7 — API and test page
| # | Task | Deliverable |
|---|---|---|
| 7.1 | FastAPI app: `POST /analyze`, `GET /jobs/{id}`, `GET /reports/{id}`, upload limits and validation | `api/` |
| 7.2 | Background job execution with progress stages (maps to pipeline steps 1–10) | Job runner |
| 7.3 | Plain HTML test page: upload, progress, overall label, modality results, evidence timeline, explanation, technical details | `api/static/index.html` |
| 7.4 | CLI: `realitics analyze video.mp4 -o report.json` | `cli.py` |
| 7.5 | End-to-end tests on sample clips: real, fake, no-audio, no-face, corrupt | Passing tests |

**Exit:** a user uploads a video in the browser test page and gets a full report. (The polished UI is out of scope for now.)

---

## Phase 8 — Research evaluation
Run **once**, on the frozen test split.

| # | Task |
|---|---|
| 8.1 | E1 visual-only, E2 visual+temporal, E3 visual+audio, E4 visual+audio+lip-sync, E5 full fusion (each only on data that has the needed modalities) |
| 8.2 | Metrics: accuracy, precision, recall, F1, ROC-AUC, FPR, FNR, confusion matrix, ECE; abstention rate and accuracy-on-answered |
| 8.3 | Robustness: compression levels, one modality removed, unseen manipulation methods, cross-dataset |
| 8.4 | Statistical comparison between configurations (confidence intervals / bootstrap) |
| 8.5 | Error analysis: false positives and false negatives, with explanation-quality review |
| 8.6 | Results write-up: report negative or null findings as they are |

**Exit:** `docs/results.md` with tables and figures reproducible from cached scores and frozen configs.

---

## Phase 9 — Hardening and release
- Performance and CPU-memory profiling; optional optimization only if accuracy is re-verified.
- Reproducibility: pinned environment, documented commands, config hashes in reports.
- Final limitations and ethics note (not proof, not speaker ID, error rates, known failure cases).
- Hand-off for the future UI: the JSON report schema is documented.

---

## Dependency map

```
P0 -> P1 -> P3 (temporal/audio/lipsync)
P0 -> P2 -> P3 (visual, face crops feed temporal/lipsync)
P3 + P4 -> P5 -> P6 -> P7
P5 + P6 + P4 -> P8 -> P9
```
P4 (data access) depends on a user action and can start early in parallel with P1–P3.

## Decisions already made
Datasets: FaceForensics++ and FakeAVCeleb. Visual model: adopt a pretrained one. Backend: FastAPI. Frontend: plain HTML test page now, real UI later. Compute: local CPU, Kaggle/Colab for training. Notebook details: provided later (Phase 1.1).
