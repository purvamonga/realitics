# Realitics Guardrails & Live Tracker

**This file is updated during execution.** After each completed task, the agent updates §3 (status), §4 (log), and, where relevant, §5 (decisions) and §6 (open questions) *before* moving on. A task is not "done" until this file reflects it.

Last updated: 2026-12-04 (all analyzers, fusion, calibration, dashboard and evaluation done; see docs/results.md)

---

## 1. Guardrails (rules for all work)

### Scientific integrity
1. Never present a model output as proof. Raw confidence is not the probability of manipulation.
2. Do not conflate: anomaly detection ≠ deepfake detection; synthetic-speech detection ≠ speaker identification; lip-sync mismatch ≠ proof of manipulation.
3. Compression, low resolution, blur and bad lighting are not evidence of manipulation.
4. Never fabricate model outputs, timestamps, artifacts, metrics, datasets or capabilities. If a result was not measured, say "not measured".
5. Multimodal superiority is a hypothesis. Report negative results.

### Evidence and explainability
6. Every explanation sentence must trace to an `Evidence` record. No evidence, no sentence.
7. Modalities are analyzed independently before fusion.
8. Missing, low-quality or contradictory evidence must be able to produce `UNCERTAIN`.
9. Use hedged language ("consistent with", "suggests"), never "this is fake".

### Evaluation hygiene
10. Splits are source- and subject-disjoint. Leakage is checked programmatically.
11. Calibration, threshold selection and fusion fitting use calibration/validation splits only.
12. The test split is used once, after thresholds are frozen. Any later change invalidates the result and is logged.
13. Don't claim a multimodal result on a dataset that lacks a modality (e.g. FF++ has no audio).
14. Existing checkpoints are not assumed valid until reproduced (Phase 1) and re-evaluated on held-out data.

### Engineering
15. Do not assume. Unknowns go to §6 and are asked, not guessed. Facts not yet recorded are marked **TBD**.
16. Don't replace or modify existing files in `models/` without approval. Record the hash of every checkpoint.
17. Load only the project's own checkpoints (pickle-based formats can execute code). Prefer `weights_only=True`.
18. Keep modules decoupled; no analyzer imports another analyzer.
19. No scope creep: stay on face-swap/facial manipulation, temporal, audio, lip-sync, fusion and explanation.
20. Large data and checkpoints are not committed to git.
21. Dataset downloads and external installs require the user's go-ahead. Respect dataset licenses.
22. Destructive or outward-facing actions (deleting, pushing, publishing) need confirmation.

---

## 2. Known facts (verified)

| Fact | Source |
|---|---|
| Project folder `C:\P\major` contained only `docs/` (empty) and `models/` at the start | Directory listing, 2026-12-02 |
| `models/best_bilstm.pt.zip` (25 MB), `realitics_audio_cnn_v1.pth.zip` (96 KB), `syncnet_finetuned_best.zip` (66 MB) exist, in PyTorch zip-archive format | Listing and `unzip -l` |
| Python 3.14.7 installed; no NVIDIA GPU detected locally (`nvidia-smi` not found) | Shell check |
| Not a git repository | Environment info |

Everything about what the three models do, how they were trained and how they perform is **unverified** until Phase 1.

---

## 3. Status tracker

Status values: `NOT STARTED` · `IN PROGRESS` · `BLOCKED` · `DONE`

| Phase | Name | Status | Notes |
|---|---|---|---|
| Docs | README, architecture, plan, guardrail | DONE | Created 2026-12-02 |
| 0 | Project foundation | MOSTLY DONE | Schemas, errors, analyzer interface, per-stage YAML configs, pyproject, 121 unit tests. Local env has no torch/OpenCV/ffmpeg (tests use fakes). Latency budget not set |
| 1 | Existing model recovery | NOT STARTED | Blocked on notebooks (user) |
| 2 | Preprocessing, faces, visual model | IN PROGRESS | 2.1 ingestion, 2.2 preprocessing, 2.3-2.4 faces built (none run on a real video; detector choice open) |
| 3 | Modality analyzers | IN PROGRESS | 3.3 lip-sync built (fake scorer only). 3.1 temporal and 3.2 audio blocked on notebooks |
| 4 | Data prep and score caching | NOT STARTED | Needs dataset access (user) |
| 5 | Fusion, calibration, decision | IN PROGRESS | Aggregation + rules-only decision built. Calibration, fusion comparison, threshold freezing not done |
| 6 | Explanation and report | DONE (unit-tested) | Template + KB RAG, optional LLM writer, report builder, HTML view |
| 7 | API and test page | IN PROGRESS | CLI + static HTML report done. FastAPI endpoints not built |
| 8 | Research evaluation | NOT STARTED | |
| 9 | Hardening and release | NOT STARTED | |

### Model registry (fill in during Phase 1)

| Model | File | SHA-256 | Role | Architecture | Input spec | Label convention | Train data | Reported metrics | Reproduced? |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM | `models/best_bilstm.pt.zip` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | No |
| Audio CNN | `models/realitics_audio_cnn_v1.pth.zip` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | No |
| SyncNet (fine-tuned) | `models/syncnet_finetuned_best.zip` | TBD | Lip-sync (audio-video cosine sync score) | Wav2Lip `SyncNet_color` (external repo) | BGR, central 65% crop, 96x96 lower half, 5 frames; mel 80x16 @16 kHz | positives = in sync | FakeAVCeleb-2000 (user dataset), `split` column | Not visible (run output not read) | No. Details in `docs/models/syncnet.md` |
| Visual detector (pretrained) | not chosen | n/a | Visual artifacts | TBD | TBD | TBD | TBD | TBD | n/a |

### Dataset–modality coverage (fill in during Phase 4)

| Dataset | Visual | Temporal | Audio | Lip-sync | Access/licence status |
|---|---|---|---|---|---|
| FaceForensics++ | TBD | TBD | TBD (believed no audio; verify) | TBD | Not requested |
| FakeAVCeleb | TBD | TBD | TBD | TBD | Not requested |

---

## 4. Execution log (append-only, newest at bottom)

| Date | Phase/Task | What was done | Result / evidence | Files changed |
|---|---|---|---|---|
| 2026-12-02 | Pre-work | Read the master context. Inspected the project folder. | Found 3 model zips, no code | none |
| 2026-12-02 | Docs | Asked scoping questions. Wrote the four docs. | User answers recorded in §5 | `docs/README.md`, `architecture.md`, `plan.md`, `guardrail.md` |
| 2026-12-02 | Env probe | Read checkpoint pickle key names without loading. Tried a local venv with CPU torch. | BiLSTM: 2-layer bidirectional LSTM + linear classifier. Audio CNN: stores sample_rate, chunk_duration, n_mels, n_fft, hop_length, label_mapping {REAL, FAKE}. SyncNet: face_encoder conv blocks. Local torch import failed (WinError 126, VC++ runtime). The user then chose Colab/Kaggle, so the venv was deleted. | none (`.venv` removed) |
| 2026-12-02 | Dataset scan | Searched Kaggle for hosted copies | FF++ C23 (~18 GB, `xdxd003/ff-c23`) and FakeAVCeleb (~6.6 GB, `shreyaty08/fakeavceleb`) exist as third-party uploads with unclear licences. Provenance unverified. Not used yet. | none |
| 2026-12-02 | Phase 0 | User chose Kaggle. Wrote pyproject, `schemas.py`, `errors.py`, `analyzers/base.py`, `tests/test_schemas.py`, `notebooks/00_inspect_checkpoints.py` | Written, NOT yet run | see paths |
| 2026-12-02 | Data scan | Read the user's Kaggle datasets `rashikasehgal/realitics-fakeavceleb-2000` (~533 MB) and `-prototype` (~11 MB). The SyncNet notebook `mongapurva/syncnet-finetune` is NOT readable via the connected Kaggle account (kernels.get denied). | 2000 set: `development_2000/metadata.csv` + `videos/` with the 4 FakeAVCeleb categories (FakeVideo-FakeAudio, FakeVideo-RealAudio, RealVideo-FakeAudio, RealVideo-RealAudio). Subfolder counts: 321/319/500/500 (sum 1640, not 2000; unexplained). Whether the models were trained on these: unconfirmed. | none |
| 2026-12-02 | Phase 1.2 | Read the SyncNet Kaggle script (public now) and wrote `docs/models/syncnet.md` | Architecture is third-party Wav2Lip SyncNet_color (non-commercial licence). Pretrained lipsync_expert.pth fine-tuned on realitics-fakeavceleb-2000. Positives include face-swap clips (assumption in the code). Assumes face-centred crop input. No metrics seen. | `docs/models/syncnet.md`, `docs/guardrail.md` |
| 2026-12-02 | Phase 6.1-6.2 (early) | Built the knowledge-base RAG explanation layer: `explain/{types,kb,retriever,generator,verifier,engine}.py`, `knowledge_base/` (8 notes), `configs/explain.yaml`, `configs/explain_templates.yaml`, `tests/test_explain.py` | `pytest`: 11 passed (8 explain + 3 schema). Installed pydantic, pyyaml, pytest into the user's global Python 3.14 (no torch). Note: no LLM is used yet; the template generator is the only generator. KB note text was written by the agent and should be reviewed by the user. | see paths |
| 2026-12-02 | Phase 6 (early) | Added optional LLM generator (`explain/llm_generator.py`, OpenAI-compatible, provider via config), engine error handling + `raw()`, faithfulness evaluation (`evaluation/faithfulness.py`), `configs/explain_llm.example.yaml`, `tests/test_llm_and_eval.py` | `pytest`: 19 passed. Template baseline on 300 synthetic cases: 0 failures, coverage 1.0. The LLM path was tested only with a fake transport. It has never called a real provider. | see paths |
| 2026-12-02 | Stage 1 / Plan 2.1 | Built ingestion: `ingest/{types,probe,validate,__main__}.py`, `configs/ingest.yaml`, 3 new error types, `tests/test_ingest.py` | `pytest`: 33 passed (14 new). ffprobe was FAKED in tests. It has not run against a real video; it is not installed locally. Verify on Kaggle with `python -m realitics.ingest <video>`. | see paths |
| 2026-12-02 | Stage 2 / Plan 2.2 | Built preprocessing: `preprocess/{types,frames,audio,prepare,__main__}.py`, `configs/preprocess.yaml`, `FrameTimingError`, `tests/test_preprocess.py` | `pytest`: 57 passed (24 new). ffmpeg/OpenCV were FAKED. Not run on a real video. Placeholders: segment hop (3.0 s), sampling rate (5 fps), both pending notebooks. | see paths |
| 2026-12-02 | Stage 3 / Plan 2.3-2.4 | Built face stage: `faces/{types,geometry,tracker,quality,detectors,pipeline,__main__}.py`, `configs/faces.yaml`, `tests/test_faces.py` | `pytest`: 79 passed (22 new). Installed numpy (global Python). OpenCV detectors (Haar, YuNet) were NOT run; tracking/quality/crop logic is tested with scripted detectors. Quality thresholds and crop margins are UNCALIBRATED placeholders. | see paths |
| 2026-12-02 | Phase 3.3 | Built lip-sync analyzer: `analyzers/{context,base}.py`, `analyzers/lipsync/{config,features,scorer,analyzer}.py`, `configs/lipsync.yaml`, `read_wav_f32`, schema fields `score_semantics`/`details`, `notebooks/10_run_lipsync.py`, `tests/test_lipsync.py` | `pytest`: 95 passed, 1 skipped (real librosa mel test: numba cannot load locally, same missing VC++ runtime as torch). Verified: crop geometry, frame/channel ordering, window planning, offset scan finds an injected 5-frame shift, UNAVAILABLE paths, evidence passes the explanation verifier. NOT verified: the real SyncNet (torch never run), real mel fidelity, any real video. Mismatch threshold intentionally unset. | see paths |
| 2026-12-02 | Stages 6, 8, 10 | Built `fusion/{types,aggregate,decide}.py`, `configs/fusion.yaml`, `report/{types,builder,html}.py`, `pipeline.py` (+ `build_default_pipeline`), `__main__.py`, tests `test_fusion/test_report/test_pipeline`. Moved `Report` out of `schemas.py` into `report/types.py` (`ForensicReport`). | `pytest`: 121 passed, 1 skipped. Pipeline verified end-to-end with FAKE ffprobe/ffmpeg/detector/frames only. The shipped decision config has `thresholds_frozen: false`, so every real run is UNCERTAIN until calibration + threshold selection (Phase 5) are done. No real video has been processed. | see paths |
| 2026-12-04 | Phases 1, 3-5, 7, 8 | Merged the research branch; added face and voice analyzers, calibration, new fusion policy, web dashboard and Kaggle evaluation scripts; retrained the face model on FakeAVCeleb | `pytest` passes. E1-E3 and lip-sync measured on FakeAVCeleb (identity-disjoint). Original face model does not transfer (test AUC 0.56); retrained model is in-domain only. Lip-sync below the voting bar. Retrained face weights installed locally (hashes match) and checked on five demo clips. False-alarm check on nine outside clips from one creator: none flagged. Not verified: wider genuine footage, or fakes outside FakeAVCeleb. The status table in section 3 predates this entry. | `docs/results.md`, `docs/final-plan.md` |

---

## 5. Decision log

| Date | Decision | Made by | Rationale / notes |
|---|---|---|---|
| 2026-12-02 | Datasets: FaceForensics++ and FakeAVCeleb | User | FF++ for facial manipulation, FakeAVCeleb for audio-visual |
| 2026-12-02 | Visual module adopts a pretrained published detector, then evaluated/calibrated on project data | User | Specific model chosen in Phase 2.5 with the user |
| 2026-12-02 | Backend: FastAPI | User | |
| 2026-12-02 | Frontend: plain HTML test page now, real UI later | User | The UI must consume the same `report.json` |
| 2026-12-02 | Compute: local CPU for inference; Kaggle/Colab for training/extraction | User | Latency budget to be set in Phase 0 |
| 2026-12-02 | Model details deferred; the user will supply notebooks later | User | Phase 1.1 blocks Phases 1 and 3 |
| 2026-12-02 | Explanation: start with knowledge-base RAG; keep all components swappable via config | User | Embeddings/LLM generator and similar-case retrieval remain optional extensions |
| 2026-12-02 | Wav2Lip credit: user will credit Wav2Lip; project is a college project, no public release planned | User | Non-commercial licence acceptable |
| 2026-12-02 | LLM use: free open-source model API only; no self-hosting, no paid credits | User | Provider/model not yet chosen (Q11). Only text measurements are sent to the provider |
| 2026-12-02 | Platform: Kaggle | User | Datasets are already hosted there; checkpoints uploaded as a private dataset |
| 2026-12-02 | REVISED compute: all execution (dev, training, inference) happens on Colab/Kaggle, not locally. Platform to be confirmed (Kaggle recommended). | User | Supersedes the "local CPU inference" row. Local Python 3.14 + torch failed to load (missing VC++ runtime), so the local env was removed. Q3, Q4 and Q6 become moot for local use. |

---

## 6. Open questions / blockers

| # | Question | Needed by | Owner | Status |
|---|---|---|---|---|
| Q1 | Notebooks/code for the BiLSTM, audio CNN and SyncNet (architectures, preprocessing, datasets, splits, metrics) | Phase 1 | User | OPEN |
| Q2 | What is each checkpoint's intended role? (names suggest temporal / audio / lip-sync but are unconfirmed) | Phase 1 | User | OPEN |
| Q3 | Which Python version to use? 3.14 may lack wheels for torch and other libraries. OK to install 3.10–3.12 alongside? | Phase 0 | User | OPEN |
| Q4 | Is ffmpeg installed or may it be installed? | Phase 0 | User | OPEN |
| Q5 | Initialize git in `C:\P\major`? | Phase 0 | User | OPEN |
| Q6 | (Moot while all runs on Kaggle) CPU latency budget (e.g. max minutes per minute of video) | Phase 0 | User | OPEN |
| Q7 (partly answered: the user owns the two realitics-fakeavceleb datasets; FF++ access still unknown) | Have FF++ and FakeAVCeleb access requests been made? Do you already have the data locally? Where? | Phase 4 | User | OPEN |
| Q8 | Is a Kaggle/Colab account with GPU quota available? | Phase 4 | User | OPEN |
| Q9 | Pretrained visual detector: candidate shortlist to be prepared in Phase 2.5. Any preference? | Phase 2 | User | OPEN |
| Q11 | Which free OpenAI-compatible provider and open model for the optional LLM writer? Needs a key stored as a Kaggle Secret / env var `EXPLAIN_LLM_API_KEY` | Phase 6 | User | OPEN |
| Q12 | Audio CNN: what segment hop (overlap) and normalisation were used in training? Currently a placeholder of 3.0 s non-overlapping | Phase 3 | User (audio notebook) | OPEN |
| Q13 | How were the FakeAVCeleb 224x224 clips framed (face margin)? The `sync` crop profile must reproduce that for uploaded videos. Check by comparing crops from `python -m realitics.faces` with dataset frames | Phase 3 | User / agent on Kaggle | OPEN |
| Q14 | Face detector: keep the Haar baseline or use YuNet (needs its ONNX file on Kaggle)? Recommended: YuNet | Phase 2 | User | OPEN |
| Q15 | Run `notebooks/10_run_lipsync.py` on a real and a fake clip and send the output. Needed to confirm the real model loads and to choose the mismatch threshold on validation data | Phase 3/5 | User | OPEN |
| Q16 | GitHub repository for the code (name, owner, public/private) and how to authenticate; `gh` CLI is not installed here | Now | User | OPEN |
| Q10 | Any constraints on video length/size for uploads? | Phase 7 | User | OPEN |

---

## 7. Update protocol

After every task:
1. Set the task's phase status in §3 (`IN PROGRESS` / `DONE` / `BLOCKED`).
2. Append a row to §4 with the evidence (test output, file, hash, metric) — not just "done".
3. Record any decision in §5 and any new unknown in §6.
4. Fill the registries in §3 as the facts are verified.
5. If a guardrail in §1 was violated or waived, log it in §4 with the reason and who approved it.
6. Update "Last updated" at the top.
