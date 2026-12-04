# Realitics final execution plan

Base: this repo (research-xai already merged, HEAD f1b7504).

## 1. Decisions

- Reuse the pipeline, schemas, explain and report. Why: most of the platform already exists.
- Take only the `DeepfakeBiLSTM` and `AudioCNN` classes from Diptanshu. Drop his fusion and `syncnet_best.pt`. Why: his fusion is unvalidated and his SyncNet is at chance.
- Lip-sync uses pretrained Wav2Lip SyncNet_color (HuggingFace, never committed). Why: fine-tuning never beat it.
- Modalities:
  - `visual`: frame-level Xception mean (E1).
  - `visual_temporal`: Xception into the BiLSTM (E2).
  - `audio`, `lipsync`.
  - `crossmodal`: derived and evidence-only. Why: there is no cross-modal model.
- Fusion:
  - LIKELY_FAKE when any reliable modality is at or above its own frozen fake threshold. The verdict is attributed to that modality.
  - LIKELY_REAL when every reliable modality is low AND a face modality and the voice modality are both reliable and low.
  - UNCERTAIN otherwise.
  - Why: FakeAVCeleb fakes are often single-modality.
- Platt calibration per modality on FAVC val. Thresholds chosen on val and frozen; test scored once. Why: guardrails 11-12, and Platt has few parameters for a small val set.
- Visual retrain on FAVC train is gated, not default (job K2).
- Only `torch.load(weights_only=True)`.
- Frontend: FastAPI plus one static HTML/JS page, no build step; system-ui, restrained, data-dense, accessible.

## 2. Architecture

**Add**
- `scripts/strip_ckpt.py`: converts each checkpoint to a state_dict-only `*_sd.pt`.
  - Uses a `torch.serialization.safe_globals` allowlist for the numpy scalar and dtype, because `best_val_auc` breaks `weights_only=True`.
  - `models/*.pt` stays gitignored.
- `analyzers/visual.py`: timm `xception41` (pinned) plus the classifier.
  - Preprocessing: every 20th frame, at most 30.
  - MTCNN(160, margin 20), then (x+1)/2, then resize to 299, then normalise with 0.5.
  - Emits `visual` (per-frame evidence with timestamps) and `visual_temporal` (BiLSTM with lengths).
- `analyzers/audio.py`: 16 kHz mono, 3 s chunks, mel 1024/256/128 over 20-8000 Hz, dB, per-chunk z-norm.
  - Video score = mean over complete chunks. Chunk evidence carries timestamps.
- `analyzers/crossmodal.py`: audio/visual disagreement and the SyncNet best offset as evidence. Reliability 0, never votes.
- `fusion/calibration.py`: applies `configs/calibration.yaml` (Platt a/b, per-modality thresholds, gates, frozen sha256).
- `evaluation/metrics.py` (numpy only): accuracy, precision, recall, F1, rank AUC, FPR, FNR, confusion matrix, 10-bin ECE, Wilson CI.
- `scripts/{kaggle_score,calibrate,evaluate}.py`: raw scores; val in, frozen YAML out; test in, E1-E5 table out (`docs/results.md`). `evaluate.py` refuses to run unless the config is frozen and its hash matches.
- `web/app.py` and `web/static/{index.html,app.js,style.css}`.

**Change**
- `analyzers/lipsync`: pretrained SyncNet_color.
  - BGR input, lower face half at 96 px, 5 frames, mel 80x16, offsets -15..15.
  - confidence = score(0) minus the median score.
  - Use the detected face crop, not the central 65% crop, so that evaluation and deployment use the same path.
- `fusion/decide.py`:
  1. Delete the `fake and real -> UNCERTAIN` contradiction rule. A reliable fake vote wins, and the opposing modalities are listed in the reasons.
  2. The fake path needs only 1 usable modality (`min_agreeing_for_fake: 1`).
  3. LIKELY_REAL also requires coverage: `visual` or `visual_temporal` reliable and low, AND `audio` reliable and low. Without coverage the result is UNCERTAIN ("face/voice not verifiable").
- `fusion/types.py` and `configs/fusion.yaml`:
  - Per-modality threshold dicts.
  - Add `visual_temporal` to `expected_modalities`.
  - A modality votes only if its val AUC on its own label is at least 0.75.
  - Per-video reliability = gate × quality (face-detection rate, audio present and not silent, at least 3 frames or chunks).
- `pipeline.py`: register the analyzers; calibrate before decide.
- `pyproject.toml` extras: `[ml]` CPU torch, torchaudio, pinned timm, opencv-python, scipy, facenet-pytorch (`--no-deps`; its old torch pin is a risk); `[web]` fastapi, uvicorn, python-multipart.

## 3. Kaggle jobs

Dataset: `rashikasehgal/realitics-fakeavceleb-2000`. Outputs are small CSV/JSON files only.

**User action first:** upload the stripped checkpoints plus a zip of `src/` and `configs/` (for `pip install`) to a private Kaggle dataset (browser or kaggle CLI; the 10 MB cap is the Chrome tool's, not the user's). Fallback: score val/test locally on CPU (about 1 h).

- **K0 Audit (CPU).**
  - Print counts per split × category.
  - Assert no identity appears in more than one split.
  - Confirm AudioCNN v3 was trained on this `metadata.csv` train split. This check is blocking.
  - If unproven, retrain AudioCNN on that split (minutes of GPU).
- **K1 Score val+test (GPU, about 1 h)** through the deployment code path.
  - Outputs `scores_{split}.csv` (id, category, identity, raw scores, quality flags) and `segments_{split}.json`.
- **K2 Gated visual retrain (at most 4 GPU h).**
  - Runs only if FF++ visual or visual_temporal val AUC (FV-* vs RV-*) is below 0.80.
  - Fine-tune xception41 on FAVC train, then train the BiLSTM on its features.
  - Pick the deployed model by val AUC before touching test. Report both:
    - FF++-trained = the cross-dataset claim.
    - FAVC-trained = in-domain only.

**Calibration (`calibrate.py`, val only)**
1. Fit Platt per modality on its own label, report val AUC, and set the gate. Labels:
   - visual: FV-* = 1;
   - audio: *-FA = 1;
   - lipsync: any manipulation = 1.
2. Fake thresholds:
   - Negatives are RealVideo-RealAudio val clips for every modality, which bounds the end-to-end FPR.
   - Split a 5% FPR budget across the k voting modalities (about 5/k % each).
   - Verify the fused val FPR. If it exceeds 5%, raise the thresholds.
3. Real threshold: the largest t such that at most 5% of val fakes (by that modality's own label) score ≤ t.
4. With about 75 RR val clips, 1% FPR is under one video. Print the achievable granularity, and report test FPR with a Wilson 95% CI.
5. Freeze and commit the YAML, then run `evaluate.py` on test exactly once.

**Ablation (thresholds frozen on val per variant)**
- E1: visual. E2: visual_temporal. E3: + audio. E4: + lipsync.
- E5: + crossmodal. It does not vote, so E5 may equal E4 numerically; say so.
- Ground truth = any manipulation. Coverage = the modality classes present in the variant (E1/E2: face only). Report per-category recall; E1/E2 miss RV-FA by design.
- Fused AUC uses the max calibrated voting score. Also report the UNCERTAIN rate.

## 4. Dashboard

**API:** `POST /api/analyze` (upload, BackgroundTasks) returns a job id; `GET /api/jobs/{id}` returns report JSON; `GET /api/jobs/{id}/video`.

**Sections and report fields**
- **A. Video overview:** player, duration, fps, resolution, audio present, faces detected or multiple faces.
- **B. Overall assessment:** `decision.label` as a badge with text (never colour alone), attributed modality, `confidence_note`, `uncertainty_reasons`, `modalities_used`/`missing`.
- **C. Per-modality cards:** status, raw score, calibrated score, threshold marker, reliability, gate, val AUC.
- **D. Evidence timeline:** SVG lanes per modality from evidence `t_start`/`t_end` and the segment curves. Click seeks the video.
- **E. Explanation report:** explain-engine sentences linked to evidence ids and citations. Unlinked text is not rendered.
- **F. Technical analysis:** checkpoint hashes, preprocessing, calibration parameters, thresholds, frozen hash, runtime, limitations.

**Accessibility:** feedback within 100 ms, keyboard, visible focus, contrast 4.5:1, reduced motion.

## 5. Task order and acceptance checks

1. **Install the extras.** Acceptance: `import torch, timm, torchaudio, facenet_pytorch, cv2` succeeds.
2. **strip_ckpt.** Acceptance: `load_state_dict(strict=True)` on xception41 and the BiLSTM; audio loads with `weights_only=True`.
3. **Visual analyzers.** Acceptance: matches the notebook pipeline within 1e-4 on the same frames; test.
4. **Audio analyzer.** Acceptance: chunk count and score match the reference on one clip; test.
5. **Lip-sync rewire.** Acceptance: a real FAVC clip peaks near offset 0; test.
6. **Crossmodal analyzer plus registration.** Acceptance: the CLI yields all five results.
7. **decide.py changes.** Acceptance, as tests:
   - single fake → LIKELY_FAKE;
   - visual unreliable with everything else low → UNCERTAIN;
   - covered and all low → LIKELY_REAL;
   - unfrozen → UNCERTAIN.
8. **kaggle_score, K0, K1 (and K2 if gated).** Acceptance: one row per clip; no NaN except rows flagged unavailable.
9. **calibrate and metrics.** Acceptance: metrics tests on known values pass; the YAML is frozen.
10. **evaluate, test once.** Acceptance: `docs/results.md` has the E1-E5 table with CIs.
11. **API, dashboard and README** (run in parallel with tasks 8-10). Acceptance: upload renders A-F; keyboard, reduced-motion and narrow-screen checks pass; full test suite passes.

## 6. Risks and honest limitations

- FF++ AUC .987 comes from a random split with likely leakage. Never cite it.
- If visual is at chance on FAVC:
  - it cannot vote or vouch, so the system never says LIKELY_REAL and real videos become UNCERTAIN (designed behaviour);
  - K2 is the remedy, with an in-domain caveat.
- The single-strong-modality rule sums the per-modality FPRs. This is controlled by the per-modality budget, verified on val, and reported on test with a CI.
- Lip-sync is weak (AUC .64-.84; only 51% of real clips land near 0 offset). It may fail the gate and stay evidence-only.
- The audio results are valid only if K0 proves no train/val/test overlap.
- Preprocessing shift: FAVC is pre-cropped 224² faces, uploads are full frames. Calibration may not transfer; section F states this.
- One face only (multiple faces → no LIKELY_REAL); no claims beyond FAVC/FF++ manipulations.
- Scores are evidence, not proof.
- Wav2Lip weights are non-commercial.
