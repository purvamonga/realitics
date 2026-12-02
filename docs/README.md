# Realitics — Explainable Multimodal Deepfake Detection

Realitics is an explainable, multimodal video forensics system. Given a video, it does not just answer "real or fake?". It answers:

> **What evidence suggests this video was manipulated, where does it occur, which analysis found it, and how reliable is that evidence?**

## Central research question

Does combining visual, temporal, audio and cross-modal (lip-sync) evidence improve deepfake detection and explainability compared with image-only detection?

The project does not assume the answer is yes. The evaluation measures whether, and under which conditions, fusion helps.

## What the system analyses

| Modality | Question it answers |
|---|---|
| Visual | Do the face crops show manipulation artifacts (blending, boundaries, texture)? |
| Temporal | Is facial identity, landmark and expression behaviour consistent across frames? |
| Audio | Does the speech show synthetic or manipulated characteristics? |
| Lip-sync | Do mouth movements correspond to the speech audio? |
| Cross-modal | Are the modality findings consistent with each other? |

Each modality produces its own assessment first. Findings are then fused by a transparent, evaluable method into one of three outcomes:

- `LIKELY_FAKE`: strong, consistent evidence of manipulation.
- `LIKELY_REAL`: no substantial evidence, and enough usable modalities to say so.
- `UNCERTAIN`: evidence is missing, unreliable, contradictory or weak. The system must not force a verdict.

## Principles

1. **Evidence-driven.** Every explanation traces to a real model output or measurement (with timestamps and frame refs). Nothing is fabricated.
2. **Modality independence before fusion.**
3. **Uncertainty is a first-class output.**
4. **Scientific integrity.** Model confidence is not the probability of manipulation. Lip-sync mismatch is not proof of manipulation. Synthetic-speech detection is not speaker identification. Anomaly detection is not deepfake detection.
5. **Honest limits.** Compression, low light, blur and dubbing are not treated as manipulation evidence.

## Current status

Work in progress. Built and unit-tested (with fakes; not yet run on real videos): ingestion, preprocessing, face detection/tracking, the lip-sync analyzer, evidence aggregation, a rules-based decision engine, the explanation layer (knowledge-base RAG with an optional LLM writer) and the report builder with an end-to-end pipeline. Not built: the visual, temporal and audio analyzers, cross-modal analysis, calibrated fusion, the web API and the research evaluation. With no calibrated scores yet, the system can only answer `UNCERTAIN`, by design. See [`guardrail.md`](guardrail.md) for the live status.

Credit: lip-sync uses a SyncNet from [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) (research / non-commercial use).

## Documentation map

| File | Purpose |
|---|---|
| [`README.md`](README.md) | This overview |
| [`architecture.md`](architecture.md) | System architecture, module contracts, end-to-end pipeline flow |
| [`plan.md`](plan.md) | Phased execution plan with tasks, deliverables and exit criteria |
| [`guardrail.md`](guardrail.md) | Rules, living status tracker, decision log and open questions. Updated as work proceeds |

## Decisions made so far

- **Datasets:** FaceForensics++ and FakeAVCeleb.
- **Visual model:** adopt a pretrained published detector, then evaluate and calibrate it on project data. The specific model is chosen in Phase 2.
- **Backend:** FastAPI (Python).
- **Frontend:** a plain HTML test page for now. A proper UI comes later.
- **Compute:** inference runs locally on CPU (no local NVIDIA GPU). Heavy training and feature extraction run on Kaggle or Colab.
- **Existing models:** BiLSTM, audio CNN and SyncNet checkpoints exist. Their details are filled in from the author's notebooks (Phase 1).
