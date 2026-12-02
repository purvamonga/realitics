# Research extraction report

**Scope:** 14 PDFs in `research_papers/`, extracted in two batches: p01–p11 first, then the audio batch p12–p14. No production code was changed.

**Outputs:**
- `research_papers_inventory.json`: 14 papers
- `research_claims.jsonl`: 74 claims

## Method

- Text was extracted per PDF page with PyMuPDF. The main body was read up to the References heading. Appendices and supplementary material were **not** reviewed.
- Claims are claim-oriented, not fixed-size chunks: one passage per claim, kept only if relevant to Realitics.
- **Verification:**
  - Every `source_text` was machine-checked as a substring of its cited PDF page.
  - Normalization covers whitespace, ligatures, quotes, line-break hyphens and soft hyphens (U+00AD).
  - Result: **74/74 matched, 0 failures.**
  - Each `claim` was written from its own `source_text`. Where a claim also uses a number from a table on the same page, `conditions` says so.
- **Page convention:** `page` is the 1-based PDF page index. `printed_page_offset` in the inventory converts it to the printed page.
- **Batch 2 appended only.** The 57 batch-1 lines are byte-identical to before. `msoc-2024-av-models-miss-desync` is `METHOD`, which is the approved reclassification.

## Papers processed (14/14)

| # | Paper (short) | Year | Claims | S | L | Other |
|---|---|---|---|---|---|---|
| p01 | FakeAVCeleb (Khalid et al.) | 2021 | 6 | 0 | 3 | 3 DATASET |
| p02 | MSOC multi-stream one-class (Lee et al.) | 2024 | 5 | 0 | 3 | 2 METHOD |
| p03 | Intra/cross-modal sync (Anshul et al., ICCV) | 2025 | 5 | 1 | 3 | 1 BACKGROUND |
| p04 | RNN deepfake detection (Güera & Delp, AVSS) | 2018 | 5 | 4 | 1 | – |
| p05 | Grad-CAM XAI (Budati et al., INCET) | 2025 | 3 | 0 | 2 | 1 METHOD |
| p06 | Face warping artifacts (Li & Lyu, CVPRW) | 2019 | 6 | 1 | 5 | – |
| p07 | AVFF (Oorloff et al., CVPR) | 2024 | 4 | 1 | 2 | 1 METHOD |
| p08 | FaceForensics++ (Rössler et al., ICCV) | 2019 | 7 | 1 | 4 | 1 DATASET, 1 METHOD |
| p09 | Recurrent conv. strategies (Sabir et al., CVPRW) | 2019 | 4 | 2 | 2 | – |
| p10 | Joint AV deepfake detection (Zhou & Lim, ICCV) | 2021 | 7 | 2 | 2 | 1 DATASET, 1 METHOD, 1 BACKGROUND |
| p11 | ASVspoof 2021 (Yamagishi et al.) | 2021 | 5 | 1 | 2 | 1 DATASET, 1 BACKGROUND |
| p12 | Mel-spectrogram CNN under channel mismatch (Fathan et al., ICME) | 2022 | 7 | 1 | 3 | 2 METHOD, 1 BACKGROUND |
| p13 | Explainable speech-deepfake detection, SHAP (Yu et al., JISA) | 2024 | 5 | 0 | 3 | 2 METHOD |
| p14 | Generalizing deep-audio fake detectors (Gasenzer & Wolter, TMLR) | 2024 | 5 | 2 | 1 | 1 METHOD, 1 DATASET |

**Totals:** 74 claims.
- **By claim type:** SUPPORT 16, LIMITATION 36, METHOD 11, DATASET 7, BACKGROUND 4.
- **By modality:** audio 19, visual 18, lipsync 11, xai 9, multimodal 7, temporal 7, cross_modal 3.

| Realitics key | SUPPORT | LIMITATION | other |
|---|---|---|---|
| `visual.face_artifact` | 4 | 13 | 2 |
| `temporal.instability` | 4 | 4 | 0 |
| `audio.synthetic_speech` | 4 | 10 | 10 (5 METHOD, 3 DATASET, 2 BACKGROUND) |
| `lipsync.mismatch` | 3 | 6 | 4 |
| *(no key: cross-modal, XAI, dataset-level)* | 1 | 5 | 6 |

Some claims map to two keys, so the key rows add up to more than 74.

**`audio.synthetic_speech` coverage** (24 claims from 6 papers: p02, p10, p11, p12, p13, p14):
- **SUPPORT (4):**
  - ASVspoof 2021 LA countermeasure EER.
  - Mel-spectrogram CNN EER on ASVspoof 2019 LA.
  - Stable vocoder spectral fingerprints.
  - Generalization to unseen vocoders on clean, same-corpus data.
- **LIMITATION (10):** codec/channel mismatch, unseen attacks or vocoders, representation dependence, training-data dependence, attribution reliability.
- **METHOD (5):** Mel-spectrogram rationale, codec augmentation, single- vs fused-representation ablation, SHAP and integrated-gradients attribution.

**Remaining gaps:**
- No paper evaluates a Mel-spectrogram CNN on audio extracted from talking-face videos (FakeAVCeleb SV2TTS audio).
- The SUPPORT evidence comes only from ASVspoof and WaveFake-style benchmarks.
- No paper covers Xception specifically under FakeAVCeleb conditions beyond baseline tables.

## Metadata: missing or less reliable

- **No DOI printed in the PDF** for p01, p02, p03, p04, p06, p07, p08, p09, p10, p14. Left `null`; not looked up externally.
- **Year taken from the CVF file name** for p03, p06, p07, p08, p09, p10; the page text only names the conference.
- **p01 (FakeAVCeleb):**
  - Recorded as arXiv, since the PDF says "Preprint. Under review."
  - Year 2021 comes from arXiv ID 2108; this file is v4 (2022).
  - The DOI printed in the paper belongs to the dataset, not the paper.
- **p02 (MSOC):** arXiv only.
- **p04 (Güera & Delp):** venue taken from PDF metadata. No printed page numbers.
- **p12 (Fathan et al.):** no printed page numbers.
- **p13 (Yu et al.):** title taken from page 1; the file name (`1-s2.0-S2214212624000231-main`) does not give it.
- **p14 (Gasenzer & Wolter):**
  - TMLR (04/2024), with the OpenReview URL taken from page 1.
  - 24-page PDF; the appendix after References was not reviewed.
- **`source_url`:** set only where derivable from the PDF itself (arXiv ID, printed DOI or printed OpenReview link).

## Duplicate or overlapping claims

These are distinct passages, but they support the same point, so retrieval should not count them as independent confirmation:

- **Good lip-sync despite manipulation:** fakeavceleb-2021-arvf-perfectly-lipsynced, msoc-2024-consistent-generation-evades-sync, anshul-2025-cross-modal-only-misses-aligned-fakes.
- **Visual detector depends on the manipulation method:**
  - anshul-2025-visual-only-method-dependent and avff-2024-baselines-fail-gan-and-audio-only report **identical baseline numbers**. This is one result.
  - ffpp-2019-neuraltextures-harder is a separate result on the same point.
- **Compression sensitivity (visual and audio):** li-lyu ×2, ffpp ×2, asvspoof-2021-df-codec-distortions.
- **Audio channel/codec confound:**
  - asvspoof-2021-encoding-transmission-artefacts ≈ fathan-2022-channel-obscures-artefacts: same point, two sources.
  - fathan-2022-channel-mismatch-degrades and asvspoof-2021-df-overfitting-gap both rest on the **same ASVspoof 2021 evaluation data**, so they are not independent confirmation.
- **Unseen generators (audio):**
  - asvspoof-2021-df-overfitting-gap, yu-2024-unknown-techniques-caveat and gasenzer-2024-stft-fails-bigvgan support the limitation.
  - yu-2024-unknown-techniques-caveat is a caveat without an experiment, similar to guera-2018-unseen-techniques-untested.
- **Vocoder-resynthesis datasets:** zhou-lim-2021-vocoder-resynthesis-dataset ≈ gasenzer-2024-wavefake-same-corpus-resynthesis. Different datasets, same construction caveat.
- **Spectral generation artifacts:** fathan-2022-generative-upsampling-artefacts *simulates* them; gasenzer-2024-stable-frequency-artifacts *measures* them in averaged spectra. Related, not redundant.
- **Shared benchmarks:** fathan-2022-melspec-cnn-asv19-eer and the Yu et al. ablation both use ASVspoof 2019 LA.
- **Saliency reliability:** zhou-lim-2021-shuffled-model-random-saliency (video) and yu-2024-attribution-also-supports-bonafide (audio). Same evidence_type, different modalities.
- **Dataset capture conditions:** fakeavceleb-2021-selection-criteria, ffpp-2019-frontal-unoccluded-selection.
- **Benign audio-visual desync:** avff-2024-coherence-method-limitations, zhou-lim-2021-offscreen-speaker-removed.

## Ambiguous or conflicting evidence

- **Generalization of audio detectors is conditional, not contradictory.**
  - gasenzer-2024-generalize-unseen-generators reports good generalization to unseen vocoders on clean, one-second, same-corpus clips.
  - ASVspoof 2021 DF and Fathan et al. report large degradation under unseen attacks plus codec and channel mismatch.
  - Retrieval should keep both and condition on recording/compression context.
- **Attribution results disagree across models.**
  - Yu et al. (SHAP): attribution concentrated at F0 and harmonics, mostly below 4 kHz.
  - Gasenzer & Wolter (integrated gradients): frequencies above about 4 kHz matter more.
  - This supports treating attribution as model-specific, never as artifact localization.

## Claims requiring human review

1. **Budati et al. 2025 (all 3 claims).** 99.94% accuracy from about 6 test videos. Grad-CAM "pinpointing manipulated regions" framing not adopted. Low-strength evidence.
2. **zhou-lim-2021-scorecam-focus-mouth.** The authors read mouth-focused saliency as proof of learned sync; the Realitics interpretation rejects attention-as-proof.
3. **zhou-lim-2021-language-agnostic-claim.** Asserted without a per-language comparison. Kept as BACKGROUND with a caveat.
4. **anshul-2025-sync-aids-detection-not-consistent-fakes.** Reports Feng et al. (AVAD) second-hand.
5. **Author premises or speculation, not measurements:**
   - guera-2018-frame-by-frame-flicker
   - sabir-2019-frame-wise-manipulation-temporal-artifacts
   - sabir-2019-small-dataset-overfitting
   - avff-2024-viseme-phoneme-correspondence
   - fathan-2022-melspec-keeps-fine-structure ("we believe")
   - fathan-2022-generative-upsampling-artefacts (simulated, not measured)
6. **Sabir et al. evaluation conditions.** It is ambiguous which FF++ quality level was used.
7. **fakeavceleb-2021-composition** (500/500/9,000/10,000) vs the project's FakeAVCeleb-2000 subset (321/319/500/500).
8. **12 claims with empty `description_keys`.** Decide whether they become global caveats.
9. **Yu et al. 2024:**
   - SHAP conclusions rest on two illustrated utterances.
   - The "about 8%" and "about 6%" ablation EER increases do not say whether they are absolute or relative.
10. **Fathan et al. 2022:**
    - The text attributes 38.23% DF EER to the "ASVspoof2019 dataset only-based supervised model", while Table 3 labels that row "original + Spoof Augmentations".
    - `conditions` in fathan-2022-channel-mismatch-degrades uses the text's wording; check the table before citing the number.
11. **gasenzer-2024-stable-frequency-artifacts.** The fingerprints are visible only in means over 2,500 clips. Do not present them as visible in a single clip.
12. **Not extracted:**
    - The HOHA-vs-web source confound in Güera & Delp.
    - Table-only numbers, unless stated in the text.
    - The p14 appendix.

## Safeguards applied

- No claim states or implies that a single video or audio clip is fake.
- Attribution claims (Grad-CAM, ScoreCAM, SHAP, integrated gradients) state that high attribution does not show an artifact exists.
- Synthetic-speech claims state that detection concerns how audio was produced, not speaker identity.
- Dataset- and benchmark-specific results name their dataset and conditions.
