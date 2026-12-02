# SyncNet (fine-tuned) — model record

Source: Kaggle script `mongapurva/syncnet-finetune` (version 7, last run 2026-11-29, T4 GPU). Everything below is read from that code. Training outputs and metrics were **not** visible, so none are reported here.

Checkpoint: `models/syncnet_finetuned_best.zip`. This is the `syncnet_finetuned_best.pt` that the script saves with `torch.save(model.state_dict())`, i.e. a plain state dict that was renamed to `.zip`.

## What it is
- **Architecture:** `SyncNet_color` from the third-party Wav2Lip repo (`github.com/Rudrabha/Wav2Lip`, `models/syncnet.py`). The class definition is **not** in this project and must be vendored or cloned to load the weights.
- **Starting weights:** Wav2Lip `lipsync_expert.pth` (from a Hugging Face mirror `Nekochu/Wav2Lip`), then fine-tuned with AdamW (lr 1e-5, wd 1e-4, batch 128, 8 epochs, cosine schedule). Best epoch picked by **validation AUC**, with the pretrained model as the baseline to beat.
- **Licence:** the script notes the Wav2Lip weights/code are for research / **non-commercial** use only. This constrains any release of the project.

## What it outputs
Audio and video embeddings. The sync score is their **cosine similarity** (`(ae * ve).sum(1)`). Higher means audio and mouth agree. It is a *sync score*, not a probability of fakeness.

## Input specification (must be reproduced exactly at inference)
| Item | Value |
|---|---|
| Video | Frames read with OpenCV, **BGR kept** (no RGB conversion) |
| Spatial crop | **Central 65%** of the frame (`CROP=0.65`) → resize to 96×96 → keep the **lower half** (48×96) |
| Face localisation | **None.** The script assumes the clip is already a face-centred crop (it refers to a "224x224 clip"). Arbitrary uploaded videos need a face-crop step that matches this framing |
| Video window | 5 consecutive frames stacked into 15 channels → tensor `(15, 48, 96)`, scaled `/255` |
| Audio | ffmpeg → mono, 16 kHz; pre-emphasis 0.97; STFT n_fft=800, hop=200, win=800; 80 mel bins, fmin 55, fmax 7600; `20*log10` minus 20; normalised to [-4, 4] |
| Audio window | 16 mel steps → `(1, 80, 16)` |
| Alignment | mel start index = `int(80 * frame_index / fps)` |
| Training augmentation | random horizontal flip of the video |

## Training setup
- **Positives (in sync):** clips from `RealVideo-RealAudio` ("real") and `FakeVideo-RealAudio` clips that are **not** Wav2Lip (labelled `faceswap_or_fsgan`). The script comments this as an **assumption**.
- **Negatives:** the same video with audio shifted by 4–50 frames (either direction), or (20%) audio from a different clip.
- **Data:** `rashikasehgal/realitics-fakeavceleb-2000`, using the `split` column in `metadata.csv` (train/val/test). Duplicate files are removed by MD5.
- **Held-out evaluation in the script:** an offset scan (±15 frames) comparing pretrained vs fine-tuned, reporting the fraction of clips whose best offset is within ±1 frame, and an AUC of real vs each fake group using confidence = score at offset 0 minus the median score.
- **Reported metrics:** none available to me. The run output was not accessible.

## Things this implies for Realitics
1. **Lip-sync only.** The model measures audio-visual agreement. Per the project principles, a mismatch is evidence to weigh, not proof of manipulation (dubbing, silence and occlusion also cause it).
2. **Face-swap clips are labelled "in sync" for training.** So the model is not trained to flag face-swaps. It targets lip-sync manipulation (e.g. Wav2Lip clips) and mismatched audio. Treat its output as a sync cue only.
3. **Preprocessing gap for uploads.** Inference on arbitrary videos needs face detection plus a crop that matches the training framing. This is an open task in Phase 2/3.
4. **Evaluation caveat.** The fine-tuning used FakeAVCeleb groups. Final results must be computed on the frozen test split, not on the numbers printed by this script.
5. **Unverified.** Whether `split` in `metadata.csv` is disjoint by speaker/identity has not been checked (leakage audit, Phase 1.3).
