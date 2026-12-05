# Realitics

Explainable multimodal deepfake analysis. A video is examined by separate face, face-over-time, voice and
lip-sync analyses; the findings are combined into `LIKELY_FAKE`, `LIKELY_REAL` or `UNCERTAIN`, and every
sentence of the explanation traces to a recorded measurement.

Project goals and design: [docs/README.md](docs/README.md). Decisions behind the current build:
[docs/final-plan.md](docs/final-plan.md). Measured performance: [docs/results.md](docs/results.md).

## Results in one table

Test split of FakeAVCeleb, identity-disjoint. Details and caveats: [docs/results.md](docs/results.md).

| Analyses used | AUC | fakes flagged | genuine clips wrongly flagged |
|---|---|---|---|
| Face only | 0.809 | 66.5% | 4.1% |
| Face + face over time | 0.809 | 67.0% | 4.1% |
| Face + face over time + voice | 0.997 | 98.7% | 8.1% |

**Treat face only as the dependable figure.** The voice result does not carry over to other speech: on 600 outside
clips (the In-the-Wild set) the voice model performed at chance, AUC 0.467
([details](docs/results.md#voice-outside-speech-test-2026-12-05)). Even inside FakeAVCeleb it is probably
flattering: most of the dataset's synthetic voices carry digital silence or an unusually quiet background that
genuine clips rarely have (68 of 75 and 53 of 75 synthetic-voice validation clips, against 2 of 75 genuine ones).
The voice model was retrained to ignore that, but this dataset cannot show how far it succeeded.

Lip-sync was measured too (validation AUC 0.745) and stays just under the 0.75 bar to vote, so it is shown in
reports but does not change the verdict.

**Scope:** these numbers, and the shipped calibration, apply to FakeAVCeleb-style talking-face clips. The face
model was retrained on that dataset; the earlier FaceForensics++-style model scores only 0.56 AUC on it. On
other video behaviour is barely tested: nine genuine clips from one creator, also used when choosing the voice
model, raised no false alarm. On other speech the voice model failed, as above.

## Setup

Needs Python 3.10 to 3.12 and ffmpeg on the PATH.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -e ".[ml,api,dev]"
```

```powershell
.venv\Scripts\python -m pip install --no-deps facenet-pytorch
```

### Model files

Weights are not in git. Put the training exports (`best_xception_deepfake_new.pt.zip`, `best_bilstm_new.pt.zip`,
`realitics_audio_cnn_v3_export_model.zip`) in one folder and convert them:

```powershell
.venv\Scripts\python scripts\prepare_models.py ..
```

Optional lip-sync model (pretrained Wav2Lip SyncNet, research and non-commercial use only):

```powershell
.venv\Scripts\python scripts\setup_lipsync.py
```

A model that is missing is simply not run, and the report says so.

The voice model in use is the retrained one: save `audio_cnn_v4.pt` from `audio_export.zip` (the export of
`colab/train_audio.ipynb`) as `models/audio_cnn.pt`. `configs/calibration.yaml` is bound to that exact file. A newly
retrained file has a different hash and needs the `calibration.yaml` exported with it. Running
`scripts/prepare_models.py` again puts the earlier, faulty voice model back, and its voice result then cannot vote.

`configs/calibration.yaml` was also fitted for the retrained face models (`xception_favc.pt` and `bilstm_favc.pt`,
produced by the Kaggle evaluation). Save them as `models/xception_ft.pt` and `models/bilstm.pt`. With any other
face weights the face calibration is ignored, the report says so, and no video can be called `LIKELY_REAL`. Running
`scripts/prepare_models.py` again overwrites both files with the original notebook weights.

## Run

Dashboard on http://127.0.0.1:8000 (local use only; there is no authentication):

```powershell
.venv\Scripts\python -m realitics.web
```

Command line (writes `report.json` and `report.html`):

```powershell
.venv\Scripts\python -m realitics path\to\video.mp4 out
```

Tests:

```powershell
.venv\Scripts\python -m pytest
```

## How a verdict is reached

1. Each analysis produces a raw score, an input-quality reliability and timestamped measurements.
2. `configs/calibration.yaml`, fitted on the validation split, maps raw scores to calibrated ones and holds each
   analysis's thresholds. An analysis whose validation AUC is below 0.75 is shown but may not vote.
3. One reliable analysis above its threshold gives `LIKELY_FAKE`, and the report names it. Fakes often touch only
   one stream, so a genuine face does not cancel a synthetic voice.
4. `LIKELY_REAL` needs a usable face result and a usable voice result, none of them suspicious. The voice is usable
   only if the audio has at least 3 s; shorter audio is scored and shown but does not vote.
5. Everything else is `UNCERTAIN`. Without a calibration file every verdict is `UNCERTAIN`.

## Evaluation on Kaggle

Attach the dataset `rashikasehgal/realitics-fakeavceleb-2000` and a dataset holding the three converted
checkpoints (each may be split into `*.partNN`), enable GPU and internet, and run:

```python
!git clone -q https://github.com/purvamonga/realitics.git /kaggle/temp/realitics
!python /kaggle/temp/realitics/kaggle/evaluate.py
```

It checks that the splits are identity-disjoint, scores validation and test clips through the same code the
dashboard uses, fits calibration on validation, and writes `calibration.yaml` and `results.md`.

`kaggle/finish.py` continues from an earlier run's output (scores and retrained weights) and prints its results
to the log in stages, which survives a cancelled session.

## Limitations

- **Do not rely on the voice result outside FakeAVCeleb.** On outside speech it was at chance: a flag does not show
  that a voice is synthetic, and a pass does not show that it is genuine. `LIKELY_REAL` requires an unflagged voice
  result, so it is weaker there too. The model was also released with one agreed check not met (one noise-gated
  genuine clip is still flagged). See [docs/results.md](docs/results.md).
- **Audio shorter than 3 s gets no voice vote.** Its score follows length more than authenticity: in the outside
  test 76 of 83 genuine clips under 2 s were over the threshold. Such a video cannot be called `LIKELY_REAL`, and
  only the face analyses can call it `LIKELY_FAKE`.

- Scores are model outputs. They are not proof, and not the probability that a video was manipulated.
- Evaluation uses FakeAVCeleb clips, which are pre-cropped talking faces. Performance on full-frame, heavily
  compressed or unseen manipulation methods is not established.
- Only the primary face is analyzed. The face models read at most the first 600 frames.
- The voice analysis is meant to detect synthetic-speech traces. It does not identify the speaker.
- The face-over-time score combines appearance and change over time; there is no separate pure temporal model.

## Credits

Team work by the repository authors; see the commit history. Lip-sync uses
[Wav2Lip](https://github.com/Rudrabha/Wav2Lip) (K R Prajwal et al., ACM MM 2020). Face detection for the face
models uses [facenet-pytorch](https://github.com/timesler/facenet-pytorch).
