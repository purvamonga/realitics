# Evaluation results

Measured on Kaggle (private notebook `realitics-evaluate`) with the dataset
`rashikasehgal/realitics-fakeavceleb-2000`. Calibration and thresholds were fitted on the validation split;
the tables report the test split. Train, validation and test share no identity. Duplicate clips were removed
(1996 of 2000 remain: 300 validation clips, 298 test clips).

## The face model does not transfer between datasets

| Face model | Frame model val AUC | Frame model test AUC | Sequence model val AUC | Sequence model test AUC |
|---|---|---|---|---|
| Original notebook model (FaceForensics++-style training) | 0.629 | 0.565 | 0.615 | 0.558 |
| Retrained on the FakeAVCeleb train split | 0.9999 | 1.000 | 0.9997 | 1.000 |

The original model's 0.987 AUC on its own random video-level split does not carry over: on FakeAVCeleb it is
close to guessing. The retrained model's near-perfect score is **in-domain**: the same manipulation methods,
recording style and face cropping appear in training and test. It is not evidence of general deepfake accuracy.

## Each analysis on its own label (test)

| Analysis | n | AUC | validation AUC | recall at threshold | FPR at threshold | ECE | Brier |
|---|---|---|---|---|---|---|---|
| Face, frames (label: face manipulated) | 297 | 1.000 | 1.000 | 1.000 | 0.020 | 0.002 | 0.000 |
| Face over time | 297 | 1.000 | 1.000 | 1.000 | 0.020 | 0.003 | 0.000 |
| Voice (label: voice synthetic) | 298 | 0.998 | 0.999 | 0.993 | 0.041 | 0.017 | 0.017 |

## Does adding modalities help? Any manipulation versus genuine (test)

`UNCERTAIN` counts as not flagged. FPR is the share of genuine clips called `LIKELY_FAKE`.

| Variant | AUC | precision | recall (95% CI) | F1 | FPR (95% CI) | fakes called real | UNCERTAIN | accuracy when decided |
|---|---|---|---|---|---|---|---|---|
| E1 face frames only | 0.809 | 0.980 | 0.665 (0.601-0.724) | 0.793 | 0.041 (0.014-0.113) | 0.321 | 0.020 | 0.743 |
| E2 + face over time | 0.809 | 0.980 | 0.670 (0.606-0.728) | 0.796 | 0.041 (0.014-0.113) | 0.317 | 0.020 | 0.747 |
| E3 + voice | 0.999 | 0.974 | 0.996 (0.975-0.999) | 0.985 | 0.081 (0.038-0.166) | 0.004 | 0.010 | 0.976 |

Share of test clips flagged `LIKELY_FAKE`, by category (video-audio):

| Variant | Fake-Fake | Fake-Real | Real-Fake | Real-Real |
|---|---|---|---|---|
| E1 | 0.987 | 1.000 | 0.013 | 0.041 |
| E2 | 0.987 | 1.000 | 0.027 | 0.041 |
| E3 | 0.987 | 1.000 | 0.987 | 0.081 |

Confusion counts:

| Variant | Genuine: fake / real / uncertain | Manipulated: fake / real / uncertain |
|---|---|---|
| E1 | 3 / 68 / 3 | 149 / 72 / 3 |
| E2 | 3 / 68 / 3 | 150 / 71 / 3 |
| E3 | 6 / 65 / 3 | 223 / 1 / 0 |

## Reading these numbers

- **Multimodal evidence helps here, for a clear reason.** A face-only system cannot see a synthetic voice over a
  genuine face: it flags 1% of those clips and calls most of them real. Adding the voice analysis flags 99%.
- **It has a cost.** Genuine clips wrongly flagged rose from 4% to 8% (3 to 6 of 74). The intervals overlap, and
  8% exceeds the 5% budget targeted on validation.
- **The temporal model adds almost nothing** over the frame model on this data (one more clip detected).
- **Thresholds are very aggressive**, because validation separation is nearly perfect. In raw model scores a
  clip is flagged from about 0.085 (face frames), 0.002 (face over time) and 0.24 (voice). The "clear" and
  "flag" thresholds coincide, so no single analysis can come out inconclusive. One analysis is enough for
  `LIKELY_FAKE`. **This calibration is valid for FakeAVCeleb-style clips only.** It has not been tested on other
  genuine footage, and false alarms there are likely.
- The voice model was early-stopped on this validation split, so its calibration is slightly optimistic. Its
  test split was not used in training.
- Fake clips may borrow a donor identity from another split; splits are disjoint by target identity only.
- E5 (cross-modal comparison) never votes, so it cannot change these numbers.

## Lip-sync (E4)

Not yet measured with the final code.

## Run history

| Notebook version | Outcome |
|---|---|
| 1 | Cancelled by Kaggle (exit 137) after retraining |
| 2 | Succeeded; face results valid. Voice and lip-sync failed on every clip (WAV header bug, since fixed) |
| 3, 7, 8 | Cancelled by Kaggle (exit 137). Version 7 logged no memory growth (about 30 GB free shortly before); the cause is unknown |
| 4, 5, 6 | Stopped while waiting in the GPU queue |
| 9 | Voice stage completed; source of the E1 to E3 tables |

The test split was scored more than once because of these failures. No threshold, model or rule was chosen from
test results: calibration and the retrain decision use validation only.
