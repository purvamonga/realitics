# Evaluation results

Measured on Kaggle (private notebook `realitics-evaluate`) with the dataset
`rashikasehgal/realitics-fakeavceleb-2000`. Calibration and thresholds were fitted on the validation split;
the tables report the test split. The voice model was later retrained on Google Colab (see the voice section
below). Train, validation and test share no identity. Duplicate clips were removed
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
| Voice, retrained (label: voice synthetic) | 298 | 0.993 | 0.997 | 0.960 | 0.027 | 0.027 | 0.029 |

The earlier voice model, now replaced, measured AUC 0.998 (validation 0.999), recall 0.993, FPR 0.041.

## Does adding modalities help? Any manipulation versus genuine (test)

`UNCERTAIN` counts as not flagged. FPR is the share of genuine clips called `LIKELY_FAKE`.

| Variant | AUC | precision | recall (95% CI) | F1 | FPR (95% CI) | fakes called real | UNCERTAIN | accuracy when decided |
|---|---|---|---|---|---|---|---|---|
| E1 face frames only | 0.809 | 0.980 | 0.665 (0.601-0.724) | 0.793 | 0.041 (0.014-0.113) | 0.321 | 0.020 | 0.743 |
| E2 + face over time | 0.809 | 0.980 | 0.670 (0.606-0.728) | 0.796 | 0.041 (0.014-0.113) | 0.317 | 0.020 | 0.747 |
| E3 + voice (retrained) | 0.997 | 0.974 | 0.991 (0.968-0.998) | 0.982 | 0.081 (0.038-0.166) | 0.009 | 0.010 | 0.973 |
| E3 with the earlier voice model (replaced) | 0.999 | 0.974 | 0.996 (0.975-0.999) | 0.985 | 0.081 (0.038-0.166) | 0.004 | 0.010 | 0.976 |
| E4 + lip-sync | same as E3: lip-sync did not qualify to vote (see below) | | | | | | | |

Share of test clips flagged `LIKELY_FAKE`, by category (video-audio):

| Variant | Fake-Fake | Fake-Real | Real-Fake | Real-Real |
|---|---|---|---|---|
| E1 | 0.987 | 1.000 | 0.013 | 0.041 |
| E2 | 0.987 | 1.000 | 0.027 | 0.041 |
| E3 | 1.000 | 1.000 | 0.973 | 0.081 |

Confusion counts:

| Variant | Genuine: fake / real / uncertain | Manipulated: fake / real / uncertain |
|---|---|---|
| E1 | 3 / 68 / 3 | 149 / 72 / 3 |
| E2 | 3 / 68 / 3 | 150 / 71 / 3 |
| E3 | 6 / 65 / 3 | 222 / 2 / 0 |

## Reading these numbers

- **Multimodal evidence helps here, for a clear reason.** A face-only system cannot see a synthetic voice over a
  genuine face: it flags 1% of those clips and calls most of them real. Adding the voice analysis flags 97%. How
  much of that is the dataset's silence trait rather than synthetic speech is not known (see the voice section).
- **It has a cost.** Genuine clips wrongly flagged rose from 4% to 8% (3 to 6 of 74). The intervals overlap.
  Thresholds were set so that at most 1 of the 75 genuine validation clips per analysis is flagged, which bounds
  the combined validation rate at 3 of 75 (4%). The 8% on test is the gap between validation and test.
- **The temporal model adds almost nothing** over the frame model on this data (one more clip detected).
- **Thresholds are very aggressive**, because validation separation is nearly perfect. In raw model scores a
  clip is flagged from about 0.085 (face frames), 0.002 (face over time) and 0.524 (voice). The "clear" and
  "flag" thresholds coincide, so no single analysis can come out inconclusive. One analysis is enough for
  `LIKELY_FAKE`. **This calibration was validated on FakeAVCeleb-style clips only.** Outside them only the small
  check below has been run.
- The retrained voice model kept its last training epoch (no early stopping). The release choice among candidates
  used validation and the stress set below, never the test split.
- Fake clips may borrow a donor identity from another split; splits are disjoint by target identity only.
- E5 (cross-modal comparison) never votes, so it cannot change these numbers.

## Lip-sync (E4)

Pretrained Wav2Lip SyncNet, measured on its own label (any manipulation against genuine), higher sync confidence
meaning more likely genuine. 500 of the 598 validation and test clips could be scored.

| Split | AUC, all scored clips | AUC, clips passing the input-quality gate |
|---|---|---|
| Validation | 0.748 (n = 250) | 0.745 (n = 246) |
| Test | 0.772 (n = 250) | 0.767 (n = 248) |

By category against genuine clips (validation and test pooled, descriptive only):

| Fake video, fake audio | Fake video, real audio | Real video, fake audio |
|---|---|---|
| 0.797 (n = 118) | 0.680 (n = 129) | 0.804 (n = 126) |

The plan fixed a bar of 0.75 validation AUC for an analysis to vote. Lip-sync misses it narrowly (0.745), so it
is shown but does not vote, and E4 equals E3. The bar was not moved after seeing the number. It is a weak
signal here, and with the voice analysis already missing only 2 of 224 manipulated test clips there was little
left for it to add.

The quality gate originally required 40 speech windows, which no short clip can reach. It was lowered to 10
before any lip-sync accuracy had been computed.

Fine-tuning this model on the same dataset (separate earlier run) never beat the pretrained weights, and training
a SyncNet from scratch stayed at chance (validation AUC about 0.50).

## Local check with the deployed weights

Five demo clips from a team member's repository, run on the Windows machine with the retrained face weights
(hashes matching `configs/calibration.yaml`). This shows the installed system behaves as expected. It is **not**
an accuracy measurement: the sample is tiny, and the FakeAVCeleb-style clips may have been in the training split.

| Clip | Kind (from its name) | Verdict |
|---|---|---|
| `id01051_00322` | no manipulation marker | `LIKELY_REAL` |
| `id01210_00283` | no manipulation marker | `LIKELY_REAL` |
| `id00842_..._wavtolip` | lip-synced fake | `LIKELY_FAKE` (face and voice) |
| `id06807_..._wavtolip` | lip-synced fake | `LIKELY_FAKE` (face and voice) |
| `585_599` | FaceForensics++-style face swap, 1280x720, no audio | `LIKELY_FAKE` (face) |

The last clip is the only one of these five from outside FakeAVCeleb, and it is manipulated. Re-run on 2026-12-05
with the retrained voice model: all five verdicts unchanged.

## False-alarm check on outside footage

Nine 20-second clips cut from three public talking-to-camera videos by a single creator (1280x720, about 60 fps,
edited vlogs). They are taken to be genuine; this was not independently verified. The face analyses read the
first 10 seconds of each clip.

| Verdict | Clips |
|---|---|
| `LIKELY_REAL` | 8 |
| `UNCERTAIN` (a second face was prominent, so the video cannot be called real) | 1 |
| `LIKELY_FAKE` | 0 |

| Clip score (raw) | Range over the nine clips | Flags from about |
|---|---|---|
| Face frames, mean | 0.0002 to 0.037 | 0.085 |
| Face over time | 0.0005 to 0.0006 | 0.002 |
| Voice, retrained | 0.10 to 0.26 | 0.524 |

- Re-run on 2026-12-05 with the retrained voice model: verdicts unchanged. Its scores on these genuine clips are
  higher than the earlier model's (which gave 0.003 to 0.079 against a flag level of 0.24), up to half the new
  flag level. These nine clips were also part of the stress set used to choose the voice model.
- No false alarm in nine clips is encouraging, not a rate. Even nine independent clips would leave a 95% upper
  bound near 30%, and these share one creator and recording style.
- Single frames or audio segments did cross the clip-level thresholds in some genuine clips (for example one
  frame scored 0.89). The report now says that a single flag does not decide the assessment.
- This check found a fault: the zero-padded final audio chunk scored 0.71 to 0.99 on all nine clips and could be
  shown as a flagged segment. It never counted toward the clip score. It is no longer flagged.
- No manipulated footage in this style was tested, so nothing here measures how many such fakes would be caught.

## Voice: the earlier model reacted to silence, not to synthetic speech

A genuine personal recording was judged `LIKELY_FAKE`, raised by the voice analysis alone; both face analyses
found nothing. Its audio has near-silent, noise-gated pauses. Experiments with that earlier voice model:

| Experiment (clip score; flags from about 0.24) | Result |
|---|---|
| Genuine clip with its quietest 15% set to exact silence | 0.004 to 0.999 |
| Pure digital silence | 1.0 |
| Synthetic-voice demo with faint hiss added (signal-to-noise 30 dB) | 1.000 to 0.094 |
| 11 genuine clips as recorded | 0 flagged |
| the same, noise-gated | 4 flagged |
| the same, denoised | 5 flagged |
| the same, low-passed at 4 kHz | 10 flagged |
| the same, quietest 15% silenced | 11 flagged |

The model learned that FakeAVCeleb's synthetic voices have digitally silent gaps and its genuine ones have
background noise. **The earlier model's voice test AUC of 0.998, and the gain from adding voice with it, were
inflated by this shortcut by an unknown amount.** Recordings that used noise suppression or editing were at risk
of a false `LIKELY_FAKE`.

The speakers of the four demo clips used in earlier local checks are in the training split, so those checks are
weaker evidence than a held-out test.

### Fix attempts and release

An advisor review and a three-member model council fixed the acceptance checks in advance: the private recording
must not be flagged; genuine clips must survive the processing above; synthetic voices must stay flagged;
validation AUC at least 0.75; test scored once.

| Candidate | Outcome |
|---|---|
| A. Add a faint noise floor, keep the model | Rejected: at no level could any threshold separate genuine from synthetic |
| D. Retrain with the same augmentation on genuine and synthetic speech | Trained on Google Colab after five cancelled Kaggle attempts. Rejected: one genuine stress case flagged (below) |
| D′. D with quiet stretches removed before scoring | Rejected: synthetic voices mostly stopped being flagged (below) |

#### Candidate D results

Validation AUC 0.9968 (300 clips); validation clips flagged by voice: fake-fake 75/75, real video with fake
audio 72/75, fake video with real audio 1/75, genuine 1/75. Raw flag threshold 0.524.

| Check | Earlier model | Candidate D |
|---|---|---|
| Genuine stress set (11 clips, 5 conditions) correct | 25 of 55 | 54 of 55 |
| Synthetic-voice demos still flagged (2 clips, 5 conditions) | 10 of 10 | 10 of 10 |
| Processing never used in training or selection (AAC, MP3, Opus, echo, 8 kHz, denoise) | not run | genuine 66 of 66, synthetic 12 of 12 |
| Private recording | 0.680, flagged | 0.518, not flagged |

- **Failure:** one genuine demo clip scores 0.929 when noise-gated. The gate level used sits close to that clip's
  own loudness, so it cuts into the speech, but it is still a failure of the check as fixed.
- **The private recording passes only by 0.006.** Its score is about twice that of the highest genuine reference
  clip, 43 of its 96 chunks exceed the threshold, and it reads as clean only because the "clear" and "flag"
  thresholds coincide.
- Both genuine FakeAVCeleb demo clips are identical files in the training split, and the speakers of the two
  synthetic demos are in it too. The outside-footage evidence is the nine vlog clips (genuine only).
- Candidate D's test-split numbers were not read until it was chosen for release (below).

#### Candidate D′, fixed before running

Same data, augmentation, epochs and seed as D. Voice activity: 25 ms frames at or above -45 dBFS are kept, no
hangover. Order in training mirrors inference: augment the clip, remove quiet frames, take 3 s, then fix level
and noise floor. At inference, a clip with less than 3 s left gives voice "unavailable"; chunk times are reported
in source-video time. If D′ also fails, the fallback is a rule that stops the voice from voting on audio with
digital silence or an unusually low floor (bounds from genuine validation clips), wrapped around model D.

#### Candidate D′ results

Validation AUC 0.9816 on 259 clips (41 left with under 3 s of audio); raw flag threshold 0.578. Genuine stress
set 55 of 55 correct. **Failed:** synthetic demos flagged in only 5 of 10 cases (the rest scored low or the voice
was unavailable), and the private recording scored 0.704, flagged. Removing quiet stretches was reverted.

#### Fallback rule C on model D, fixed before measuring its limits

- The voice analysis is shown but does not vote when a clip's share of exactly-zero samples is above the 99th
  percentile of genuine (real video, real audio) validation clips, or the 5th percentile of its 25 ms frame levels
  is below their 1st percentile (`colab/voice_floor_stats.py`). Model D and its calibration are unchanged.
- Reading of the checks, decided beforehand: a non-voting voice on a genuine clip counts as not flagged; on a
  synthetic clip it counts as a **miss** by the voice, and is reported as such. The synthetic-voice check can
  therefore fail through the rule itself, wherever processing creates digital silence.
- No limit is widened afterwards, and there is no further candidate.

#### Fallback C limits and who falls outside them

From the 75 genuine validation clips: exact-zero share above 0.0097, or quiet-frame level below -62.3 dBFS.
Recorded before the stress set or the private recording was run against them. Clips on which the voice would not vote:

| Category | Validation | Test |
|---|---|---|
| Genuine video, genuine voice | 2/75 | 4/74 |
| Fake video, genuine voice | 9/75 | 3/74 |
| Genuine video, synthetic voice | 68/75 | 69/75 |
| Fake video, synthetic voice | 53/75 | 54/75 |

The rule therefore removes the voice vote from most synthetic-voice clips in this dataset.

#### Fallback C results

| Check | Result |
|---|---|
| Genuine stress set (55 cases) | Passed: none flagged. The voice did not vote in 6 of 11 noise-gated and all 11 quietest-zeroed cases |
| Synthetic-voice demos (10 cases) | **Failed: 0 flagged.** The rule silences the voice on both demos under every processing |
| Private recording | Not flagged, only because the voice does not vote; the full system answers UNCERTAIN |
| Validation AUC of model D | 0.9968 |

Full system with the rule: both synthetic demos and one face-swap clip are still LIKELY_FAKE on the face alone;
two genuine clips checked are LIKELY_REAL. The test split has not been scored.

**No candidate passed all the checks, and there is no further candidate.**

#### Release decision (2026-12-05)

The project owner chose to release **model D without the rule**, knowing that it does not pass the genuine stress
check: 1 of 55 cases is flagged. That is an accepted exception, not a pass. The rule's code was removed.

Test split, scored once for model D: voice flagged fake-fake 71/75, real video with fake audio 73/75, fake video
with real audio 1/74, genuine 3/74. Full-system figures are in the tables above.

- The voice figures are probably still flattering. 69 of 75 and 54 of 75 synthetic-voice test clips fall outside
  the genuine limits measured for the rule, against 4 of 74 genuine ones, so this dataset cannot separate
  recognising synthetic speech from recognising its silence.
- The private recording is judged `LIKELY_REAL` by a narrow margin (0.518 against 0.524). A re-encoded copy could
  fall on the other side.

## Run history

| Notebook version | Outcome |
|---|---|
| 1 | Cancelled by Kaggle (exit 137) after retraining |
| 2 | Succeeded; face results valid. Voice and lip-sync failed on every clip (WAV header bug, since fixed) |
| 3, 7, 8 | Cancelled by Kaggle (exit 137). Version 7 logged no memory growth (about 30 GB free shortly before); the cause is unknown |
| 4, 5, 6 | Stopped while waiting in the GPU queue |
| 9 | Voice stage completed (source of the E1 to E3 tables), then cancelled during lip-sync |
| 10 | Stopped while waiting in the GPU queue |
| 11 | Succeeded on CPU; source of the lip-sync numbers |

The test split was scored more than once because of these failures. No threshold, model or rule was chosen from
test results: calibration and the retrain decision use validation only.
