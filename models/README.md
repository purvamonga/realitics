# models/

Checkpoints are **not committed** (size; the SyncNet weights are derived from Wav2Lip, research / non-commercial use).
Expected files, kept locally or as a private Kaggle dataset:

| File | Role | Details |
|---|---|---|
| `best_bilstm.pt.zip` | temporal (to be confirmed) | `docs/guardrail.md` model registry |
| `realitics_audio_cnn_v1.pth.zip` | audio authenticity | settings stored in the file |
| `syncnet_finetuned_best.zip` | lip-sync | `docs/models/syncnet.md` |

These are torch files with a `.zip` name; `torch.load(path, weights_only=True)` reads them directly.
