"""Turn the training-notebook exports into clean state_dict files under models/.

    python scripts/prepare_models.py <folder holding the exported .pt.zip / audio export zip>

Loads with weights_only=True. The Xception export stores its validation AUC as a numpy scalar, so those
three numpy types are explicitly allow-listed instead of disabling the safe loader.
"""
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

SAFE = [np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
try:  # pickles written by numpy 2.x name the module numpy._core
    SAFE.append((np._core.multiarray.scalar, "numpy._core.multiarray.scalar"))
except AttributeError:
    pass


def load(src):
    with torch.serialization.safe_globals(SAFE):
        return torch.load(src, map_location="cpu", weights_only=True)


def main(src_dir: str) -> None:
    src, out = Path(src_dir), Path(__file__).resolve().parents[1] / "models"
    audio_zip = zipfile.ZipFile(src / "realitics_audio_cnn_v3_export_model.zip")
    found = {
        "xception_ft.pt": load(src / "best_xception_deepfake_new.pt.zip")["model_state_dict"],
        "bilstm.pt": load(src / "best_bilstm_new.pt.zip"),
        "audio_cnn.pt": load(io.BytesIO(audio_zip.read("realitics_audio_cnn_v3.pth")))["model_state_dict"],
    }
    for name, state in found.items():
        torch.save(state, out / name)
        digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
        print(f"{name:16s} tensors={len(state):4d} params={sum(v.numel() for v in state.values()):>10d} sha256={digest}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "..")
