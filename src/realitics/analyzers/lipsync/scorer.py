"""Sync scorers: (video windows, audio windows) -> cosine similarity. Swappable and testable."""
from __future__ import annotations

import os
import sys
from typing import Protocol

import numpy as np

from ...errors import ModelLoadError, ToolMissingError


class SyncScorer(Protocol):
    model_id: str

    def score(self, video: np.ndarray, mel: np.ndarray) -> np.ndarray:
        """video: (N,15,48,96) uint8; mel: (N,1,80,16) float32 -> (N,) cosine similarities."""


class SyncNetScorer:
    """The fine-tuned Wav2Lip SyncNet_color. Needs torch and a clone of the Wav2Lip repo (research use)."""
    model_id = "wav2lip-syncnet-finetuned"

    def __init__(self, checkpoint: str, wav2lip_repo: str, device: str = "auto", batch_size: int = 256):
        try:
            import torch
        except ImportError as ex:
            raise ToolMissingError("torch is required for the lip-sync model") from ex
        if not os.path.isfile(checkpoint):
            raise ModelLoadError(f"checkpoint not found: {checkpoint}")
        if not os.path.isfile(os.path.join(wav2lip_repo, "models", "syncnet.py")):
            raise ModelLoadError(f"Wav2Lip repo not found at {wav2lip_repo}; "
                                 "run: git clone --depth 1 https://github.com/Rudrabha/Wav2Lip.git <path>")
        sys.path.insert(0, wav2lip_repo)
        from models.syncnet import SyncNet_color                      # noqa: E402  (third-party, vendored by clone)
        self.torch = torch
        self.dev = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)    # never run code from the file
        sd = {k.replace("module.", "", 1): v for k, v in ck.get("state_dict", ck).items()}
        self.model = SyncNet_color()
        self.model.load_state_dict(sd)
        self.model.to(self.dev).eval()
        self.bs = batch_size

    def score(self, video: np.ndarray, mel: np.ndarray) -> np.ndarray:
        t, out = self.torch, []
        with t.no_grad():
            for i in range(0, len(video), self.bs):
                v = t.from_numpy(video[i:i + self.bs]).to(self.dev)
                a = t.from_numpy(mel[i:i + self.bs]).to(self.dev)
                with t.autocast(self.dev, dtype=t.float16, enabled=self.dev == "cuda"):
                    ae, ve = self.model(a, v.float() / 255.0)
                    out.append((ae * ve).sum(1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)
