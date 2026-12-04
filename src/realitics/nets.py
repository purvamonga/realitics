"""Network definitions and model-defining preprocessing.

Single source of truth for inference (analyzers/) and evaluation on Kaggle (kaggle/), so the two cannot
drift. The values here are copied from the training notebooks; changing one requires retraining.
Needs torch; the audio functions also need torchaudio, the visual ones timm.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

# visual (Xception41 fine-tune + BiLSTM notebook)
FRAME_INTERVAL, MAX_FRAMES = 20, 30
MTCNN_KWARGS = dict(image_size=160, margin=20, keep_all=False, post_process=True)
XCEPTION_SIZE, FEATURE_DIM = 299, 2048
# audio (AudioCNN v3 notebook)
SAMPLE_RATE, CHUNK_S = 16000, 3
MEL_KWARGS = dict(sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=128, f_min=20, f_max=8000)


class DeepfakeXception(nn.Module):
    def __init__(self, pretrained: bool = False):
        super().__init__()
        import timm
        self.backbone = timm.create_model("xception41", pretrained=pretrained, num_classes=0)
        self.classifier = nn.Linear(self.backbone.num_features, 1)

    def forward(self, x):
        """(frame logits, 2048-d features)"""
        f = self.backbone(x)
        return self.classifier(f).squeeze(1), f


class DeepfakeBiLSTM(nn.Module):
    def __init__(self, input_size: int = FEATURE_DIM, hidden_size: int = 256, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, 1)

    def forward(self, x, lengths):
        _, (h, _) = self.lstm(pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False))
        return self.classifier(self.dropout(torch.cat([h[-2], h[-1]], dim=1))).squeeze(1)


class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c = [], 1
        for out in (16, 32, 64):
            layers += [nn.Conv2d(c, out, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            c = out
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((1, 1)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


def xception_input(faces: torch.Tensor) -> torch.Tensor:
    """MTCNN crops (N,3,160,160) in about [-1,1] -> Xception input. The notebook maps to [0,1], resizes,
    then normalises with mean=std=0.5, which is a plain bilinear resize of the MTCNN output."""
    x = F.interpolate((faces.float() + 1) / 2, size=(XCEPTION_SIZE, XCEPTION_SIZE), mode="bilinear", align_corners=False)
    return (x - 0.5) / 0.5


@torch.inference_mode()
def visual_scores(faces: torch.Tensor, xception: nn.Module, bilstm: nn.Module, batch: int = 8):
    """faces (T,3,160,160) in time order -> (per-frame fake scores list, sequence fake score)."""
    device = next(xception.parameters()).device
    faces = faces[:MAX_FRAMES]
    logits, feats = [], []
    for a in range(0, len(faces), batch):
        lo, f = xception(xception_input(faces[a:a + batch].to(device)))
        logits.append(lo)
        feats.append(f)
    frame = torch.sigmoid(torch.cat(logits)).cpu().tolist()
    seq = torch.cat(feats)[None]
    return frame, float(torch.sigmoid(bilstm(seq, torch.tensor([seq.shape[1]])))[0])


def audio_chunks(wave: np.ndarray):
    """Mono 16 kHz float waveform -> (list of (t_start, t_end, padded), tensor (N,1,128,T))."""
    import torchaudio
    mel, db = torchaudio.transforms.MelSpectrogram(**MEL_KWARGS), torchaudio.transforms.AmplitudeToDB()
    w, n = torch.from_numpy(np.array(wave, dtype=np.float32))[None], CHUNK_S * SAMPLE_RATE
    spans, mels = [], []
    for start in range(0, w.shape[1], n):
        chunk = w[:, start:start + n]
        real = chunk.shape[1]
        m = db(mel(F.pad(chunk, (0, n - real))))
        mels.append((m - m.mean()) / (m.std() + 1e-6))
        spans.append((start / SAMPLE_RATE, (start + real) / SAMPLE_RATE, real < n))
    return spans, torch.stack(mels) if mels else torch.empty(0)


@torch.inference_mode()
def audio_scores(wave: np.ndarray, model: nn.Module):
    """-> (list of (t_start, t_end, padded, fake score), clip score = mean of full chunks, else of all)."""
    spans, x = audio_chunks(wave)
    if not spans:
        return [], None
    p = torch.softmax(model(x.to(next(model.parameters()).device)), dim=1)[:, 1].cpu().tolist()
    rows = [(*s, v) for s, v in zip(spans, p)]
    full = [r[3] for r in rows if not r[2]] or p
    return rows, float(np.mean(full))


def load_state(model: nn.Module, path, device: str = "cpu") -> nn.Module:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()
