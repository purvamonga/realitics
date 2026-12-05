"""Network definitions and model-defining preprocessing.

Single source of truth for inference (analyzers/) and evaluation on Kaggle (kaggle/), so the two cannot
drift. The values here are copied from the training notebooks; changing one requires retraining.
Needs torch; the audio functions also need torchaudio, the visual ones timm.
"""
from __future__ import annotations

import zlib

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
# Without these three, the model learned digital silence instead of synthetic speech (docs/results.md).
AUDIO_RMS, AUDIO_FLOOR_DB, AUDIO_TOP_DB = 0.1, 60, 80
VAD_DBFS, VAD_FRAME = -45.0, 400          # 25 ms frames quieter than this are not analyzed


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


def speech_only(wave: np.ndarray):
    """Drop quiet 25 ms frames. -> (remaining samples, their positions in the original)."""
    w = np.asarray(wave, dtype=np.float32)
    frames = w[:len(w) // VAD_FRAME * VAD_FRAME].reshape(-1, VAD_FRAME)
    keep = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1)) >= 10 ** (VAD_DBFS / 20)
    index = (np.flatnonzero(keep)[:, None] * VAD_FRAME + np.arange(VAD_FRAME)).ravel()
    return w[index], index


def condition_chunk(chunk: np.ndarray, real: int) -> np.ndarray:
    """One zero-padded 3 s chunk whose first `real` samples are audio -> a fixed level (-20 dBFS) with a faint
    noise floor 60 dB below it. Loudness, exact digital zeros and padding then carry no information.
    The noise is seeded from the content, so the same audio always gives the same input."""
    x = np.array(chunk, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x[:real] ** 2))) if real else 0.0
    if rms > 1e-6:
        x *= AUDIO_RMS / rms
    seed = zlib.crc32(np.asarray(chunk, dtype=np.float32).tobytes())
    x += np.random.default_rng(seed).normal(0.0, AUDIO_RMS / 10 ** (AUDIO_FLOOR_DB / 20), len(x))
    return x.astype(np.float32)


def log_mel(chunks: torch.Tensor) -> torch.Tensor:
    """Conditioned chunks (N, samples) -> model input (N,1,128,T), each z-scored."""
    import torchaudio
    mel = torchaudio.transforms.MelSpectrogram(**MEL_KWARGS)
    m = torchaudio.transforms.AmplitudeToDB(top_db=AUDIO_TOP_DB)(mel(chunks[:, None]))     # clamp is per chunk
    return (m - m.mean(dim=(1, 2, 3), keepdim=True)) / (m.std(dim=(1, 2, 3), keepdim=True) + 1e-6)


def audio_chunks(wave: np.ndarray):
    """Mono 16 kHz float waveform -> (list of (t_start, t_end, padded), tensor (N,1,128,T)). Quiet frames are
    removed first; times are positions in the original audio. Less than one chunk left: nothing to analyze."""
    n = CHUNK_S * SAMPLE_RATE
    speech, index = speech_only(wave)
    spans, chunks = [], []
    for start in range(0, len(speech) if len(speech) >= n else 0, n):
        piece = speech[start:start + n]
        real = len(piece)
        chunks.append(condition_chunk(np.pad(piece, (0, n - real)), real))
        spans.append((index[start] / SAMPLE_RATE, (index[start + real - 1] + 1) / SAMPLE_RATE, real < n))
    return spans, log_mel(torch.from_numpy(np.stack(chunks))) if chunks else torch.empty(0)


@torch.inference_mode()
def audio_scores(wave: np.ndarray, model: nn.Module):
    """-> (list of (t_start, t_end, padded, fake score), clip score = mean of full chunks, else of all)."""
    spans, x = audio_chunks(wave)
    if not spans:
        return [], None
    p = torch.softmax(model(x.to(next(model.parameters()).device)), dim=1)[:, 1].cpu().tolist()
    rows = [(float(a), float(b), pad, v) for (a, b, pad), v in zip(spans, p)]
    full = [r[3] for r in rows if not r[2]] or p
    return rows, float(np.mean(full))


def load_state(model: nn.Module, path, device: str = "cpu") -> nn.Module:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()
