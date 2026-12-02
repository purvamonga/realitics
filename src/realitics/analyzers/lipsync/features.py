"""Input preparation that reproduces the SyncNet fine-tuning notebook exactly."""
from __future__ import annotations

import numpy as np

from ...faces.geometry import Resizer
from .config import LipSyncConfig

SR, N_FFT, HOP, WIN_LEN, N_MELS, FMIN, FMAX = 16000, 800, 200, 800, 80, 55, 7600   # Wav2Lip hparams
MEL_PER_S = 80.0                                                                    # as in the notebook


def melspec(wav: np.ndarray) -> np.ndarray:
    """Wav2Lip mel spectrogram, (T, 80) float16, identical to the notebook's `melspec`."""
    import librosa
    from scipy import signal
    wav = signal.lfilter([1, -0.97], [1], wav)
    S = np.abs(librosa.stft(wav, n_fft=N_FFT, hop_length=HOP, win_length=WIN_LEN))
    M = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX) @ S
    M = 20 * np.log10(np.maximum(1e-5, M)) - 20
    return np.clip((M + 100) / 100 * 8 - 4, -4, 4).T.astype(np.float16)


def mel_idx(frame: int, fps: float) -> int:
    return int(MEL_PER_S * frame / fps)


def sync_input_frame(clip: np.ndarray, cfg: LipSyncConfig, resize: Resizer) -> np.ndarray:
    """Face clip frame -> central crop -> 96x96 -> lower half. BGR kept. Returns (48, 96, 3)."""
    h, w = clip.shape[:2]
    ch, cw = int(h * cfg.crop_fraction), int(w * cfg.crop_fraction)
    y, x = (h - ch) // 2, (w - cw) // 2
    return resize(clip[y:y + ch, x:x + cw], cfg.face_size)[cfg.face_size // 2:]


def stack_video(frames: list[np.ndarray]) -> np.ndarray:
    """5 frames (48,96,3) -> (15,48,96) uint8, frame-major then BGR channels (as in the notebook)."""
    v = np.stack(frames)                                   # (5, 48, 96, 3)
    return np.ascontiguousarray(v.transpose(0, 3, 1, 2).reshape(len(frames) * 3, *v.shape[1:3]))


def mel_window(mel: np.ndarray, start: int, cfg: LipSyncConfig) -> np.ndarray:
    """(1, 80, 16) float32 window starting at mel step `start`."""
    return np.asarray(mel[start:start + cfg.mel_steps]).astype(np.float32).T[None]


def plan_windows(n_frames: int, fps: float, n_mel: int, cfg: LipSyncConfig) -> list[int]:
    """Start frames whose +-max_offset scan fits inside both the video and the mel spectrogram."""
    mo, w = cfg.max_offset, cfg.win_frames
    ok = [i for i in range(mo, n_frames - w - mo + 1) if mel_idx(i + mo, fps) + cfg.mel_steps <= n_mel]
    stride = max(1, round(cfg.window_stride_s * fps))
    starts = ok[::stride]
    if len(starts) > cfg.max_windows:
        m = cfg.max_windows
        starts = [starts[round(i * (len(starts) - 1) / (m - 1))] for i in range(m)] if m > 1 else starts[:1]
        starts = list(dict.fromkeys(starts))
    return starts
