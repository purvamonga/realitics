"""Audio extraction (ffmpeg), WAV inspection, segmentation."""
from __future__ import annotations

import os
import struct
import subprocess

from ..errors import CorruptMediaError, ToolMissingError
from ..ingest.probe import Runner, run_subprocess
from .types import AudioConfig, AudioSegment


def extract_audio(video_path: str, out_wav: str, cfg: AudioConfig, ffmpeg_bin: str = "ffmpeg",
                  timeout: float = 300, runner: Runner = run_subprocess) -> None:
    """Decode the audio track to mono float32 WAV at the configured rate (same decode as the notebook)."""
    cmd = [ffmpeg_bin, "-v", "error", "-y", "-protocol_whitelist", "file", "-i", video_path, "-vn",
           "-ac", str(cfg.channels), "-ar", str(cfg.sample_rate), "-c:a", "pcm_f32le", out_wav]
    try:
        rc, _, err = runner(cmd, timeout)
    except FileNotFoundError as ex:
        raise ToolMissingError(f"{ffmpeg_bin} not found; install ffmpeg") from ex
    except subprocess.TimeoutExpired as ex:
        raise CorruptMediaError("audio extraction timed out") from ex
    if rc != 0 or not os.path.isfile(out_wav):
        raise CorruptMediaError(f"audio extraction failed: {err.strip()[:200]}")


def wav_info(path: str) -> dict:
    """Read a RIFF/WAVE header (PCM or float) without extra dependencies."""
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise CorruptMediaError("extracted audio is not a valid WAV file")
        fmt, data_bytes = None, None
        while True:
            h = f.read(8)
            if len(h) < 8:
                break
            cid, size = h[:4], struct.unpack("<I", h[4:])[0]
            if cid == b"fmt ":
                tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", f.read(16))
                extra = f.read(size - 16)
                if tag == 0xFFFE and len(extra) >= 10:       # WAVE_FORMAT_EXTENSIBLE (ffmpeg 4/6 for float32):
                    tag = struct.unpack("<H", extra[8:10])[0]   # the real format leads the SubFormat GUID
                fmt = (tag, ch, sr, bits)
            elif cid == b"data":
                remaining = os.path.getsize(path) - f.tell()
                data_bytes = min(size, remaining)            # tolerate streaming headers
                break
            else:
                f.seek(size + (size & 1), 1)
    if fmt is None or data_bytes is None:
        raise CorruptMediaError("WAV file is missing its format or data chunk")
    tag, ch, sr, bits = fmt
    frame_bytes = ch * bits // 8
    return dict(sample_rate=sr, channels=ch, bits=bits, format_tag=tag,
                duration_s=data_bytes / frame_bytes / sr if frame_bytes and sr else 0.0)


def segment_audio(duration_s: float, cfg: AudioConfig) -> list[AudioSegment]:
    """Fixed-length windows with timestamps. A short trailing remainder is kept (flagged partial)
    only if it is at least min_last_segment_s long."""
    out: list[AudioSegment] = []
    i = 0
    while True:
        start = i * cfg.segment_hop_s
        if start >= duration_s:
            break
        end = min(start + cfg.segment_length_s, duration_s)
        partial = (end - start) < cfg.segment_length_s - 1e-9
        if not partial or (end - start) >= cfg.min_last_segment_s:
            out.append(AudioSegment(index=len(out), t_start=start, t_end=end, partial=partial))
        if end >= duration_s:
            break
        i += 1
    return out


def read_wav_f32(path: str):
    """Read a mono float32 WAV (as written by extract_audio) into a numpy array."""
    import numpy as np
    info = wav_info(path)
    if info["format_tag"] != 3 or info["bits"] != 32:
        raise CorruptMediaError("expected a float32 WAV")
    with open(path, "rb") as f:
        f.seek(12)
        while True:
            h = f.read(8)
            if len(h) < 8:
                raise CorruptMediaError("WAV has no data chunk")
            cid, size = h[:4], struct.unpack("<I", h[4:])[0]
            if cid == b"data":
                n = min(size, os.path.getsize(path) - f.tell()) // 4
                return np.frombuffer(f.read(n * 4), dtype="<f4")
            f.seek(size + (size & 1), 1)
