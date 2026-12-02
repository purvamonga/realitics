"""Stage 2: turn a validated video into analyzable inputs. Never raises; returns PreprocessResult."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from ..errors import FrameTimingError, RealiticsError
from ..ingest.probe import Runner, run_subprocess
from ..ingest.types import IngestResult
from .audio import extract_audio, segment_audio, wav_info
from .frames import sample_frames
from .types import PreparedMedia, PreprocessConfig, PreprocessResult


def load_config(path: str | Path = "configs/preprocess.yaml") -> PreprocessConfig:
    return PreprocessConfig(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def prepare(ing: IngestResult, work_root: str, cfg: PreprocessConfig,
            runner: Runner = run_subprocess) -> PreprocessResult:
    if not ing.ok or ing.media is None:
        return PreprocessResult(ok=False, error_code=ing.error_code or "ingest_failed",
                                error_message=ing.error_message or "ingestion failed")
    try:
        return _prepare(ing, work_root, cfg, runner)
    except RealiticsError as ex:
        return PreprocessResult(ok=False, error_code=ex.code, error_message=str(ex), warnings=list(ing.warnings))


def _prepare(ing: IngestResult, work_root: str, cfg: PreprocessConfig, runner: Runner) -> PreprocessResult:
    m = ing.media
    warnings = list(ing.warnings)
    if not m.fps:
        raise FrameTimingError("frame rate unknown: evidence cannot be timestamped")
    frames = sample_frames(m.n_frames, m.fps, cfg.frames)
    if not frames:
        raise FrameTimingError("no frames could be scheduled for analysis")

    work_dir = os.path.join(work_root, m.sha256[:16])          # one folder per content hash (cache key)
    os.makedirs(work_dir, exist_ok=True)

    audio_path = audio_sr = audio_dur = None
    segments = []
    if m.has_audio:
        wav = os.path.join(work_dir, "audio.wav")
        if not (os.path.isfile(wav) and os.path.getsize(wav) > 44):     # reuse a previous extraction
            extract_audio(m.path, wav, cfg.audio, cfg.ffmpeg_bin, cfg.ffmpeg_timeout_s, runner)
        info = wav_info(wav)
        if info["sample_rate"] != cfg.audio.sample_rate or info["channels"] != cfg.audio.channels:
            raise RealiticsError(f"extracted audio is {info['sample_rate']} Hz / {info['channels']} ch, "
                                 f"expected {cfg.audio.sample_rate} Hz / {cfg.audio.channels} ch")
        if info["duration_s"] < 0.1:
            warnings.append("audio stream is empty: audio analyses will be unavailable")
        else:
            audio_path, audio_sr, audio_dur = wav, info["sample_rate"], info["duration_s"]
            segments = segment_audio(audio_dur, cfg.audio)
            if abs(audio_dur - m.duration_s) > cfg.audio.av_duration_tolerance_s:
                warnings.append(f"audio ({audio_dur:.2f}s) and video ({m.duration_s:.2f}s) durations differ: "
                                "sync results may be unreliable")
            if not segments:
                warnings.append("audio too short to form any analysis segment")
    prepared = PreparedMedia(media=m, work_dir=work_dir, audio_path=audio_path, audio_sample_rate=audio_sr,
                             audio_duration_s=audio_dur, sampled_frames=frames, audio_segments=segments)
    return PreprocessResult(ok=True, prepared=prepared, warnings=warnings)
