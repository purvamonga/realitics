"""Stage 1: validate an input file and describe it. Never raises; returns IngestResult."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import yaml

from ..errors import (ClipTooShortError, FileTooLargeError, InputNotFoundError, RealiticsError,
                      UnsupportedFormatError)
from ..schemas import MediaInfo, Modality
from .probe import Runner, probe, run_subprocess
from .types import IngestConfig, IngestResult


def load_config(path: str | Path = "configs/ingest.yaml") -> IngestConfig:
    return IngestConfig(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest(path: str, cfg: IngestConfig, runner: Runner = run_subprocess) -> IngestResult:
    try:
        return _ingest(path, cfg, runner)
    except RealiticsError as ex:
        return IngestResult(ok=False, error_code=ex.code, error_message=str(ex))


def _ingest(path: str, cfg: IngestConfig, runner: Runner) -> IngestResult:
    path = os.path.abspath(path)                      # never starts with '-' (no option injection)
    if not os.path.isfile(path):
        raise InputNotFoundError("input file does not exist")
    ext = os.path.splitext(path)[1].lower()
    if ext not in cfg.allowed_extensions:
        raise UnsupportedFormatError(f"extension '{ext}' not allowed; allowed: {cfg.allowed_extensions}")
    size_mb = os.path.getsize(path) / (1 << 20)
    if size_mb > cfg.max_size_mb:
        raise FileTooLargeError(f"file is {size_mb:.1f} MB; limit is {cfg.max_size_mb} MB")

    facts = probe(path, cfg.ffprobe_bin, cfg.ffprobe_timeout_s, runner)   # content decides, not the extension
    if facts["duration_s"] < cfg.min_duration_s:
        raise ClipTooShortError(f"duration {facts['duration_s']:.2f}s is below {cfg.min_duration_s}s")
    if facts["duration_s"] > cfg.max_duration_s:
        raise FileTooLargeError(f"duration {facts['duration_s']:.0f}s exceeds {cfg.max_duration_s}s")
    w, h = facts["width"] or 0, facts["height"] or 0
    if w < cfg.min_width or h < cfg.min_height:
        raise UnsupportedFormatError(f"resolution {w}x{h} is below {cfg.min_width}x{cfg.min_height}")

    warnings: list[str] = []
    if facts["duration_s"] < cfg.warn_duration_s:
        warnings.append("short clip: temporal and sync results will be less reliable")
    if w < cfg.warn_width:
        warnings.append("low resolution: visual results will be less reliable")
    if not facts["fps"]:
        warnings.append("frame rate unknown: timestamps may be approximate")
    unavailable: dict[Modality, str] = {}
    if not facts["has_audio"]:
        reason = "no audio track"
        unavailable = {Modality.AUDIO: reason, Modality.LIPSYNC: reason, Modality.CROSSMODAL: reason}

    media = MediaInfo(path=path, sha256=_sha256(path), **facts)
    return IngestResult(ok=True, media=media, warnings=warnings, unavailable=unavailable)
