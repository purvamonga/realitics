"""ffprobe wrapper. The runner is injectable so parsing is testable without ffprobe."""
from __future__ import annotations

import json
import subprocess
from typing import Callable, Optional

from ..errors import CorruptMediaError, ToolMissingError, UnsupportedFormatError

Runner = Callable[[list[str], float], tuple[int, str, str]]


def run_subprocess(cmd: list[str], timeout: float) -> tuple[int, str, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)   # no shell
    return p.returncode, p.stdout, p.stderr


def _ratio(s: Optional[str]) -> Optional[float]:
    if not s or "/" not in s:
        return None
    n, d = s.split("/", 1)
    try:
        n, d = float(n), float(d)
    except ValueError:
        return None
    return n / d if d else None


def _float(x) -> Optional[float]:
    try:
        v = float(x)
        return v if v == v and v > 0 else None
    except (TypeError, ValueError):
        return None


def probe(path: str, ffprobe_bin: str = "ffprobe", timeout: float = 30,
          runner: Runner = run_subprocess) -> dict:
    """Return the facts needed for MediaInfo (without sha256/path), or raise a RealiticsError."""
    cmd = [ffprobe_bin, "-v", "error", "-protocol_whitelist", "file",      # local files only
           "-print_format", "json", "-show_format", "-show_streams", "-i", path]
    try:
        rc, out, err = runner(cmd, timeout)
    except FileNotFoundError as ex:
        raise ToolMissingError(f"{ffprobe_bin} not found; install ffmpeg") from ex
    except subprocess.TimeoutExpired as ex:
        raise CorruptMediaError("ffprobe timed out; file may be corrupt") from ex
    if rc != 0:
        raise CorruptMediaError(f"ffprobe could not read the file: {err.strip()[:200]}")
    try:
        info = json.loads(out)
    except json.JSONDecodeError as ex:
        raise CorruptMediaError("ffprobe returned unreadable output") from ex

    streams = info.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")]       # skip cover art
    audios = [s for s in streams if s.get("codec_type") == "audio"]
    if not videos:
        raise UnsupportedFormatError("no video stream found")
    v = videos[0]

    fmt = info.get("format", {})
    duration = _float(fmt.get("duration")) or _float(v.get("duration"))
    if duration is None:
        raise CorruptMediaError("cannot determine duration")
    fps = _ratio(v.get("avg_frame_rate")) or _ratio(v.get("r_frame_rate"))
    n_frames = int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else (
        round(duration * fps) if fps else None)
    return dict(duration_s=duration, fps=fps, width=v.get("width"), height=v.get("height"),
                video_codec=v.get("codec_name"), audio_codec=audios[0].get("codec_name") if audios else None,
                has_audio=bool(audios), n_frames=n_frames)
