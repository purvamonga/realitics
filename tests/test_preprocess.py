import os
import struct

import pytest

from realitics.errors import ToolMissingError
from realitics.ingest.types import IngestResult
from realitics.preprocess import OpenCVFrameSource, load_config, prepare, sample_frames
from realitics.preprocess.audio import segment_audio, wav_info
from realitics.preprocess.types import AudioConfig, FrameSamplingConfig
from realitics.schemas import MediaInfo

CFG = load_config("configs/preprocess.yaml")


def fs(mode, value=1, max_frames=300):
    return FrameSamplingConfig(mode=mode, value=value, max_frames=max_frames)


# ---------- frame sampling ----------
def test_all_frames_keep_timestamps():
    f = sample_frames(100, 25.0, fs("all"))
    assert len(f) == 100 and f[50].index == 50 and f[50].t == pytest.approx(2.0)


def test_target_fps_spacing_and_bounds():
    f = sample_frames(300, 30.0, fs("target_fps", 5))          # 10 s clip at 30 fps, 5 per second
    assert len(f) == 50 and f[0].index == 0 and f[1].index == 6 and f[-1].index <= 299
    assert all(b.t > a.t for a, b in zip(f, f[1:]))


def test_every_nth_and_uniform_count():
    assert [x.index for x in sample_frames(10, 10, fs("every_nth", 3))] == [0, 3, 6, 9]
    u = sample_frames(101, 25, fs("uniform_count", 5))
    assert [x.index for x in u] == [0, 25, 50, 75, 100]
    assert [x.index for x in sample_frames(50, 25, fs("uniform_count", 1))] == [0]


def test_max_frames_cap_thins_evenly_and_keeps_ends():
    f = sample_frames(1000, 25, fs("all", max_frames=10))
    assert len(f) == 10 and f[0].index == 0 and f[-1].index == 999


def test_unknown_timing_gives_no_frames():
    assert sample_frames(None, 25, fs("all")) == [] and sample_frames(100, None, fs("all")) == []


# ---------- frame source ----------
class FakeCap:
    def __init__(self, n): self.i, self.n, self.released = 0, n, False
    def isOpened(self): return True
    def read(self):
        if self.i >= self.n: return False, None
        self.i += 1; return True, f"frame{self.i - 1}"
    def release(self): self.released = True


def test_frame_source_reads_only_requested_and_releases():
    cap = FakeCap(20)
    got = list(OpenCVFrameSource("x", lambda p: cap).read([5, 2, 9]))
    assert got == [(2, "frame2"), (5, "frame5"), (9, "frame9")] and cap.released and cap.i == 10


def test_frame_source_tolerates_short_video():
    got = list(OpenCVFrameSource("x", lambda p: FakeCap(4)).read([1, 3, 10]))
    assert [i for i, _ in got] == [1, 3]


def test_frame_source_reports_missing_opencv(monkeypatch):
    import builtins
    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda n, *a, **k: (_ for _ in ()).throw(ImportError()) if n == "cv2" else real(n, *a, **k))
    with pytest.raises(ToolMissingError):
        list(OpenCVFrameSource("x").read([0]))


# ---------- audio segmentation ----------
def ac(**kw): return AudioConfig(**{**dict(segment_length_s=3, segment_hop_s=3, min_last_segment_s=1), **kw})


def test_segments_exact_multiple():
    s = segment_audio(6.0, ac())
    assert [(x.t_start, x.t_end, x.partial) for x in s] == [(0, 3, False), (3, 6, False)]


def test_trailing_partial_kept_or_dropped():
    s = segment_audio(7.5, ac())
    assert s[-1].partial and (s[-1].t_start, s[-1].t_end) == (6, 7.5)
    assert len(segment_audio(6.5, ac())) == 2                  # 0.5 s remainder dropped


def test_short_clip_single_partial_segment_or_none():
    s = segment_audio(2.0, ac())
    assert len(s) == 1 and s[0].partial
    assert segment_audio(0.5, ac()) == []


def test_overlapping_hop():
    s = segment_audio(6.0, ac(segment_hop_s=1.5))
    assert s[0].t_start == 0 and s[1].t_start == 1.5 and s[-1].t_end == 6.0


# ---------- wav ----------
def write_wav(path, sr=16000, seconds=2.0, ch=1, tag=3, bits=32):
    n = int(sr * seconds) * ch * bits // 8
    hdr = b"RIFF" + struct.pack("<I", 36 + n) + b"WAVE" + b"fmt " + struct.pack("<IHHIIHH", 16, tag, ch, sr, sr * ch * bits // 8, ch * bits // 8, bits)
    with open(path, "wb") as f:
        f.write(hdr + b"data" + struct.pack("<I", n) + b"\x00" * n)


def test_wav_info_float32(tmp_path):
    p = tmp_path / "a.wav"; write_wav(p, seconds=2.5)
    i = wav_info(str(p))
    assert i["sample_rate"] == 16000 and i["channels"] == 1 and i["duration_s"] == pytest.approx(2.5)


def test_wav_info_rejects_garbage(tmp_path):
    p = tmp_path / "a.wav"; p.write_bytes(b"nope")
    with pytest.raises(Exception, match="not a valid WAV"):
        wav_info(str(p))


# ---------- prepare() ----------
def media(tmp_path, **kw):
    v = tmp_path / "v.mp4"; v.write_bytes(b"x")
    base = dict(path=str(v), sha256="ab" * 32, duration_s=10.0, fps=25.0, width=640, height=480,
                video_codec="h264", audio_codec="aac", has_audio=True, n_frames=250)
    return MediaInfo(**{**base, **kw})


def ffmpeg_ok(seconds=10.0, sr=16000):
    def run(cmd, timeout):
        write_wav(cmd[-1], sr=sr, seconds=seconds); return 0, "", ""
    return run


def test_prepare_happy_path(tmp_path):
    r = prepare(IngestResult(ok=True, media=media(tmp_path)), str(tmp_path / "w"), CFG, ffmpeg_ok())
    p = r.prepared
    assert r.ok and p.audio_path and os.path.isfile(p.audio_path) and p.audio_duration_s == pytest.approx(10)
    assert len(p.audio_segments) == 4 and p.audio_segments[-1].partial          # 3,3,3,1
    assert len(p.sampled_frames) == 50 and p.work_dir.endswith("ab" * 8)
    assert r.warnings == []


def test_prepare_no_audio_skips_ffmpeg(tmp_path):
    def boom(cmd, timeout): raise AssertionError("ffmpeg must not run")
    r = prepare(IngestResult(ok=True, media=media(tmp_path, has_audio=False, audio_codec=None)), str(tmp_path / "w"), CFG, boom)
    assert r.ok and r.prepared.audio_path is None and r.prepared.audio_segments == []


def test_prepare_propagates_ingest_failure(tmp_path):
    r = prepare(IngestResult(ok=False, error_code="corrupt_media", error_message="bad"), str(tmp_path), CFG)
    assert not r.ok and r.error_code == "corrupt_media"


def test_prepare_requires_frame_timing(tmp_path):
    r = prepare(IngestResult(ok=True, media=media(tmp_path, fps=None)), str(tmp_path / "w"), CFG, ffmpeg_ok())
    assert not r.ok and r.error_code == "frame_timing_unknown"


def test_prepare_ffmpeg_failure_is_structured(tmp_path):
    r = prepare(IngestResult(ok=True, media=media(tmp_path)), str(tmp_path / "w"), CFG, lambda c, t: (1, "", "boom"))
    assert not r.ok and r.error_code == "corrupt_media"


def test_prepare_ffmpeg_missing(tmp_path):
    def missing(c, t): raise FileNotFoundError()
    r = prepare(IngestResult(ok=True, media=media(tmp_path)), str(tmp_path / "w"), CFG, missing)
    assert not r.ok and r.error_code == "tool_missing"


def test_prepare_warns_on_av_duration_mismatch(tmp_path):
    r = prepare(IngestResult(ok=True, media=media(tmp_path)), str(tmp_path / "w"), CFG, ffmpeg_ok(seconds=7.0))
    assert r.ok and any("durations differ" in w for w in r.warnings)


def test_prepare_wrong_sample_rate_rejected(tmp_path):
    r = prepare(IngestResult(ok=True, media=media(tmp_path)), str(tmp_path / "w"), CFG, ffmpeg_ok(sr=44100))
    assert not r.ok and "44100" in r.error_message


def test_prepare_reuses_cached_audio(tmp_path):
    calls = []
    def run(cmd, timeout):
        calls.append(1); write_wav(cmd[-1], seconds=10); return 0, "", ""
    ing = IngestResult(ok=True, media=media(tmp_path))
    prepare(ing, str(tmp_path / "w"), CFG, run); prepare(ing, str(tmp_path / "w"), CFG, run)
    assert len(calls) == 1


def test_ffmpeg_command_is_list_local_only(tmp_path):
    seen = {}
    def spy(cmd, timeout):
        seen["cmd"] = cmd; write_wav(cmd[-1], seconds=10); return 0, "", ""
    prepare(IngestResult(ok=True, media=media(tmp_path)), str(tmp_path / "w"), CFG, spy)
    c = seen["cmd"]
    assert isinstance(c, list) and c[c.index("-protocol_whitelist") + 1] == "file" and c[c.index("-ar") + 1] == "16000"


def test_reads_extensible_float_wav_as_written_by_older_ffmpeg(tmp_path):
    import struct

    from realitics.preprocess.audio import read_wav_f32, wav_info
    data = struct.pack("<3f", 0.25, -0.5, 1.0)
    guid = struct.pack("<H", 3) + bytes.fromhex("000000001000800000aa00389b71")
    fmt = struct.pack("<HHIIHHHHI", 0xFFFE, 1, 16000, 64000, 4, 32, 22, 32, 4) + guid
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    p = tmp_path / "x.wav"
    p.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    assert wav_info(str(p))["format_tag"] == 3
    assert read_wav_f32(str(p)).tolist() == [0.25, -0.5, 1.0]
