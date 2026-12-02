import hashlib
import json

import pytest

from realitics.ingest import ingest, load_config
from realitics.schemas import Modality

CFG = load_config("configs/ingest.yaml")


def ffprobe_json(duration="10.0", w=640, h=480, audio=True, fps="30000/1001", extra_streams=()):
    streams = [{"codec_type": "video", "codec_name": "h264", "width": w, "height": h,
                "avg_frame_rate": fps, "r_frame_rate": fps, "disposition": {"attached_pic": 0}}]
    if audio:
        streams.append({"codec_type": "audio", "codec_name": "aac"})
    streams += list(extra_streams)
    return json.dumps({"streams": streams, "format": {"duration": duration}})


def runner_for(out, rc=0, err=""):
    return lambda cmd, timeout: (rc, out, err)


@pytest.fixture
def video(tmp_path):
    p = tmp_path / "clip.mp4"
    p.write_bytes(b"not really a video, ffprobe is faked")
    return str(p)


def test_valid_video_with_audio(video):
    r = ingest(video, CFG, runner_for(ffprobe_json()))
    assert r.ok and r.media.has_audio and r.media.width == 640 and r.unavailable == {}
    assert abs(r.media.fps - 29.97) < 0.01 and r.media.n_frames == 300
    assert r.media.sha256 == hashlib.sha256(open(video, "rb").read()).hexdigest()


def test_no_audio_marks_audio_dependent_modalities_unavailable(video):
    r = ingest(video, CFG, runner_for(ffprobe_json(audio=False)))
    assert r.ok and not r.media.has_audio
    assert set(r.unavailable) == {Modality.AUDIO, Modality.LIPSYNC, Modality.CROSSMODAL}


def test_missing_file():
    r = ingest("does/not/exist.mp4", CFG, runner_for(""))
    assert not r.ok and r.error_code == "input_not_found"


def test_bad_extension(tmp_path):
    p = tmp_path / "x.exe"; p.write_bytes(b"x")
    assert ingest(str(p), CFG, runner_for(ffprobe_json())).error_code == "unsupported_format"


def test_too_large(video):
    cfg = CFG.model_copy(update={"max_size_mb": 0.000001})
    assert ingest(video, cfg, runner_for(ffprobe_json())).error_code == "file_too_large"


def test_corrupt_file(video):
    r = ingest(video, CFG, runner_for("", rc=1, err="moov atom not found"))
    assert not r.ok and r.error_code == "corrupt_media" and "moov" in r.error_message


def test_unreadable_probe_output(video):
    assert ingest(video, CFG, runner_for("not json")).error_code == "corrupt_media"


def test_no_video_stream(video):
    out = json.dumps({"streams": [{"codec_type": "audio", "codec_name": "aac"}], "format": {"duration": "5"}})
    assert ingest(video, CFG, runner_for(out)).error_code == "unsupported_format"


def test_cover_art_is_not_a_video_stream(video):
    out = json.dumps({"streams": [{"codec_type": "video", "codec_name": "mjpeg", "width": 500, "height": 500,
                                   "disposition": {"attached_pic": 1}}, {"codec_type": "audio"}],
                      "format": {"duration": "5"}})
    assert ingest(video, CFG, runner_for(out)).error_code == "unsupported_format"


def test_too_short_rejected_and_short_warned(video):
    assert ingest(video, CFG, runner_for(ffprobe_json(duration="0.4"))).error_code == "clip_too_short"
    r = ingest(video, CFG, runner_for(ffprobe_json(duration="2.0")))
    assert r.ok and any("short clip" in w for w in r.warnings)


def test_low_resolution_warned_tiny_rejected(video):
    r = ingest(video, CFG, runner_for(ffprobe_json(w=160, h=120)))
    assert r.ok and any("low resolution" in w for w in r.warnings)
    assert ingest(video, CFG, runner_for(ffprobe_json(w=32, h=32))).error_code == "unsupported_format"


def test_unknown_fps_warns_and_zero_fps_ratio_safe(video):
    r = ingest(video, CFG, runner_for(ffprobe_json(fps="0/0")))
    assert r.ok and r.media.fps is None and any("frame rate unknown" in w for w in r.warnings)


def test_ffprobe_not_installed(video):
    def missing(cmd, timeout):
        raise FileNotFoundError()
    r = ingest(video, CFG, missing)
    assert not r.ok and r.error_code == "tool_missing"


def test_command_is_local_file_only_and_list_form(video):
    seen = {}
    def spy(cmd, timeout):
        seen["cmd"] = cmd
        return 0, ffprobe_json(), ""
    ingest(video, CFG, spy)
    assert isinstance(seen["cmd"], list) and "-protocol_whitelist" in seen["cmd"]
    assert seen["cmd"][seen["cmd"].index("-protocol_whitelist") + 1] == "file"
