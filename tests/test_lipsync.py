import struct

import numpy as np
import pytest

from realitics.analyzers.context import AnalysisContext
from realitics.analyzers.lipsync import LipSyncAnalyzer, SyncNetScorer, load_config
from realitics.analyzers.lipsync.features import (mel_idx, mel_window, melspec, plan_windows, stack_video,
                                                  sync_input_frame)
from realitics.errors import ModelLoadError, ToolMissingError
from realitics.explain import build_engine
from realitics.faces import load_config as load_faces
from realitics.faces.types import BBox, FaceAnalysis, FaceDetection, FaceQuality, FaceTrack
from realitics.preprocess.types import FrameRef, PreparedMedia
from realitics.schemas import MediaInfo, Modality, Status

CFG = load_config("configs/lipsync.yaml")
FCFG = load_faces("configs/faces.yaml")
FPS, N = 25.0, 250


def nearest(img, size):
    ys = np.linspace(0, img.shape[0] - 1, size).astype(int)
    xs = np.linspace(0, img.shape[1] - 1, size).astype(int)
    return img[ys][:, xs]


# ---------- features: notebook fidelity ----------
def test_sync_input_frame_uses_central_65_percent_lower_half():
    clip = np.tile(np.arange(224, dtype=np.uint8)[:, None, None], (1, 224, 3))        # pixel value = source row
    out = sync_input_frame(clip, CFG, nearest)
    assert out.shape == (48, 96, 3)
    ch = int(224 * 0.65); y0 = (224 - ch) // 2                                           # 145, 39 as in the notebook
    expect = (np.linspace(0, ch - 1, 96).astype(int) + y0)[48:]
    assert (out[:, 0, 0] == expect).all()


def test_stack_video_is_frame_major_then_channel():
    frames = [np.full((48, 96, 3), 0, np.uint8) for _ in range(5)]
    for k, f in enumerate(frames):
        for c in range(3):
            f[..., c] = 10 * k + c
    v = stack_video(frames)
    assert v.shape == (15, 48, 96) and v[3 * 2 + 1, 0, 0] == 21 and v[14, 0, 0] == 42


def test_mel_window_and_index():
    mel = np.tile(np.arange(100, dtype=np.float16)[:, None], (1, 80))
    w = mel_window(mel, 10, CFG)
    assert w.shape == (1, 80, 16) and w.dtype == np.float32 and w[0, 0, 0] == 10 and w[0, 0, 15] == 25
    assert mel_idx(50, 25.0) == 160 and mel_idx(1, 30.0) == 2


def test_melspec_matches_expected_shape_range_and_dtype():
    try:
        import librosa
        librosa.stft(np.zeros(2000, np.float32), n_fft=800, hop_length=200, win_length=800)
    except Exception as ex:                       # e.g. numba cannot load without the VC++ runtime
        pytest.skip(f"librosa unusable on this machine: {type(ex).__name__}")
    sr = 16000
    t = np.arange(sr * 2) / sr
    m = melspec((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    assert m.dtype == np.float16 and m.shape[1] == 80 and abs(m.shape[0] - (2 * sr // 200 + 1)) <= 1
    assert m.min() >= -4 and m.max() <= 4
    quiet = melspec(np.zeros(sr * 2, np.float32))
    assert float(m.astype(np.float32).mean()) > float(quiet.astype(np.float32).mean())


def test_plan_windows_respects_bounds_stride_and_cap():
    n_mel = int(80 * 10) + 1
    s = plan_windows(N, FPS, n_mel, CFG)
    assert s and s[0] >= CFG.max_offset and all(mel_idx(i + CFG.max_offset, FPS) + 16 <= n_mel for i in s)
    assert all(i + CFG.win_frames + CFG.max_offset <= N for i in s) and s[1] - s[0] == 12
    assert len(plan_windows(5000, FPS, 80 * 200, CFG.model_copy(update={"max_windows": 10}))) <= 10
    assert plan_windows(20, FPS, 100, CFG) == []


# ---------- analyzer fixtures ----------
def write_wav_f32(path, samples, sr=16000):
    data = np.asarray(samples, "<f4").tobytes()
    hdr = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE" + b"fmt " + struct.pack("<IHHIIHH", 16, 3, 1, sr, sr * 4, 4, 32)
    open(path, "wb").write(hdr + b"data" + struct.pack("<I", len(data)) + data)


class FakeSource:
    """Every pixel of frame i equals i, so the scorer can recover which frame it was given."""
    def read(self, indices):
        for i in sorted(set(indices)):
            if i < N:
                yield i, np.full((480, 640, 3), i, np.uint8)


def fake_mel(wav):                                          # mel step t holds the value t
    return np.tile(np.arange(len(wav) // 200 + 1, dtype=np.float32)[:, None], (1, 80))


class PeakScorer:
    """Cosine-like score that peaks when the audio window is `shift` frames away from the video window."""
    model_id = "fake-syncnet"
    def __init__(self, shift=0): self.shift = shift
    def score(self, video, mel):
        fi = video[:, 0, 0, 0].astype(float)
        off = mel[:, 0, 0, 0] * FPS / 80.0 - fi - self.shift
        return (0.8 * np.exp(-off ** 2 / (2 * 1.5 ** 2)) + 0.1).astype(np.float32)


def ctx_for(tmp_path, amp=0.1, has_audio=True, usable=True, ambiguous=False, faces=True, n_frames=N):
    wav = tmp_path / "a.wav"
    t = np.arange(16000 * 10) / 16000
    write_wav_f32(wav, amp * np.sin(2 * np.pi * 220 * t))
    media = MediaInfo(path="v.mp4", sha256="a" * 64, duration_s=10.0, fps=FPS, width=640, height=480,
                      has_audio=has_audio, n_frames=n_frames)
    prep = PreparedMedia(media=media, work_dir=str(tmp_path), audio_path=str(wav) if has_audio else None,
                         audio_sample_rate=16000, audio_duration_s=10.0,
                         sampled_frames=[FrameRef(index=i, t=i / FPS) for i in range(0, N, 5)])
    q = lambda ok: FaceQuality(size_px=100, usable=ok, reasons=[] if ok else ["blurry"])
    dets = [
        FaceDetection(frame_index=i, t=i / FPS, bbox=BBox(x=200, y=100, w=100, h=100),
                      raw_bbox=BBox(x=200, y=100, w=100, h=100), quality=q(usable))
        for i in range(0, N, 5)]
    track = FaceTrack(id=0, detections=dets, coverage=1.0, usable_fraction=1.0 if usable else 0.0)
    fa = FaceAnalysis(tracks=[track], valid_track_ids=[0], primary_track_id=0, ambiguous=ambiguous,
                      frames_read=50, frames_with_face=50)
    return AnalysisContext(prepared=prep, frame_source=FakeSource(), faces=fa if faces else None,
                           face_error=None if faces else "no face was found consistently enough")


def analyzer(shift=0, **cfg):
    c = CFG.model_copy(update=cfg)
    return LipSyncAnalyzer(c, PeakScorer(shift), FCFG, mel_fn=fake_mel, resizer=nearest)


CAL = dict(mismatch_confidence_threshold=0.3, threshold_calibrated=True)


# ---------- analyzer behaviour ----------
def test_in_sync_clip_peaks_at_zero_offset_and_emits_no_evidence(tmp_path):
    r = analyzer(0, **CAL).analyze(ctx_for(tmp_path))
    assert r.status is Status.OK and r.evidence == []
    assert r.raw_score == pytest.approx(0.8, abs=0.05)
    segs = r.details["segments"]
    assert segs and all(s["best_offset_frames"] == 0 for s in segs)
    assert r.details["windows_used"] >= 10 and r.reliability > 0.2


def test_shifted_audio_is_found_and_reported_with_timestamps(tmp_path):
    r = analyzer(5, **CAL).analyze(ctx_for(tmp_path))
    segs = r.details["segments"]
    assert all(s["best_offset_frames"] == 5 and s["best_offset_ms"] == pytest.approx(200.0) for s in segs)
    assert r.evidence and r.raw_score < 0.3
    e = r.evidence[0]
    assert e.description_key == "lipsync.mismatch" and e.modality is Modality.LIPSYNC
    assert e.t_end > e.t_start >= 0 and e.measured_value < e.threshold == 0.3 and e.raw_refs["best_offset_frames"] == 5


def test_status_is_degraded_until_threshold_is_set_and_calibrated(tmp_path):
    r = analyzer(5).analyze(ctx_for(tmp_path))                              # threshold null
    assert r.status is Status.DEGRADED and r.evidence == [] and "not set" in r.status_reason
    r = analyzer(5, mismatch_confidence_threshold=0.3).analyze(ctx_for(tmp_path))
    assert r.status is Status.DEGRADED and r.evidence and "calibrated" in r.status_reason


@pytest.mark.parametrize("kw,reason", [
    (dict(has_audio=False), "no usable audio"),
    (dict(faces=False), "no face"),
    (dict(amp=0.0), "no speech windows"),
    (dict(n_frames=30), "too short"),
])
def test_unavailable_cases_return_reasons_not_exceptions(tmp_path, kw, reason):
    r = analyzer(0, **CAL).analyze(ctx_for(tmp_path, **kw))
    assert r.status is Status.UNAVAILABLE and reason in r.status_reason and r.raw_score is None


def test_poor_face_quality_windows_are_skipped_and_counted(tmp_path):
    r = analyzer(0, **CAL).analyze(ctx_for(tmp_path, usable=False))
    assert r.status is Status.UNAVAILABLE
    ctx = ctx_for(tmp_path)
    for d in ctx.faces.tracks[0].detections[:25]:
        d.quality = FaceQuality(size_px=100, usable=False, reasons=["blurry"])
    r = analyzer(0, **CAL).analyze(ctx)
    assert r.details["windows_skipped"].get("poor face quality", 0) > 0 and r.status is Status.OK


def test_multiple_faces_halve_reliability_and_are_flagged(tmp_path):
    a = analyzer(0, **CAL).analyze(ctx_for(tmp_path))
    b = analyzer(0, **CAL).analyze(ctx_for(tmp_path, ambiguous=True))
    assert b.details["multiple_faces"] and b.reliability == pytest.approx(a.reliability / 2)


def test_result_declares_score_semantics_and_validates_as_schema(tmp_path):
    r = analyzer(0, **CAL).analyze(ctx_for(tmp_path))
    assert "not a probability" in r.score_semantics and r.model_id == "fake-syncnet"
    type(r).model_validate(r.model_dump())


def test_lipsync_evidence_flows_into_the_explanation_engine(tmp_path):
    r = analyzer(5, **CAL).analyze(ctx_for(tmp_path))
    out = build_engine(root=".").explain(r.evidence)
    assert out.verification_issues == [] and not out.used_fallback
    assert len(out.findings) == len(r.evidence) and "lipsync-mismatch-causes" in {k for s in out.background for k in s.kb_ids}


def test_real_scorer_reports_missing_pieces_clearly():
    with pytest.raises((ToolMissingError, ModelLoadError)):
        SyncNetScorer("missing.pt", "missing_repo")
