import numpy as np
import pytest

from realitics.errors import ModelLoadError, ToolMissingError
from realitics.faces import analyze_faces, build_detector, iter_track_crops, load_config
from realitics.faces.detectors import DETECTORS, YuNetDetector, register_detector
from realitics.faces.geometry import crop, crop_box, iou
from realitics.faces.quality import assess, laplacian_variance
from realitics.faces.tracker import build_tracks, smooth
from realitics.faces.types import (BBox, CropProfile, DetectorConfig, FaceDetection, FaceTrack, RawDetection,
                                   TrackingConfig)
from realitics.preprocess.types import FrameRef, PreparedMedia
from realitics.schemas import MediaInfo

CFG = load_config("configs/faces.yaml")


def nearest(img, size):                                   # test-only resizer, no OpenCV needed
    ys = np.linspace(0, img.shape[0] - 1, size).astype(int)
    xs = np.linspace(0, img.shape[1] - 1, size).astype(int)
    return img[ys][:, xs]


def B(x, y, w=100, h=100): return BBox(x=x, y=y, w=w, h=h)
def D(x, y, **kw): return RawDetection(bbox=B(x, y, **kw))


# ---------- geometry ----------
def test_iou_basic():
    assert iou(B(0, 0), B(0, 0)) == 1 and iou(B(0, 0), B(200, 200)) == 0
    assert iou(B(0, 0), B(50, 0)) == pytest.approx(1 / 3)


def test_crop_box_margin_and_square():
    b = crop_box(B(100, 100, 100, 50), CropProfile(margin=0.5, size=64, square=True))
    assert b.w == b.h == 200 and b.cx == 150 and b.cy == 125
    b = crop_box(B(100, 100, 100, 50), CropProfile(margin=0, size=64, square=False))
    assert (b.w, b.h) == (100, 50)


def test_crop_pads_outside_frame_and_keeps_scale():
    frame = np.full((100, 100, 3), 200, np.uint8)
    out = crop(frame, B(-50, -50, 100, 100), 20, nearest)         # only the bottom-right quarter is inside
    assert out.shape == (20, 20, 3)
    assert out[0, 0].sum() == 0 and out[-1, -1].sum() > 0


# ---------- tracker ----------
def frames(n, step=0.2): return [FrameRef(index=i * 5, t=i * step) for i in range(n)]


def run(per, cfg=None):
    return build_tracks([(r, [(d, None) for d in ds]) for r, ds in per], cfg or TrackingConfig())


def test_one_stable_face_one_track():
    t = run([(r, [D(100 + i * 2, 100)]) for i, r in enumerate(frames(10))])
    assert len(t) == 1 and len(t[0].detections) == 10


def test_two_faces_two_tracks_no_identity_swap():
    per = [(r, [D(50, 50), D(400, 50)]) for r in frames(8)]
    t = run(per)
    assert len(t) == 2 and all(len(x.detections) == 8 for x in t)
    assert {round(x.detections[0].bbox.x) for x in t} == {50, 400}


def test_missed_detections_bridge_within_gap_but_not_beyond():
    fr = frames(10)
    per = [(r, [D(100, 100)] if i not in (4, 5) else []) for i, r in enumerate(fr)]
    assert len(run(per)) == 1                                       # 0.4 s gap, limit 1.0 s
    per = [(r, [D(100, 100)] if i not in range(3, 8) else []) for i, r in enumerate(fr)]
    assert len(run(per, TrackingConfig(max_gap_s=0.5))) == 2         # 1.0 s gap > 0.5 s


def test_box_at_interpolates_and_is_none_outside():
    t = FaceTrack(id=0, detections=[
        FaceDetection(frame_index=0, t=0, bbox=B(0, 0), raw_bbox=B(0, 0)),
        FaceDetection(frame_index=10, t=0.4, bbox=B(100, 50), raw_bbox=B(100, 50))])
    assert t.box_at(5).x == 50 and t.box_at(5).y == 25 and t.box_at(10).x == 100
    assert t.box_at(11) is None and t.box_at(-1) is None


def test_smoothing_reduces_jitter_and_alpha_one_is_identity():
    xs = [100, 130, 100, 130, 100, 130]
    t = run([(r, [D(x, 100)]) for r, x in zip(frames(6), xs)])[0]
    assert smooth(t, 1.0) is t
    sm = smooth(t, 0.4)
    assert np.std([d.bbox.x for d in sm.detections]) < np.std([d.raw_bbox.x for d in sm.detections])
    assert [d.raw_bbox.x for d in sm.detections] == xs               # raw box preserved


# ---------- quality ----------
def test_blur_metric_orders_sharp_over_flat():
    rng = np.random.default_rng(0)
    assert laplacian_variance(rng.integers(0, 255, (64, 64))) > 100 > laplacian_variance(np.full((64, 64), 128))


def test_quality_flags():
    q = CFG.quality
    sharp = np.random.default_rng(0).integers(60, 200, (112, 112, 3)).astype(np.uint8)
    ok = assess(D(100, 100), sharp, (640, 480), q)
    assert ok.usable and ok.reasons == []
    assert "small face" in assess(D(100, 100, w=20, h=20), sharp, (640, 480), q).reasons
    assert "face cut by the frame edge" in assess(D(600, 100), sharp, (640, 480), q).reasons
    assert "blurry" in assess(D(100, 100), np.full((112, 112, 3), 120, np.uint8), (640, 480), q).reasons
    assert "too dark" in assess(D(100, 100), np.zeros((112, 112, 3), np.uint8), (640, 480), q).reasons


def test_landmark_pose_flags():
    q = CFG.quality
    lm_tilt = [(100, 100), (160, 160), (130, 140), (110, 170), (150, 170)]       # eyes 45 degrees apart
    d = RawDetection(bbox=B(80, 80, 100, 100), landmarks=lm_tilt)
    assert "head strongly tilted" in assess(d, None, (640, 480), q).reasons
    lm_turn = [(100, 100), (160, 100), (175, 130), (110, 170), (150, 170)]       # nose far from eye midpoint
    d = RawDetection(bbox=B(80, 80, 100, 100), landmarks=lm_turn)
    assert "face turned away" in assess(d, None, (640, 480), q).reasons
    frontal = [(100, 100), (160, 100), (130, 130), (110, 170), (150, 170)]
    assert assess(RawDetection(bbox=B(80, 80, 100, 100), landmarks=frontal), None, (640, 480), q).usable


# ---------- pipeline ----------
class FakeSource:
    def __init__(self, n=100, w=640, h=480):
        self.n, self.w, self.h = n, w, h
    def read(self, indices):
        rng = np.random.default_rng(1)
        for i in sorted(set(indices)):
            if i < self.n:
                yield i, rng.integers(60, 200, (self.h, self.w, 3)).astype(np.uint8)


class ScriptedDetector:
    def __init__(self, fn): self.fn, self.calls = fn, 0
    def detect(self, frame):
        self.calls += 1
        return self.fn(self.calls - 1)


def prepared(n_sampled=20, fps=25.0):
    media = MediaInfo(path="v.mp4", sha256="a" * 64, duration_s=n_sampled * 5 / fps, fps=fps, width=640,
                      height=480, has_audio=False, n_frames=n_sampled * 5)
    fr = [FrameRef(index=i * 5, t=i * 5 / fps) for i in range(n_sampled)]
    return PreparedMedia(media=media, work_dir="w", sampled_frames=fr)


def go(fn, **kw):
    return analyze_faces(prepared(**kw), FakeSource(), ScriptedDetector(fn), CFG, nearest)


def test_single_face_is_primary_and_unambiguous():
    r = go(lambda i: [D(200, 100)])
    a = r.analysis
    assert r.ok and a.primary_track_id == 0 and not a.ambiguous and a.frames_with_face == 20
    assert a.tracks[0].coverage == 1.0 and 0 <= a.tracks[0].usable_fraction <= 1


def test_two_prominent_faces_flagged_ambiguous():
    r = go(lambda i: [D(50, 100, w=150, h=150), D(400, 100, w=100, h=100)])
    assert r.ok and r.analysis.ambiguous and len(r.analysis.valid_track_ids) == 2
    assert r.analysis.primary_track_id == 0 and any("multiple prominent faces" in w for w in r.warnings)


def test_minor_background_face_does_not_make_it_ambiguous():
    r = go(lambda i: [D(50, 100, w=150, h=150)] + ([D(450, 100)] if i < 2 else []))
    assert r.ok and not r.analysis.ambiguous


def test_no_face_is_structured_error():
    r = go(lambda i: [])
    assert not r.ok and r.error_code == "no_face"


def test_flicker_false_positive_is_not_a_face():
    r = go(lambda i: [D(300, 300)] if i == 7 else [])
    assert not r.ok and r.error_code == "no_face"


def test_unreadable_frames_warn():
    class Short(FakeSource):
        def read(self, idx): return super().read([i for i in idx if i < 50])
    r = analyze_faces(prepared(), Short(), ScriptedDetector(lambda i: [D(200, 100)]), CFG, nearest)
    assert r.ok and any("could not be read" in w for w in r.warnings)


def test_iter_track_crops_returns_profile_sized_crops():
    r = go(lambda i: [D(200, 100)])
    t = r.analysis.tracks[0]
    out = list(iter_track_crops(FakeSource(), t, [0, 7, 10, 95], CFG.profiles["visual"], nearest))
    assert [i for i, _ in out] == [0, 7, 10, 95]
    assert all(img.shape[:2] == (224, 224) for _, img in out)


# ---------- detectors ----------
def test_registry_and_unknown_detector():
    assert {"haar", "yunet"} <= set(DETECTORS)
    with pytest.raises(ModelLoadError):
        build_detector(DetectorConfig(name="nope"))


def test_yunet_requires_model_file():
    with pytest.raises(ModelLoadError):
        YuNetDetector(model_path="missing.onnx")


def test_haar_without_opencv_reports_missing_tool(monkeypatch):
    import builtins
    real = builtins.__import__
    def fake(name, *a, **k):
        if name == "cv2":
            raise ImportError()
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ToolMissingError):
        build_detector(DetectorConfig(name="haar"))


def test_custom_detector_can_be_registered():
    @register_detector("fixed")
    class Fixed:
        def __init__(self, **_): pass
        def detect(self, frame): return [D(1, 1)]
    try:
        assert build_detector(DetectorConfig(name="fixed")).detect(None)[0].bbox.x == 1
    finally:
        DETECTORS.pop("fixed")
