import json
import struct

import numpy as np

from realitics.analyzers.base import Analyzer
from realitics.explain import build_engine
from realitics.faces import load_config as load_faces
from realitics.faces.types import BBox, RawDetection
from realitics.fusion import load_config as load_fusion
from realitics.ingest import load_config as load_ingest
from realitics.pipeline import Pipeline
from realitics.preprocess import load_config as load_pre
from realitics.schemas import Evidence, Modality, ModalityResult, Status

CFGS = ["configs/ingest.yaml", "configs/preprocess.yaml", "configs/faces.yaml", "configs/fusion.yaml"]


def nearest(img, size):
    ys = np.linspace(0, img.shape[0] - 1, size).astype(int); xs = np.linspace(0, img.shape[1] - 1, size).astype(int)
    return img[ys][:, xs]


def ffprobe_ok(cmd, timeout, audio=True):
    s = [{"codec_type": "video", "codec_name": "h264", "width": 640, "height": 480, "avg_frame_rate": "25/1", "disposition": {}}]
    if audio: s.append({"codec_type": "audio", "codec_name": "aac"})
    return 0, json.dumps({"streams": s, "format": {"duration": "10.0"}}), ""


def ffmpeg_ok(cmd, timeout):
    n = 16000 * 10 * 4
    hdr = b"RIFF" + struct.pack("<I", 36 + n) + b"WAVE" + b"fmt " + struct.pack("<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32)
    open(cmd[-1], "wb").write(hdr + b"data" + struct.pack("<I", n) + b"\0" * n); return 0, "", ""


class Src:
    def read(self, idx):
        rng = np.random.default_rng(0)
        for i in sorted(set(idx)):
            if i < 250: yield i, rng.integers(60, 200, (480, 640, 3)).astype(np.uint8)


class Det:
    def __init__(self, faces=True): self.faces = faces
    def detect(self, f): return [RawDetection(bbox=BBox(x=200, y=100, w=120, h=120))] if self.faces else []


class Echo(Analyzer):
    modality = Modality.LIPSYNC
    def __init__(self): self.seen = None
    def analyze(self, ctx):
        self.seen = ctx
        e = Evidence(id="lipsync-0", modality=Modality.LIPSYNC, type="t", t_start=2, t_end=3, measured_value=0.1,
                     source_model="fake", description_key="lipsync.mismatch")
        return ModalityResult(modality=Modality.LIPSYNC, status=Status.DEGRADED, status_reason="not calibrated",
                              raw_score=0.1, reliability=0.8, evidence=[e])


class Boom(Analyzer):
    modality = Modality.AUDIO
    def analyze(self, ctx): raise RuntimeError("model exploded")


def make(tmp_path, analyzers, faces=True, probe=ffprobe_ok):
    v = tmp_path / "v.mp4"; v.write_bytes(b"x")
    p = Pipeline(load_ingest("configs/ingest.yaml"), load_pre("configs/preprocess.yaml"), load_faces("configs/faces.yaml"),
                 load_fusion("configs/fusion.yaml"), Det(faces), lambda path: Src(), build_engine(root="."), analyzers,
                 CFGS, ingest_runner=probe, preprocess_runner=ffmpeg_ok, resizer=nearest)
    return p, str(v)


def test_full_run_produces_an_honest_uncertain_report(tmp_path):
    echo = Echo()
    p, v = make(tmp_path, [echo])
    r = p.run(v, str(tmp_path / "w"))
    assert r.status == "complete" and r.decision.label.value == "UNCERTAIN"
    assert echo.seen.faces is not None and echo.seen.prepared.audio_path
    assert r.timeline and r.explanation.findings and r.config_hash and set(r.timings_s) >= {"ingest", "faces", "decide"}
    assert any("degraded" in x for x in r.decision.uncertainty_reasons)
    assert {m.value for m in r.modalities_not_run} == {"visual", "visual_temporal", "audio"}


def test_a_crashing_analyzer_becomes_unavailable_not_a_crash(tmp_path):
    p, v = make(tmp_path, [Echo(), Boom()])
    r = p.run(v, str(tmp_path / "w"))
    boom = next(x for x in r.modality_results if x.modality is Modality.AUDIO)
    assert r.status == "complete" and boom.status is Status.UNAVAILABLE and "model exploded" in boom.status_reason


def test_no_face_is_a_warning_and_analyzers_get_no_faces(tmp_path):
    echo = Echo()
    p, v = make(tmp_path, [echo], faces=False)
    r = p.run(v, str(tmp_path / "w"))
    assert r.status == "complete" and echo.seen.faces is None and echo.seen.face_error
    assert any("face analysis unavailable" in w for w in r.warnings)


def test_ingest_failure_becomes_error_report_not_verdict(tmp_path):
    p, v = make(tmp_path, [Echo()], probe=lambda c, t: (1, "", "moov atom not found"))
    r = p.run(v, str(tmp_path / "w"))
    assert r.status == "error" and r.error_code == "corrupt_media" and r.decision is None


def test_missing_file_becomes_error_report(tmp_path):
    p, _ = make(tmp_path, [])
    r = p.run(str(tmp_path / "nope.mp4"), str(tmp_path / "w"))
    assert r.status == "error" and r.error_code == "input_not_found"
