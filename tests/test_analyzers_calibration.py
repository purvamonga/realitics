"""Model analyzers (with fake scorers), calibration, cross-modal comparison and the fusion policy."""
import hashlib
import struct
from pathlib import Path

import numpy as np

from realitics.analyzers.audio import AudioAnalyzer
from realitics.analyzers.context import AnalysisContext
from realitics.analyzers.visual import TemporalAnalyzer, VisualAnalyzer, VisualBackend
from realitics.explain import build_engine
from realitics.fusion import decide, load_config
from realitics.fusion.calibration import (Calibration, ModalityCalibration, calibrate, cross_modal, decision_config,
                                         matching_weights)
from realitics.preprocess.types import PreparedMedia
from realitics.schemas import AUDIO_PREPROCESSING, Label, MediaInfo, Modality, ModalityResult, Status

ROOT = Path(__file__).resolve().parents[1]
FUSION = load_config(ROOT / "configs/fusion.yaml").decision
MODS = (Modality.VISUAL, Modality.VISUAL_TEMPORAL, Modality.AUDIO)
CAL = Calibration(frozen=True, modalities={m: ModalityCalibration(a=10, b=-5, fake_threshold=0.9, real_threshold=0.2,
                                                                   gate=True, val_auc=0.9, n_val=100) for m in MODS})


class Frames:
    def read(self, idx):
        for i in idx:
            yield i, np.zeros((8, 8, 3), np.uint8)


def context(tmp_path, wave=None):
    audio = None
    if wave is not None:
        data = np.asarray(wave, "<f4").tobytes()
        audio = str(tmp_path / "a.wav")
        Path(audio).write_bytes(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt "
                                + struct.pack("<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32)
                                + b"data" + struct.pack("<I", len(data)) + data)
    media = MediaInfo(path="v.mp4", sha256="x", duration_s=6.0, fps=25.0, n_frames=150, has_audio=audio is not None)
    return AnalysisContext(PreparedMedia(media=media, work_dir=str(tmp_path), audio_path=audio,
                                         audio_sample_rate=16000), Frames())


def run(tmp_path, frame_score, seq_score, audio_score):
    backend = VisualBackend(lambda f: "face", lambda faces: ([frame_score] * len(faces), seq_score))
    audio = AudioAnalyzer(lambda w: ([(0.0, 3.0, False, audio_score), (3.0, 6.0, False, audio_score)], audio_score))
    ctx = context(tmp_path, np.full(96000, 0.1))
    results = calibrate([VisualAnalyzer(backend).analyze(ctx), TemporalAnalyzer(backend).analyze(ctx),
                         audio.analyze(ctx)], CAL)
    cross = cross_modal(results, CAL)
    return results + [cross], decide(results, decision_config(FUSION, CAL))


def test_single_modality_fake_is_not_diluted(tmp_path):
    results, d = run(tmp_path, 0.02, 0.02, 0.99)          # genuine face, synthetic voice
    assert d.label is Label.LIKELY_FAKE and "Raised by: audio" in d.confidence_note
    audio = results[2]
    assert [e.type for e in audio.evidence] == ["clip_score", "high_segment", "high_segment"]
    assert results[-1].details == {"face": "unremarkable", "voice": "suspicious", "agree": False}


def test_real_needs_both_face_and_voice(tmp_path):
    assert run(tmp_path, 0.02, 0.02, 0.02)[1].label is Label.LIKELY_REAL
    backend = VisualBackend(lambda f: "face", lambda faces: ([0.02] * len(faces), 0.02))
    ctx = context(tmp_path)                                 # no audio track
    results = calibrate([VisualAnalyzer(backend).analyze(ctx), TemporalAnalyzer(backend).analyze(ctx),
                         AudioAnalyzer(lambda w: ([], None)).analyze(ctx)], CAL)
    d = decide(results, decision_config(FUSION, CAL))
    assert d.label is Label.UNCERTAIN and any("audio" in r for r in d.uncertainty_reasons)


def test_voice_with_digital_silence_is_shown_but_cannot_vote(tmp_path):
    wave = np.random.default_rng(0).normal(0, 0.1, 96000)
    wave[:48000] = 0.0                                      # half the clip is exact digital silence
    audio = AudioAnalyzer(lambda w: ([(0.0, 3.0, False, 0.99), (3.0, 6.0, False, 0.99)], 0.99))
    backend = VisualBackend(lambda f: "face", lambda faces: ([0.02] * len(faces), 0.02))
    ctx = context(tmp_path, wave)
    results = calibrate([VisualAnalyzer(backend).analyze(ctx), TemporalAnalyzer(backend).analyze(ctx),
                         audio.analyze(ctx)], CAL)
    voice = results[2]
    assert voice.status is Status.DEGRADED and voice.raw_score == 0.99
    assert [e.type for e in voice.evidence] == ["clip_score"]          # no flagged segments
    assert cross_modal(results, CAL).status is Status.UNAVAILABLE
    d = decide(results, decision_config(FUSION, CAL))
    assert d.label is Label.UNCERTAIN and any("noise floor" in r for r in d.uncertainty_reasons)


def test_nothing_is_decided_without_calibration(tmp_path):
    backend = VisualBackend(lambda f: "face", lambda faces: ([0.99] * len(faces), 0.99))
    results = [VisualAnalyzer(backend).analyze(context(tmp_path))]
    assert calibrate(results, None) == results
    assert decide(results, FUSION).label is Label.UNCERTAIN


def test_gate_and_no_face(tmp_path):
    gated = CAL.model_copy(deep=True)
    gated.modalities[Modality.VISUAL].gate = False
    backend = VisualBackend(lambda f: "face", lambda faces: ([0.99] * len(faces), 0.99))
    r = calibrate([VisualAnalyzer(backend).analyze(context(tmp_path))], gated)[0]
    assert r.reliability == 0 and decide([r], decision_config(FUSION, gated)).label is Label.UNCERTAIN
    none = VisualAnalyzer(VisualBackend(lambda f: None, None)).analyze(context(tmp_path))
    assert none.status is Status.UNAVAILABLE and "no face" in none.status_reason


def test_every_new_evidence_type_has_a_verified_explanation(tmp_path):
    results, d = run(tmp_path, 0.99, 0.99, 0.01)
    lipsync = ModalityResult(modality=Modality.LIPSYNC, status=Status.DEGRADED, status_reason="x", raw_score=-0.1,
                             reliability=1.0, model_id="syncnet", details={"segments": [
                                 {"t_start": 0.0, "t_end": 2.0, "frame_start": 0, "frame_end": 49, "n_windows": 4,
                                  "zero_offset_score": 0.1, "median_score": 0.2, "confidence": -0.1,
                                  "best_offset_frames": 3, "best_offset_ms": 120.0}]})
    cal = CAL.model_copy(deep=True)
    cal.modalities[Modality.LIPSYNC] = ModalityCalibration(a=-30, b=1, fake_threshold=0.9, real_threshold=0.2,
                                                           gate=True, val_auc=0.8, n_val=100)
    sync = calibrate([lipsync], cal)[0]
    assert sync.status is Status.OK and {e.description_key for e in sync.evidence} == {"lipsync.sync_confidence",
                                                                                      "lipsync.mismatch"}
    evidence = [e for r in results + [sync] for e in r.evidence]
    assert "crossmodal.disagreement" in {e.description_key for e in evidence}
    ex = build_engine(root=str(ROOT)).explain(evidence, d)
    assert not ex.verification_issues, ex.verification_issues
    assert len(ex.findings) == len(evidence)
    assert not [f.text for f in ex.findings if "{" in f.text or "analysis (" in f.text]   # no default fallback


def test_calibration_is_dropped_for_weights_it_was_not_fitted_on(tmp_path):
    (tmp_path / "audio_cnn.pt").write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()[:16]
    cal = CAL.model_copy(update={"checkpoints": {"audio_cnn.pt": good, "xception_ft.pt": "0" * 16, "bilstm.pt": "0" * 16},
                                 "audio_preprocessing": AUDIO_PREPROCESSING})
    kept, stale = matching_weights(cal, tmp_path)
    assert list(kept.modalities) == [Modality.AUDIO] and sorted(stale) == ["visual", "visual_temporal"]
    old = cal.model_copy(update={"audio_preprocessing": ""})          # same weights, earlier preprocessing
    assert "audio" in matching_weights(old, tmp_path)[1]


def test_padded_tail_chunk_is_never_flagged(tmp_path):
    audio = AudioAnalyzer(lambda w: ([(0.0, 3.0, False, 0.01), (3.0, 4.0, True, 0.99)], 0.01))
    r = calibrate([audio.analyze(context(tmp_path, np.full(64000, 0.1)))], CAL)[0]
    assert [e.type for e in r.evidence] == ["clip_score"]
