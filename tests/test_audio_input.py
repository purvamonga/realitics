"""The audio model input must not reveal digital silence, padding or loudness."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from realitics import nets  # noqa: E402


def test_digital_silence_and_padding_get_a_noise_floor_and_level_is_fixed():
    rng = np.random.default_rng(1)
    speech = rng.normal(0, 0.02, 48000).astype(np.float32)
    speech[10000:20000] = 0.0                                    # a gated pause: exact zeros
    chunk = np.pad(speech[:30000], (0, 18000))                   # short clip, zero-padded
    out = nets.condition_chunk(chunk, 30000)
    assert not np.any(out == 0.0)
    assert np.sqrt(np.mean(out[:30000] ** 2)) == pytest.approx(0.1, rel=0.01)
    assert np.allclose(out, nets.condition_chunk(chunk, 30000))  # deterministic
    quieter = nets.condition_chunk(chunk * 0.1, 30000)
    assert np.sqrt(np.mean(quieter[:30000] ** 2)) == pytest.approx(0.1, rel=0.01)
    assert np.isfinite(nets.condition_chunk(np.zeros(48000, np.float32), 48000)).all()


def test_quiet_stretches_are_removed_and_times_stay_in_source_audio():
    rng = np.random.default_rng(2)
    loud = lambda s: rng.normal(0, 0.1, int(s * 16000)).astype(np.float32)      # noqa: E731
    wave = np.concatenate([loud(2), np.zeros(32000, np.float32), loud(3)])      # 2 s speech, 2 s gap, 3 s speech
    spans, x = nets.audio_chunks(wave)
    assert [s[2] for s in spans] == [False, True] and tuple(x.shape) == (2, 1, 128, 188)
    assert spans[0][0] == 0.0 and spans[0][1] == pytest.approx(5.0)            # 3 s of speech spans the gap
    assert spans[1][0] == pytest.approx(5.0) and spans[1][1] == pytest.approx(7.0)
    assert bool(np.isfinite(x.numpy()).all())


def test_too_little_speech_is_not_analyzed():
    for wave in (np.zeros(64000, np.float32), np.pad(np.full(16000, 0.1, np.float32), (0, 48000))):
        spans, x = nets.audio_chunks(wave)
        assert spans == [] and len(x) == 0
