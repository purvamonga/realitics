"""Audio authenticity analyzer (AudioCNN v3): synthetic-speech score over 3 s chunks.
This is not speaker identification."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..preprocess.audio import read_wav_f32
from ..schemas import Evidence, Modality, ModalityResult, Status
from .base import Analyzer
from .context import AnalysisContext

MODEL_ID = "audio-cnn-v3"
SILENCE_RMS = 0.002          # quieter than this overall: nothing to analyze (quality gate, not evidence)
SEMANTICS = ("Mean fake score of the audio model over complete 3 s chunks (all chunks if none is complete); higher = "
             "rated more synthetic-speech-like. Raw model output, not a probability and not speaker identity.")
# Outside these limits the voice is shown but does not vote: the model's training data tied digital silence and
# very low noise floors to synthetic speech. From genuine validation clips (colab/voice_floor_stats.py).
MAX_ZERO_SHARE = 0.009667968750000007
MIN_FLOOR_DBFS = -62.27258363612754
QUIET_REASON = "the audio has digital silence or a noise floor below anything in the genuine validation clips"


def floor_stats(wave: np.ndarray) -> tuple[float, float]:
    """(share of exactly-zero samples, 5th percentile of the 25 ms frame levels in dBFS) of a mono 16 kHz clip.
    The voice abstention rule is defined on these two numbers."""
    w = np.asarray(wave, dtype=np.float64)
    frames = w[:len(w) // 400 * 400].reshape(-1, 400)
    if not len(frames):
        return 1.0, -200.0
    db = 10 * np.log10(np.maximum((frames ** 2).mean(1), 1e-20))
    return float(np.mean(w == 0)), float(np.percentile(db, 5))


def out_of_range(wave: np.ndarray) -> bool:
    zero_share, floor = floor_stats(wave)
    return zero_share > MAX_ZERO_SHARE or floor < MIN_FLOOR_DBFS


class AudioAnalyzer(Analyzer):
    modality = Modality.AUDIO

    def __init__(self, score: Callable):
        """score(wave) -> ([(t_start, t_end, padded, fake score)], clip score)."""
        self.score = score

    def _na(self, reason: str) -> ModalityResult:
        return ModalityResult(modality=self.modality, status=Status.UNAVAILABLE, status_reason=reason,
                              model_id=MODEL_ID, score_semantics=SEMANTICS)

    def analyze(self, ctx: AnalysisContext) -> ModalityResult:
        p = ctx.prepared
        if not p.audio_path:
            return self._na("no usable audio track")
        wave = read_wav_f32(p.audio_path)
        if len(wave) == 0 or float(np.sqrt(np.mean(np.square(wave, dtype=np.float64)))) < SILENCE_RMS:
            return self._na("audio track is silent or nearly silent")
        rows, clip = self.score(wave)
        if clip is None:
            return self._na("audio too short to analyze")
        full = sum(1 for r in rows if not r[2])
        series = [{"t_start": a, "t_end": b, "padded": pad, "score": v} for a, b, pad, v in rows]
        refs = {"segments_analyzed": len(rows), "complete_segments": full}
        summary = Evidence(id="audio-summary", modality=self.modality, type="clip_score", t_start=rows[0][0],
                           t_end=rows[-1][1], measured_value=clip, source_model=MODEL_ID,
                           description_key="audio.synthetic_speech", raw_refs=refs)
        quiet = out_of_range(wave)
        return ModalityResult(modality=self.modality, status=Status.DEGRADED if quiet else Status.OK,
                              status_reason=QUIET_REASON if quiet else None, raw_score=clip,
                              reliability=0.0 if quiet else 1.0 if full else 0.6, evidence=[summary],
                              model_id=MODEL_ID, score_semantics=SEMANTICS, details={**refs, "series": series})


def build_audio_analyzer(checkpoint: str, device: Optional[str] = None) -> AudioAnalyzer:
    import torch

    from .. import nets
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = nets.load_state(nets.AudioCNN(), checkpoint, dev)
    return AudioAnalyzer(lambda wave: nets.audio_scores(wave, model))
