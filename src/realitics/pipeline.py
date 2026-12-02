"""End-to-end runner: ingest -> preprocess -> faces -> analyzers -> aggregate -> decide -> explain -> report.
Every component is injected, so stages can be swapped or faked. Never raises for bad input."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .analyzers.base import Analyzer
from .analyzers.context import AnalysisContext
from .explain import ExplanationEngine
from .faces import analyze_faces
from .faces.types import FacesConfig
from .fusion import aggregate, decide
from .fusion.types import FusionConfig
from .ingest import ingest
from .ingest.types import IngestConfig
from .preprocess import prepare
from .preprocess.types import PreprocessConfig
from .report import build_error_report, build_report, hash_configs
from .report.types import ForensicReport
from .schemas import ModalityResult, Status


@dataclass
class Pipeline:
    ingest_cfg: IngestConfig
    pre_cfg: PreprocessConfig
    faces_cfg: FacesConfig
    fusion_cfg: FusionConfig
    detector: Any
    frame_source_factory: Callable[[str], Any]
    explainer: ExplanationEngine
    analyzers: list[Analyzer] = field(default_factory=list)
    config_paths: list[str] = field(default_factory=list)
    ingest_runner: Any = None
    preprocess_runner: Any = None
    resizer: Any = None

    def run(self, video_path: str, work_dir: str) -> ForensicReport:
        t, timings = time.perf_counter(), {}
        chash = hash_configs(self.config_paths) if self.config_paths else ""

        def lap(name):
            nonlocal t
            now = time.perf_counter(); timings[name] = round(now - t, 3); t = now

        kw = {"runner": self.ingest_runner} if self.ingest_runner else {}
        ing = ingest(video_path, self.ingest_cfg, **kw); lap("ingest")
        if not ing.ok:
            return build_error_report(ing.error_code, ing.error_message, config_hash=chash, timings=timings)
        kw = {"runner": self.preprocess_runner} if self.preprocess_runner else {}
        pre = prepare(ing, work_dir, self.pre_cfg, **kw); lap("preprocess")
        if not pre.ok:
            return build_error_report(pre.error_code, pre.error_message, pre.warnings, ing.media, chash, timings)
        warnings = list(pre.warnings)

        source = self.frame_source_factory(video_path)
        fkw = {"resizer": self.resizer} if self.resizer else {}
        faces = analyze_faces(pre.prepared, source, self.detector, self.faces_cfg, **fkw); lap("faces")
        warnings += faces.warnings
        if not faces.ok:
            warnings.append(f"face analysis unavailable: {faces.error_message}")
        ctx = AnalysisContext(prepared=pre.prepared, frame_source=source,
                              faces=faces.analysis if faces.ok else None, face_error=faces.error_message)

        results: list[ModalityResult] = []
        for a in self.analyzers:
            try:
                results.append(a.analyze(ctx))
            except Exception as ex:                      # one broken analyzer must not sink the report
                results.append(ModalityResult(modality=a.modality, status=Status.UNAVAILABLE,
                                              status_reason=f"analyzer error: {type(ex).__name__}: {ex}"))
        lap("analyzers")

        media = ing.media
        agg = aggregate(results, media.duration_s, self.fusion_cfg.aggregation); lap("aggregate")
        multi = bool(faces.ok and faces.analysis.ambiguous)
        decision = decide(results, self.fusion_cfg.decision, multiple_faces=multi); lap("decide")
        evidence = [e for r in results for e in r.evidence]
        explanation = self.explainer.explain(evidence, decision); lap("explain")
        return build_report(media, warnings, results, agg, decision, explanation,
                            self.fusion_cfg.decision.expected_modalities, chash, timings)


def build_default_pipeline(root: str = ".", lipsync: bool = False) -> Pipeline:
    """Production wiring from the configs/ folder. Needs OpenCV (+ torch and the Wav2Lip clone for lipsync)."""
    from pathlib import Path

    from .explain import build_engine
    from .faces import build_detector
    from .faces import load_config as load_faces
    from .fusion import load_config as load_fusion
    from .ingest import load_config as load_ingest
    from .preprocess import OpenCVFrameSource
    from .preprocess import load_config as load_pre
    r = Path(root)
    names = ["ingest", "preprocess", "faces", "fusion", "explain", "explain_templates"]
    paths = [str(r / "configs" / f"{n}.yaml") for n in names]
    faces_cfg = load_faces(r / "configs/faces.yaml")
    analyzers: list[Analyzer] = []
    if lipsync:
        from .analyzers.lipsync import build_lipsync_analyzer
        analyzers.append(build_lipsync_analyzer(str(r / "configs/lipsync.yaml"), str(r / "configs/faces.yaml")))
        paths.append(str(r / "configs/lipsync.yaml"))
    return Pipeline(load_ingest(r / "configs/ingest.yaml"), load_pre(r / "configs/preprocess.yaml"), faces_cfg,
                    load_fusion(r / "configs/fusion.yaml"), build_detector(faces_cfg.detector), OpenCVFrameSource,
                    build_engine(root=root), analyzers, paths)
