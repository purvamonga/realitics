"""Shared analyzer interface. Analyzers must not import each other."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..schemas import Modality, ModalityResult
from .context import AnalysisContext


class Analyzer(ABC):
    modality: Modality

    @abstractmethod
    def analyze(self, ctx: AnalysisContext) -> ModalityResult:
        """Return a ModalityResult. Must return status UNAVAILABLE with a reason (not raise)
        when the modality cannot be analyzed."""
