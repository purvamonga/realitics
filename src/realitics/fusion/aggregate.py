"""Stage 6: evidence aggregation. Evidence records stay intact (explanations cite them); this adds the
merged timeline, persistence per modality and cross-modal co-occurrence."""
from __future__ import annotations

from pathlib import Path

import yaml

from ..schemas import Evidence, Modality, ModalityResult
from .types import (Aggregation, AggregationConfig, CoOccurrence, FusionConfig, Persistence, TimelineEntry)


def load_config(path: str | Path = "configs/fusion.yaml") -> FusionConfig:
    return FusionConfig(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _union_length(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a; end = b
        elif b > end:
            total += b - end; end = b
    return total


def aggregate(results: list[ModalityResult], media_duration_s: float, cfg: AggregationConfig) -> Aggregation:
    groups: dict[tuple[Modality, str], list[Evidence]] = {}
    for r in results:
        for e in r.evidence:
            groups.setdefault((e.modality, e.description_key), []).append(e)

    raw: list[dict] = []
    for (mod, key), evs in groups.items():
        cur = None
        for e in sorted(evs, key=lambda x: (x.t_start, x.t_end, x.id)):
            if cur and e.t_start - cur["t_end"] <= cfg.merge_gap_s:
                cur["t_end"] = max(cur["t_end"], e.t_end)
                cur["ids"].append(e.id); cur["vals"].append(e.measured_value)
            else:
                if cur: raw.append(cur)
                cur = dict(modality=mod, key=key, t_start=e.t_start, t_end=e.t_end, ids=[e.id], vals=[e.measured_value])
        if cur: raw.append(cur)
    raw.sort(key=lambda d: (d["t_start"], d["modality"].value, d["key"]))
    timeline = [TimelineEntry(id=f"ev-{k}", modality=d["modality"], description_key=d["key"], t_start=d["t_start"],
                              t_end=d["t_end"], evidence_ids=d["ids"], min_value=min(d["vals"]),
                              max_value=max(d["vals"])) for k, d in enumerate(raw)]

    persistence: dict[Modality, Persistence] = {}
    for mod in {t.modality for t in timeline}:
        mine = [t for t in timeline if t.modality == mod]
        affected = _union_length([(t.t_start, t.t_end) for t in mine])
        persistence[mod] = Persistence(
            n_events=len(mine), affected_s=affected, longest_event_s=max(t.t_end - t.t_start for t in mine),
            affected_fraction=min(1.0, affected / media_duration_s) if media_duration_s > 0 else 0.0)

    co = []
    for i, a in enumerate(timeline):
        for b in timeline[i + 1:]:
            if a.modality != b.modality and a.t_start <= b.t_end and b.t_start <= a.t_end:
                co.append(CoOccurrence(entry_ids=[a.id, b.id], modalities=sorted({a.modality, b.modality}, key=lambda m: m.value),
                                       t_start=max(a.t_start, b.t_start), t_end=min(a.t_end, b.t_end)))
    return Aggregation(timeline=timeline, persistence=persistence, co_occurrences=co)
