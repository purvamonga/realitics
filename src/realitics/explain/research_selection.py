"""Reduce a ResearchContext to a concise, diverse set of claims for explanation.

For SUPPORT and LIMITATION separately, walking the retriever's ranked list (its order already encodes
direct modality, then specificity, then id):
  0. coverage (only for evidence keys in COVERAGE): for each required claim modality that has an
     eligible claim, take its highest-ranked claim, preferring one whose overlap group is not yet
     represented. No coverage is forced for a modality with no eligible claim;
  1. take the highest-ranked claim of each overlap group not yet represented, up to the limit;
  2. only if the limit is not reached and every remaining candidate repeats an already-represented
     group, fill with the next-ranked repeats, flagged repeats_overlap_group=True.
Deterministic, uses no evidence scores, and selects context only: claims never vote.
METHOD / DATASET / BACKGROUND claims are not selected here.
"""
from __future__ import annotations

from .types import ResearchContext, RetrievedClaim, SelectedClaim, SelectedResearchContext

# Evidence keys whose selection must cover several research modalities (combined models).
COVERAGE: dict[str, tuple[str, ...]] = {
    "visual_temporal.fake_score": ("visual", "temporal"),
}


def _select(ranked: list[RetrievedClaim], limit: int, cover: tuple[str, ...] = ()) -> list[SelectedClaim]:
    n, picked, seen = len(ranked), {}, set()

    def take(i, rc, reason, repeat=False):
        seen.add(rc.overlap_group)
        picked[i] = SelectedClaim(retrieved=rc, candidate_rank=i, repeats_overlap_group=repeat,
                                  selection_reason=f"rank {i} of {n}; {reason}")

    for modality in cover:                                   # pass 0: modality coverage
        if len(picked) == limit:
            break
        mine = [(i, rc) for i, rc in enumerate(ranked, start=1) if rc.claim.modality == modality and i not in picked]
        if not mine:
            continue                                         # no eligible claim: coverage not forced
        fresh = [(i, rc) for i, rc in mine if rc.overlap_group not in seen]
        i, rc = (fresh or mine)[0]
        take(i, rc, f"highest-ranked {modality} claim, selected to cover {modality} research"
                    + ("" if fresh else f"; overlap group {rc.overlap_group!r} already represented"),
             repeat=not fresh)
    for i, rc in enumerate(ranked, start=1):                 # pass 1: one claim per overlap group
        if len(picked) == limit:
            break
        if i not in picked and rc.overlap_group not in seen:
            take(i, rc, f"highest-ranked claim for overlap group {rc.overlap_group!r}")
    for i, rc in enumerate(ranked, start=1):                 # pass 2: repeats, only if no new group is left
        if len(picked) == limit:
            break
        if i not in picked:
            take(i, rc, f"overlap group {rc.overlap_group!r} already represented and no unrepresented group "
                        "remained (same point, not independent confirmation)", repeat=True)
    return [picked[i] for i in sorted(picked)]


def select_context(ctx: ResearchContext, max_support: int = 3, max_limitation: int = 3) -> SelectedResearchContext:
    cover = COVERAGE.get(ctx.evidence_key, ())
    return SelectedResearchContext(
        evidence_id=ctx.evidence_id, evidence_key=ctx.evidence_key, research_keys=list(ctx.research_keys),
        support=_select(ctx.support, max_support, cover), limitation=_select(ctx.limitation, max_limitation, cover),
        support_candidates=len(ctx.support), limitation_candidates=len(ctx.limitation),
        unmapped_reason=ctx.unmapped_reason)
