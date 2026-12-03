"""Deterministic research retrieval: Evidence -> ResearchContext, from claim metadata only.

Selection uses description_keys, modality and evidence_type; nothing else. Evidence scores
(measured_value, threshold, confidence) are ignored, so retrieval never treats a model score as a
probability or derives conditions from it. Retrieved claims are context, not votes.

Ranking inside each list (SUPPORT / LIMITATION / other), in order of precedence:
  1. weak sources (premise, future work, second-hand, speculation; research_kb.SOURCE_BASIS) rank below
     every non-weak claim, when a basis map is given,
  2. the claim's modality is the evidence's own modality (e.g. audio for audio.synthetic_speech),
  3. source strength: measured > stated,
  4. the claim is more specific (fewer description_keys),
  5. claim id (alphabetical), so results are stable.
"""
from __future__ import annotations

from .research_kb import SOURCE_BASIS, STRENGTH_ORDER
from .types import ClaimType, ResearchClaim, ResearchContext, RetrievedClaim
from ..schemas import Evidence

# Evidence.description_key -> research description_keys it may draw on.
KEY_MAP: dict[str, tuple[str, ...]] = {
    "visual_temporal.fake_score": ("visual.face_artifact", "temporal.instability"),   # combined model
    "audio.synthetic_speech": ("audio.synthetic_speech",),
    "lipsync.sync_confidence": ("lipsync.mismatch",),
    # keys already used by research claims map to themselves
    "visual.face_artifact": ("visual.face_artifact",),
    "temporal.instability": ("temporal.instability",),
    "lipsync.mismatch": ("lipsync.mismatch",),
}
# Keyless claims about synchronization are also relevant to sync evidence.
SYNC_KEYS = {"lipsync.sync_confidence", "lipsync.mismatch"}
SYNC_MODALITIES = {"lipsync", "cross_modal"}

# research description_key -> the claim modality that counts as a direct match
DIRECT_MODALITY = {"visual.face_artifact": "visual", "temporal.instability": "temporal",
                   "audio.synthetic_speech": "audio", "lipsync.mismatch": "lipsync"}


class ResearchRetriever:
    def __init__(self, claims: list[ResearchClaim], basis: dict[str, str] | None = None):
        ids = [c.id for c in claims]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate research claim ids")
        self.claims = sorted(claims, key=lambda c: c.id)
        self.basis = basis                   # claim id -> source basis; None = no strength ranking

    def _matches(self, claim: ResearchClaim, key: str, research_keys: tuple[str, ...]) -> list[str]:
        via = [f"description_key:{k}" for k in research_keys if k in claim.description_keys]
        if key in SYNC_KEYS and claim.modality in SYNC_MODALITIES and "sync" in claim.evidence_type:
            via.append(f"evidence_type:{claim.evidence_type}")
        return via

    def retrieve(self, evidence: Evidence) -> ResearchContext:
        key = evidence.description_key
        research_keys = KEY_MAP.get(key)
        ctx = ResearchContext(evidence_id=evidence.id, evidence_key=key, research_keys=list(research_keys or ()))
        if research_keys is None:
            ctx.unmapped_reason = f"no research mapping for evidence key {key!r}"
            return ctx
        direct = {DIRECT_MODALITY[k] for k in research_keys if k in DIRECT_MODALITY}
        ranked = []
        for c in self.claims:
            via = self._matches(c, key, research_keys)
            if not via:
                continue
            is_direct = c.modality in direct
            basis = self.basis.get(c.id) if self.basis else None
            strength = SOURCE_BASIS.get(basis) if basis else None
            reason = (f"modality {c.modality} ({'direct' if is_direct else 'indirect'}); "
                      + (f"source {strength} ({basis}); " if strength else "")
                      + f"{len(c.description_keys)} description key(s); id {c.id}")
            ranked.append(((strength == "weak", not is_direct, STRENGTH_ORDER.get(strength, 0),
                            len(c.description_keys), c.id),
                           RetrievedClaim(claim=c, matched_via=via, rank_reason=reason, overlap_group=c.evidence_type,
                                          source_basis=basis, source_strength=strength)))
        ranked.sort(key=lambda r: r[0])
        for _, rc in ranked:
            t = rc.claim.claim_type
            (ctx.support if t is ClaimType.SUPPORT else ctx.limitation if t is ClaimType.LIMITATION
             else ctx.other).append(rc)
        ctx.distinct_support_points = len({r.overlap_group for r in ctx.support})
        ctx.distinct_limitation_points = len({r.overlap_group for r in ctx.limitation})
        return ctx

    def retrieve_all(self, evidence: list[Evidence]) -> dict[str, ResearchContext]:
        return {e.id: self.retrieve(e) for e in evidence}
