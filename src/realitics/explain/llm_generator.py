"""Optional LLM generator for finding sentences, via any OpenAI-compatible chat endpoint
(many free/open-model providers expose one). Provider, model and URL come from config.

Safety model: the LLM only *words* findings from pre-formatted facts. Background and
limitation text always comes verbatim from the knowledge base (via the template base).
Every sentence is still checked by the verifier; on any failure the engine falls back."""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Callable

from ..schemas import Evidence
from .generator import GENERATORS, TemplateGenerator, _fields
from .types import KBNote, Statement

SYSTEM = (
    "You rewrite measurements as short, neutral sentences for a forensic report. "
    "Use ONLY the facts provided. Copy every number exactly as given, with the same decimals. "
    "Do not add facts, causes, or conclusions. Never say a video is fake or real, and never use words "
    "like 'proves' or 'definitely'. Use hedged wording such as 'consistent with'. "
    'Reply with JSON only: {"findings":[{"evidence_id":"<id>","text":"<one sentence>"}]}'
)

Transport = Callable[[str, dict, dict, float], dict]


def _http_post(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:      # noqa: S310 (https URL from config)
        return json.loads(r.read().decode())


class LLMGenerator:
    def __init__(self, base_url: str, model: str, api_key_env: str, timeout_s: float = 30,
                 temperature: float = 0.0, max_tokens: int = 800, transport: Transport | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key_env = model, api_key_env
        self.timeout, self.temperature, self.max_tokens = timeout_s, temperature, max_tokens
        self.transport = transport or _http_post
        self.base: TemplateGenerator | None = None

    def attach_base(self, base: TemplateGenerator) -> None:
        self.base = base

    def _facts(self, evidence: list[Evidence]) -> str:
        rows = []
        for e in evidence:
            f = _fields(e)
            rows.append({"evidence_id": e.id, "analysis": f["modality"], "finding_type": e.description_key,
                         "from_s": f["t_start"], "to_s": f["t_end"], "score": f["measured_value"],
                         "confidence_text": f["confidence_text"]})
        return json.dumps(rows)

    def _call(self, evidence: list[Evidence]) -> list[dict]:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"environment variable {self.api_key_env} is not set")
        payload = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                   "messages": [{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": self._facts(evidence)}]}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        content = self.transport(self.url, headers, payload, self.timeout)["choices"][0]["message"]["content"]
        start, end = content.find("{"), content.rfind("}")
        return json.loads(content[start:end + 1])["findings"]

    def generate(self, evidence: list[Evidence], retrieved: dict[str, list[KBNote]],
                 global_notes: list[KBNote]) -> list[Statement]:
        assert self.base is not None, "attach_base() was not called"
        base_stmts = self.base.generate(evidence, retrieved, global_notes)
        if not evidence:
            return base_stmts
        known = {e.id for e in evidence}
        said = {}
        for item in self._call(evidence):
            eid = str(item["evidence_id"])
            if eid in known and eid not in said:
                said[eid] = Statement(text=str(item["text"]).strip(), kind="finding", evidence_ids=[eid])
        out: list[Statement] = []
        base_findings = {s.evidence_ids[0]: s for s in base_stmts if s.kind == "finding"}
        for e in evidence:                                   # keep evidence order; template if LLM skipped one
            out.append(said.get(e.id, base_findings[e.id]))
        return out + [s for s in base_stmts if s.kind != "finding"]


GENERATORS["llm"] = LLMGenerator
