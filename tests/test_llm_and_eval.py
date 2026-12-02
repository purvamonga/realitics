import json

import pytest
import yaml

from realitics.evaluation.faithfulness import evaluate, synthetic_cases
from realitics.explain import build_engine
from realitics.explain.llm_generator import LLMGenerator
from realitics.schemas import Evidence, Modality


def ev(i="e1"):
    return Evidence(id=i, modality=Modality.LIPSYNC, type="sync_drop", t_start=4.2, t_end=6.8,
                    measured_value=0.31, confidence=0.82, source_model="syncnet_ft",
                    description_key="lipsync.mismatch")


def make_engine(tmp_path, transport, monkeypatch, key=True):
    if key:
        monkeypatch.setenv("TEST_LLM_KEY", "k")
    cfg = yaml.safe_load(open("configs/explain.yaml"))
    p = tmp_path / "e.yaml"
    p.write_text(yaml.safe_dump(cfg))
    eng = build_engine(config_path=p.resolve(), root=".")
    gen = LLMGenerator("https://example.invalid/v1", "m", "TEST_LLM_KEY", transport=transport)
    gen.attach_base(eng.fallback)
    eng.generator = gen
    return eng


def reply(findings):
    return lambda url, headers, payload, timeout: {"choices": [{"message": {"content": json.dumps({"findings": findings})}}]}


def test_good_llm_output_is_used(tmp_path, monkeypatch):
    t = reply([{"evidence_id": "e1", "text": "Mouth movement and audio agreed poorly from 4.20 s to 6.80 s (sync score 0.31)."}])
    out = make_engine(tmp_path, t, monkeypatch).explain([ev()])
    assert not out.used_fallback and out.findings[0].text.startswith("Mouth movement")
    assert out.background and out.limitations                       # still verbatim from the KB


def test_hallucinated_number_triggers_fallback(tmp_path, monkeypatch):
    t = reply([{"evidence_id": "e1", "text": "Sync score was 0.05 at 9.90 s."}])
    out = make_engine(tmp_path, t, monkeypatch).explain([ev()])
    assert out.used_fallback and "0.31" in out.findings[0].text


def test_overclaiming_triggers_fallback(tmp_path, monkeypatch):
    t = reply([{"evidence_id": "e1", "text": "This proves the audio is fake."}])
    assert make_engine(tmp_path, t, monkeypatch).explain([ev()]).used_fallback


def test_network_error_falls_back_without_crashing(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("slow")
    out = make_engine(tmp_path, boom, monkeypatch).explain([ev()])
    assert out.used_fallback and any("primary generator failed" in i for i in out.verification_issues)
    assert out.findings


def test_missing_api_key_falls_back(tmp_path, monkeypatch):
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    out = make_engine(tmp_path, reply([]), monkeypatch, key=False).explain([ev()])
    assert out.used_fallback and out.findings


def test_secret_not_in_payload_or_output(tmp_path, monkeypatch):
    seen = {}
    def spy(url, headers, payload, timeout):
        seen["payload"] = json.dumps(payload)
        return {"choices": [{"message": {"content": '{"findings": []}'}}]}
    out = make_engine(tmp_path, spy, monkeypatch).explain([ev()])
    assert "TEST_LLM_KEY" not in seen["payload"] and "Bearer" not in seen["payload"]
    assert "example.invalid" not in out.model_dump_json()


def test_eval_template_baseline_is_clean():
    r = evaluate(build_engine(root="."), synthetic_cases(150))
    assert r["primary_statement_failure_rate"] == 0 and r["final_unverified_statements"] == 0
    assert r["final_finding_coverage"] == 1.0


def test_eval_detects_a_bad_generator(tmp_path, monkeypatch):
    t = reply([{"evidence_id": "e1", "text": "Score 0.99 definitely proves manipulation."}])
    eng = make_engine(tmp_path, t, monkeypatch)
    r = evaluate(eng, [[ev()]] * 10)
    assert r["primary_statement_failure_rate"] > 0 and r["fallback_rate"] == 1.0
    assert r["final_unverified_statements"] == 0 and r["final_finding_coverage"] == 1.0
    assert "unsupported_number" in r["primary_failure_categories"]
