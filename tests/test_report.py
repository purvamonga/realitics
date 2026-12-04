import json

from realitics.explain import build_engine
from realitics.fusion import aggregate, decide, load_config
from realitics.report import build_error_report, build_report, hash_configs, render_html, write_report
from realitics.report.types import ForensicReport
from realitics.schemas import Evidence, MediaInfo, Modality, ModalityResult, Status

FC = load_config("configs/fusion.yaml")
MEDIA = MediaInfo(path="C:\\clips\\<b>evil</b>.mp4", sha256="ab" * 32, duration_s=10, fps=25, width=640, height=480, has_audio=True)


def sample_report(reason="<script>alert(1)</script>"):
    e = Evidence(id="lipsync-0", modality=Modality.LIPSYNC, type="sync_confidence_low", t_start=4.2, t_end=6.8,
                 measured_value=0.12, threshold=0.3, source_model="syncnet", description_key="lipsync.mismatch")
    r = ModalityResult(modality=Modality.LIPSYNC, status=Status.DEGRADED, status_reason=reason, raw_score=0.12,
                       reliability=0.7, evidence=[e], score_semantics="higher = more in sync")
    agg = aggregate([r], 10, FC.aggregation)
    d = decide([r], FC.decision)
    ex = build_engine(root=".").explain([e], d)
    return build_report(MEDIA, ["short clip"], [r], agg, d, ex, FC.decision.expected_modalities, "abc", {"ingest": 0.1})


def test_report_roundtrips_through_json():
    r = sample_report()
    back = ForensicReport.model_validate_json(r.model_dump_json())
    assert back.status == "complete" and back.decision.label.value == "UNCERTAIN" and back.timeline[0].evidence_ids == ["lipsync-0"]
    assert set(m.value for m in r.modalities_not_run) == {"visual", "visual_temporal", "audio"}


def test_error_report_has_no_verdict():
    r = build_error_report("corrupt_media", "bad file")
    assert r.status == "error" and r.decision is None
    h = render_html(r)
    assert "not a verdict" in h and "corrupt_media" in h


def test_html_escapes_untrusted_text_and_shows_the_essentials():
    h = render_html(sample_report())
    assert "<script>alert(1)</script>" not in h and "&lt;script&gt;" in h
    assert "<b>evil</b>" not in h
    assert "UNCERTAIN" in h and "Evidence timeline" in h and "00:04.200" in h and "lipsync-0" in h
    assert "Limitations" in h and "NOT RUN" in h


def test_write_report_creates_both_files(tmp_path):
    j, h = write_report(sample_report(), tmp_path / "out")
    assert json.loads(j.read_text(encoding="utf-8"))["status"] == "complete" and "<!doctype html>" in h.read_text(encoding="utf-8")


def test_config_hash_is_stable_and_sensitive(tmp_path):
    a = tmp_path / "a.yaml"; a.write_text("x: 1")
    h1 = hash_configs([a]); assert h1 == hash_configs([a])
    a.write_text("x: 2"); assert hash_configs([a]) != h1
