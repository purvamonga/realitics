"""Web API: upload, poll, fetch report and video; reject bad input."""
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from realitics.report import build_error_report  # noqa: E402
from realitics.web.app import create_app  # noqa: E402


class FakePipeline:
    class ingest_cfg:
        allowed_extensions = [".mp4"]
        max_size_mb = 0.001
    calibration, analyzers = None, []

    class fusion_cfg:
        class decision:
            expected_modalities = []

    def run(self, video, work):
        return build_error_report("corrupt_media", "not a video")


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(str(tmp_path), FakePipeline, allowed_hosts=("testserver",)))


def test_upload_poll_and_download(client):
    job = client.post("/api/analyze", files={"video": ("../../evil.mp4", b"abc", "video/mp4")})
    assert job.status_code == 202
    jid = job.json()["job_id"]
    for _ in range(100):
        s = client.get(f"/api/jobs/{jid}").json()
        if s["status"] in ("done", "failed"):
            break
        time.sleep(0.02)
    assert s["status"] == "done" and s["name"] == "evil.mp4" and s["report"]["decision"] is None
    assert client.get(f"/api/jobs/{jid}/video").content == b"abc"
    assert client.get(f"/api/jobs/{jid}/report.json").status_code == 200
    assert client.get(f"/api/jobs/{jid}/report.py").status_code == 404
    assert "Realitics" in client.get("/").text


def test_rejects_bad_input_and_foreign_hosts(client):
    assert client.post("/api/analyze", files={"video": ("a.exe", b"x")}).status_code == 415
    assert client.post("/api/analyze", files={"video": ("a.mp4", b"x" * 5000)}).status_code == 413
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/system", headers={"host": "attacker.example"}).status_code == 400
