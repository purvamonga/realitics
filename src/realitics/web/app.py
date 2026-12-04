"""Local web dashboard: upload a video, poll the job, read the same report.json the CLI writes.

One analysis runs at a time (the models are not shared between threads). Jobs live in memory and their
files under work/jobs/. Meant for a single user on localhost: there is no authentication.
"""
from __future__ import annotations

import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..pipeline import Pipeline, build_default_pipeline
from ..report import write_report

STATIC = Path(__file__).parent / "static"
KEEP_JOBS = 20


def create_app(root: str = ".", pipeline_factory: Optional[Callable[[], Pipeline]] = None,
               allowed_hosts: tuple[str, ...] = ("localhost", "127.0.0.1")) -> FastAPI:
    app = FastAPI(title="Realitics", docs_url=None, redoc_url=None)
    # rejects other Host headers, so a web page cannot reach this server through DNS rebinding
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    jobs: dict[str, dict] = {}
    pool, lock, cache = ThreadPoolExecutor(max_workers=1), threading.Lock(), {}
    jobs_dir = Path(root) / "work" / "jobs"
    factory = pipeline_factory or (lambda: build_default_pipeline(root=root))

    def pipeline() -> Pipeline:
        with lock:
            if "p" not in cache:
                cache["p"] = factory()
            return cache["p"]

    def run(job_id: str):
        job = jobs[job_id]
        job.update(status="running", started=time.time())
        try:
            d = jobs_dir / job_id
            report = pipeline().run(str(job["video"]), str(d / "media"))
            if report.media_info:
                report.media_info.path = job["name"]          # never expose server paths
            write_report(report, d)
            job.update(status="done", report=report.model_dump(mode="json"))
        except Exception as ex:                               # the page must always get an answer
            job.update(status="failed", error=f"{type(ex).__name__}: {ex}")
        job["finished"] = time.time()

    def get(job_id: str) -> dict:
        if job_id not in jobs:
            raise HTTPException(404, "unknown job")
        return jobs[job_id]

    def prune():
        done = [k for k, v in jobs.items() if v["status"] in ("done", "failed")]
        for k in done[:max(0, len(jobs) - KEEP_JOBS)]:
            shutil.rmtree(jobs_dir / k, ignore_errors=True)
            del jobs[k]

    @app.post("/api/analyze", status_code=202)
    def analyze(video: UploadFile):
        cfg = pipeline().ingest_cfg
        ext = Path(video.filename or "").suffix.lower()
        if ext not in cfg.allowed_extensions:
            raise HTTPException(415, f"unsupported file type; use one of {', '.join(cfg.allowed_extensions)}")
        job_id = uuid.uuid4().hex
        d = jobs_dir / job_id
        d.mkdir(parents=True)
        dest, size, limit = d / f"input{ext}", 0, cfg.max_size_mb * 1024 * 1024
        with open(dest, "wb") as f:
            while chunk := video.file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    f.close()
                    shutil.rmtree(d, ignore_errors=True)
                    raise HTTPException(413, f"file is larger than {cfg.max_size_mb:g} MB")
                f.write(chunk)
        prune()
        jobs[job_id] = {"status": "queued", "video": dest, "name": Path(video.filename).name, "created": time.time()}
        pool.submit(run, job_id)
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def status(job_id: str):
        j = get(job_id)
        end = j.get("finished") or time.time()
        return {"status": j["status"], "name": j["name"], "error": j.get("error"), "report": j.get("report"),
                "elapsed_s": round(end - j.get("started", end), 1)}

    @app.get("/api/jobs/{job_id}/video")
    def video_file(job_id: str):
        return FileResponse(get(job_id)["video"])

    @app.get("/api/jobs/{job_id}/report.{kind}")
    def report_file(job_id: str, kind: str):
        get(job_id)
        path = jobs_dir / job_id / f"report.{kind}"
        if kind not in ("json", "html") or not path.is_file():
            raise HTTPException(404, "no such report")
        return FileResponse(path, filename=f"realitics-report.{kind}")

    @app.get("/api/system")
    def system():
        p = pipeline()
        cal = p.calibration
        return {"analyzers": [a.modality.value for a in p.analyzers],
                "expected": [m.value for m in p.fusion_cfg.decision.expected_modalities],
                "calibration": None if cal is None else cal.model_dump(mode="json")}

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
