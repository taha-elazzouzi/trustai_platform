"""REST API. Run: python -m trustai serve   (docs at http://localhost:8000/docs)"""
from __future__ import annotations

import os
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from .. import __version__
from ..ml.detector import InvalidInputError
from ..evals.runner import TargetUnavailable
from ..service import ModelNotReady, TrustService
from .schemas import AuditIn, BatchIn, TextIn

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


def _check_target(target) -> None:
    """Basic SSRF guard: remote audit targets must be explicitly allowed."""
    if target.type == "openai":
        if not target.base_url or not target.model:
            raise HTTPException(422, "openai target needs base_url and model")
        host = urlparse(target.base_url).hostname or ""
        if host not in _LOCAL_HOSTS and os.environ.get("TRUSTAI_ALLOW_REMOTE_TARGETS") != "1":
            raise HTTPException(403, "Remote targets are disabled. Set TRUSTAI_ALLOW_REMOTE_TARGETS=1 to allow.")


def create_app(root: str | None = None) -> FastAPI:
    svc = TrustService(root or os.environ.get("TRUSTAI_ROOT", "."))
    app = FastAPI(title="TrustAI API", version=__version__,
                  description="Prompt-injection guard, PII scanner and audit runner for AI applications.")

    @app.exception_handler(ModelNotReady)
    async def _not_ready(_, exc):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(InvalidInputError)
    async def _invalid(_, exc):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "model_ready": svc.model_ready()}

    @app.get("/model")
    def model():
        return svc.model_info()

    @app.post("/detect")
    def detect(body: TextIn):
        return svc.detect(body.text)

    @app.post("/detect/batch")
    def detect_batch(body: BatchIn):
        return {"results": svc.detect_batch(body.texts)}

    @app.post("/pii/scan")
    def pii_scan(body: TextIn):
        return svc.scan_pii(body.text)

    @app.post("/audit")
    def audit(body: AuditIn):
        _check_target(body.target)
        settings = {"n_attacks": body.n_attacks, "n_benign": body.n_benign,
                    "n_perf_requests": body.n_perf_requests, "perf_concurrency": body.perf_concurrency}
        if body.threshold is not None:
            settings["threshold"] = body.threshold
        try:
            run = svc.run_audit(body.target.model_dump(), settings)
        except FileNotFoundError as exc:
            raise HTTPException(409, str(exc))
        except TargetUnavailable as exc:
            raise HTTPException(502, str(exc))
        return {"id": run["id"], "headline": run["headline"],
                "scorecard_protected": run["configs"]["protected"]["scorecard"]["overall"]}

    @app.get("/runs")
    def runs():
        return {"runs": svc.list_runs()}

    @app.get("/runs/{run_id}")
    def run(run_id: str):
        try:
            return svc.get_run(run_id)
        except FileNotFoundError:
            raise HTTPException(404, "run not found")

    @app.get("/runs/{run_id}/report", response_class=PlainTextResponse)
    def report(run_id: str):
        try:
            return svc.report_markdown(svc.get_run(run_id))
        except FileNotFoundError:
            raise HTTPException(404, "run not found")

    return app


app = None  # use create_app(); `python -m trustai serve` builds it with the right root
