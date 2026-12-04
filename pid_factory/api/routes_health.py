"""Liveness and readiness probes."""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter(tags=["health"])

_STARTED_AT = time.time()


@router.get("/healthz", summary="Liveness probe")
async def healthz(request: Request) -> dict:
    settings = request.app.state.settings
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "uptime_s": round(time.time() - _STARTED_AT, 2),
        "timestamp": datetime.now(UTC).isoformat(),
    }


@router.get("/readyz", summary="Readiness probe")
async def readyz(request: Request) -> JSONResponse:
    store = request.app.state.repository.store
    checks = {
        "artifact_root": str(store.root),
        "writable": os.access(store.root, os.W_OK),
        "task_count": len(request.app.state.repository.all_tasks()),
    }
    ready = bool(checks["writable"])
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "not_ready", **checks},
    )
