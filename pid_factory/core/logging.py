"""Structured JSON logging with request-id propagation and secret redaction."""

from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

_REQUEST_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)

_SECRET_PATTERNS = (
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
    re.compile(r"\bsk-[0-9A-Za-z_\-]{16,}\b"),
    re.compile(r"\bsk-or-v1-[0-9A-Za-z_\-]{16,}\b"),
    re.compile(r"(?i)(api[_-]?key[\"'\s:=]+)([0-9A-Za-z_\-]{8,})"),
)


def new_request_id() -> str:
    return set_request_id(None)


def set_request_id(value: str | None) -> str:
    import uuid

    request_id = value or f"req_{uuid.uuid4().hex[:16]}"
    _REQUEST_ID.set(request_id)
    return request_id


def bind_request_id(value: str | None) -> tuple[str, contextvars.Token[str | None]]:
    """Bind an ID to the current context and return the reset token."""
    import uuid

    request_id = value or f"req_{uuid.uuid4().hex[:16]}"
    token = _REQUEST_ID.set(request_id)
    return request_id, token


def unbind_request_id(token: contextvars.Token[str | None]) -> None:
    _REQUEST_ID.reset(token)


def get_request_id() -> str | None:
    return _REQUEST_ID.get()


def reset_request_id(token: contextvars.Token[str | None]) -> None:
    _REQUEST_ID.reset(token)


def sanitize_text(value: str, *, limit: int = 500) -> str:
    """Remove any accidental credential material from log/client-facing text."""
    cleaned = value
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("***REDACTED***", cleaned)
    cleaned = cleaned.replace("\r", " ").replace("\n", " ")
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3] + "..."
    return cleaned


class JsonFormatter(logging.Formatter):
    """Minimal, predictable JSON log lines suitable for container aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "service": "pid-factory",
        }
        request_id = get_request_id()
        if request_id:
            payload["request_id"] = request_id

        for key in (
            "duration_ms",
            "http_method",
            "http_path",
            "http_status",
            "event",
            "task_id",
            "provider",
            "mode",
            "worlds",
            "tasks",
        ):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value

        if record.exc_info:
            # Stack traces stay server-side but are still useful in logs.
            payload["exception"] = sanitize_text(
                self.formatException(record.exc_info), limit=4000
            )
        return json.dumps(payload, default=str, ensure_ascii=True)


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        request_id = get_request_id() or "-"
        base = (
            f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} "
            f"[{request_id}] {record.name}: {record.getMessage()}"
        )
        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)
        return base


_configured = False


def configure_logging(level: str = "INFO", *, json_logs: bool = True) -> None:
    global _configured
    if _configured:
        logging.getLogger().setLevel(level)
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if json_logs else ConsoleFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    # Uvicorn installs its own handlers; make them flow through ours.
    for noisy in ("uvicorn.access", "uvicorn.error"):
        logger = logging.getLogger(noisy)
        logger.handlers.clear()
        logger.propagate = True
    _configured = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
