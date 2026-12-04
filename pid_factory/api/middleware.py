"""Request-scoped middleware: correlation IDs, timing logs, security headers."""

from __future__ import annotations

import time

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from pid_factory.core.logging import bind_request_id, get_logger, unbind_request_id

logger = get_logger("pid_factory.api")

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
        "connect-src 'self'; font-src 'self' data:"
    ),
}


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id, token = bind_request_id(request.headers.get("X-Request-ID"))
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            for header, value in _SECURITY_HEADERS.items():
                response.headers.setdefault(header, value)
            return response
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            if request.url.path.startswith("/api"):
                logger.info(
                    "request",
                    extra={
                        "event": "http_request",
                        "http_method": request.method,
                        "http_path": request.url.path,
                        "http_status": status,
                        "duration_ms": round(duration_ms, 2),
                    },
                )
            unbind_request_id(token)
