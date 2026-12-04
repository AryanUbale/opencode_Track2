"""FastAPI exception handlers producing a stable error envelope."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from pid_factory.core.exceptions import AppError
from pid_factory.core.logging import get_logger, get_request_id, sanitize_text

logger = get_logger("pid_factory.api.errors")


def _envelope(
    *, code: str, message: str, status_code: int, detail: str | None = None
) -> JSONResponse:
    payload: dict = {
        "error": {
            "code": code,
            "message": sanitize_text(message, limit=300),
            "request_id": get_request_id(),
        }
    }
    if detail:
        payload["error"]["detail"] = sanitize_text(detail, limit=500)
    return JSONResponse(status_code=status_code, content=payload)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        return _envelope(
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
            detail=exc.detail,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = []
        for error in exc.errors()[:8]:
            location = ".".join(str(part) for part in error.get("loc", ()))
            errors.append(f"{location}: {error.get('msg', 'invalid value')}")
        return _envelope(
            code="validation_error",
            message="Request validation failed.",
            status_code=422,
            detail="; ".join(errors),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _envelope(
            code="http_error",
            message=str(exc.detail) if exc.detail else "HTTP error",
            status_code=exc.status_code,
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled application error")
        return _envelope(
            code="internal_error",
            message="An internal error occurred. Use the request ID to locate server logs.",
            status_code=500,
        )
