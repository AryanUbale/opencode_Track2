"""Uvicorn entrypoint for the P&ID Visual Task Factory Web Studio."""

from __future__ import annotations

from pid_factory.api.app import create_app

app = create_app()


if __name__ == "__main__":
    import uvicorn

    from pid_factory.core.config import get_settings

    settings = get_settings()
    uvicorn.run(
        "app:app",
        host=settings.host,
        port=settings.port,
        reload=not settings.is_production,
        log_config=None,
    )
