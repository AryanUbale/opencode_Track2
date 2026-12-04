"""FastAPI application factory with dependency-injected service container."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pid_factory.api.errors import register_exception_handlers
from pid_factory.api.middleware import RequestContextMiddleware
from pid_factory.api.routes_auth import router as auth_router
from pid_factory.api.routes_eval import router as eval_router
from pid_factory.api.routes_health import router as health_router
from pid_factory.api.routes_tasks import router as tasks_router
from pid_factory.api.routes_ws import router as ws_router
from pid_factory.core.config import Settings, get_settings
from pid_factory.core.logging import configure_logging, get_logger
from pid_factory.services.artifact_store import ArtifactStore
from pid_factory.services.evaluator_service import EvaluatorService
from pid_factory.services.generator_service import GeneratorService
from pid_factory.services.renderer import PidRenderer
from pid_factory.services.repository import TaskRepository
from pid_factory.services.validator_service import ValidatorService

logger = get_logger("pid_factory.api")

logger = get_logger("pid_factory.api")

DESCRIPTION = """
Deterministic synthetic **P&ID visual reasoning task factory**.

* Seeded `networkx` world synthesis and orthogonal Pillow schematics.
* Four task types with symbolic, LLM-free ground truth.
* Mutation-tested validation and blind/vision VLM benchmarking.
* Offline simulator for keyless runs; real keys are read from the environment
  or an `X-Provider-Api-Key` request header and are never persisted.
""".strip()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_logs=settings.log_json)
    settings.static_dir.mkdir(parents=True, exist_ok=True)

    store = ArtifactStore(settings.artifact_root)

    if settings.use_database:
        from pid_factory.services.database_repository import DatabaseRepository
        repository = DatabaseRepository(settings)
    else:
        repository = TaskRepository(store)

    renderer = PidRenderer(settings.font_path)
    generator = GeneratorService(renderer, max_worlds=settings.max_worlds_per_request)
    validator = ValidatorService(repository, renderer)
    evaluator = EvaluatorService(settings, repository)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        logger.info(
            "application startup",
            extra={"event": "startup", "tasks": len(repository.all_tasks())},
        )
        yield
        logger.info("application shutdown", extra={"event": "shutdown"})

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=DESCRIPTION,
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.store = store
    application.state.repository = repository
    application.state.renderer = renderer
    application.state.generator = generator
    application.state.validator = validator
    application.state.evaluator = evaluator

    application.add_middleware(RequestContextMiddleware)
    if settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-Provider-Api-Key", "X-Request-ID"],
            expose_headers=["X-Request-ID"],
        )

    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(auth_router)
    application.include_router(ws_router)
    application.include_router(tasks_router)
    application.include_router(eval_router)

    application.mount(
        "/artifacts",
        StaticFiles(directory=str(settings.artifact_root)),  # type: ignore[arg-type]
        name="artifacts",
    )
    application.mount(
        "/static",
        StaticFiles(directory=str(settings.static_dir)),  # type: ignore[arg-type]
        name="static",
    )

    @application.get("/", include_in_schema=False)
    async def index(request: Request):
        index_file: Path = settings.static_dir / "index.html"
        if not index_file.is_file():
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "code": "ui_unavailable",
                        "message": "Web Studio asset is missing from the container.",
                        "request_id": request.headers.get("X-Request-ID"),
                    }
                },
            )
        return FileResponse(
            index_file,
            media_type="text/html",
            headers={"Cache-Control": "no-cache"},
        )

    return application
