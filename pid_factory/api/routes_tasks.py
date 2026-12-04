"""Task factory, artifact retrieval, generation, and validation endpoints."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Query

from pid_factory.api.deps import (
    get_app_settings,
    get_generator,
    get_repository,
    get_validator,
)
from pid_factory.core.config import Settings
from pid_factory.core.exceptions import InvalidRequestError, ResourceNotFoundError
from pid_factory.schemas.task import (
    DifficultyTier,
    GenerateRequest,
    GenerateResponse,
    TaskListResponse,
    TaskRecord,
    TaskSummary,
    TaskType,
    WorldListResponse,
)
from pid_factory.schemas.validation import (
    ValidateRequest,
    ValidationListResponse,
    ValidationReport,
)
from pid_factory.schemas.world import WorldState
from pid_factory.services.generator_service import GeneratorService
from pid_factory.services.repository import TaskRepository
from pid_factory.services.validator_service import ValidatorService

router = APIRouter(prefix="/api", tags=["tasks"])


@router.get("/tasks", response_model=TaskListResponse, summary="List generated tasks")
async def list_tasks(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    batch_id: str | None = Query(default=None, max_length=80),
    difficulty: DifficultyTier | None = Query(default=None),
    task_type: TaskType | None = Query(default=None),
    repository: TaskRepository = Depends(get_repository),
) -> TaskListResponse:
    total, items = await asyncio.to_thread(
        repository.list_tasks,
        limit=limit,
        offset=offset,
        batch_id=batch_id,
        difficulty=difficulty,
        task_type=task_type,
    )
    return TaskListResponse(total=total, limit=limit, offset=offset, items=items)


@router.get("/tasks/{task_id}", response_model=TaskRecord, summary="Inspect a task")
async def get_task(
    task_id: str,
    repository: TaskRepository = Depends(get_repository),
) -> TaskRecord:
    return await asyncio.to_thread(repository.get_task, task_id)


@router.post(
    "/generate",
    response_model=GenerateResponse,
    status_code=201,
    summary="Generate synthetic worlds, images and verified tasks",
)
async def generate(
    payload: GenerateRequest,
    settings: Settings = Depends(get_app_settings),
    generator: GeneratorService = Depends(get_generator),
    repository: TaskRepository = Depends(get_repository),
) -> GenerateResponse:
    if payload.worlds > settings.max_worlds_per_request:
        raise InvalidRequestError(
            f"worlds exceeds server limit ({settings.max_worlds_per_request})"
        )

    def _generate_and_persist():
        result = generator.generate_batch(payload)
        repository.save_generation(result)
        return result

    result = await asyncio.to_thread(_generate_and_persist)
    summaries: list[TaskSummary] = [task.to_summary() for task in result.tasks]
    return GenerateResponse(
        batch_id=result.batch_id,
        seed=result.seed,
        difficulty=result.difficulty_label,
        world_count=len(result.worlds),
        task_count=len(result.tasks),
        tasks=summaries,
        duration_ms=result.duration_ms,
    )


@router.post(
    "/validate",
    response_model=ValidationReport,
    summary="Run answer verification + targeted mutation test",
)
async def validate(
    payload: ValidateRequest,
    validator: ValidatorService = Depends(get_validator),
) -> ValidationReport:
    return await asyncio.to_thread(validator.validate_task, payload.task_id)


@router.get(
    "/validations",
    response_model=ValidationListResponse,
    summary="List recent validation audits",
)
async def list_validations(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    repository: TaskRepository = Depends(get_repository),
) -> ValidationListResponse:
    total, items = await asyncio.to_thread(
        repository.list_validations, limit=limit, offset=offset
    )
    return ValidationListResponse(total=total, items=items)


@router.get(
    "/validations/{task_id}",
    response_model=ValidationReport,
    summary="Fetch the latest validation report for a task",
)
async def get_validation(
    task_id: str,
    repository: TaskRepository = Depends(get_repository),
) -> ValidationReport:
    report = await asyncio.to_thread(repository.get_validation, task_id)
    if report is None:
        raise ResourceNotFoundError(f"no validation report for task {task_id}")
    return report


@router.get("/worlds", response_model=WorldListResponse, summary="List world states")
async def list_worlds(
    limit: int = Query(default=100, ge=1, le=200),
    repository: TaskRepository = Depends(get_repository),
) -> WorldListResponse:
    total, items = await asyncio.to_thread(repository.list_worlds, limit)
    return WorldListResponse(total=total, items=items)


@router.get(
    "/worlds/{world_id}",
    response_model=WorldState,
    summary="Fetch raw world state",
)
async def get_world(
    world_id: str,
    repository: TaskRepository = Depends(get_repository),
) -> WorldState:
    return await asyncio.to_thread(repository.get_world, world_id)
