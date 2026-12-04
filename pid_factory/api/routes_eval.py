"""VLM evaluation, provider discovery and benchmark result endpoints."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Header, Query

from pid_factory.api.deps import get_evaluator, get_repository
from pid_factory.schemas.evaluation import (
    DifficultyTier,
    EvaluateRequest,
    EvaluateResponse,
    EvaluationBatchListResponse,
    EvaluationMode,
    ProviderListResponse,
    ResultsResponse,
)
from pid_factory.schemas.task import TaskType
from pid_factory.services.evaluator_service import EvaluatorService
from pid_factory.services.repository import TaskRepository

router = APIRouter(prefix="/api", tags=["evaluation"])


@router.get(
    "/providers",
    response_model=ProviderListResponse,
    summary="List VLM providers and configuration status",
)
async def list_providers(
    evaluator: EvaluatorService = Depends(get_evaluator),
) -> ProviderListResponse:
    return await asyncio.to_thread(evaluator.list_providers)


@router.post(
    "/evaluate",
    response_model=EvaluateResponse,
    summary="Benchmark selected tasks in vision or blind mode",
)
async def evaluate(
    payload: EvaluateRequest,
    x_provider_api_key: str | None = Header(
        default=None,
        alias="X-Provider-Api-Key",
        description="Optional runtime provider key. Never logged or persisted.",
        include_in_schema=False,
    ),
    evaluator: EvaluatorService = Depends(get_evaluator),
) -> EvaluateResponse:
    return await evaluator.evaluate(payload, provider_api_key=x_provider_api_key)


@router.get(
    "/results",
    response_model=ResultsResponse,
    summary="Query persisted benchmark results",
)
async def list_results(
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    provider: str | None = Query(default=None, max_length=40),
    mode: EvaluationMode | None = Query(default=None),
    difficulty: DifficultyTier | None = Query(default=None),
    task_type: TaskType | None = Query(default=None),
    repository: TaskRepository = Depends(get_repository),
) -> ResultsResponse:
    total, summary, items = await asyncio.to_thread(
        repository.get_results,
        limit=limit,
        offset=offset,
        provider=provider,
        mode=mode,
        difficulty=difficulty,
        task_type=task_type,
    )
    return ResultsResponse(
        total=total, limit=limit, offset=offset, summary=summary, results=items
    )


@router.get(
    "/evaluations",
    response_model=EvaluationBatchListResponse,
    summary="List persisted evaluation batches",
)
async def list_evaluations(
    limit: int = Query(default=20, ge=1, le=100),
    repository: TaskRepository = Depends(get_repository),
) -> EvaluationBatchListResponse:
    batches = await asyncio.to_thread(repository.list_evaluation_batches, limit)
    return EvaluationBatchListResponse(total=len(batches), items=batches)
