"""Evaluation contracts for vision / blind VLM benchmarking."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pid_factory.schemas.task import DifficultyTier, ProviderName, TaskType

MODEL_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:\-/]{1,63}$"


class EvaluationMode(StrEnum):
    VISION = "vision"
    BLIND = "blind"


class EvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_ids: list[str] = Field(min_length=1, max_length=1000)
    provider: ProviderName
    mode: EvaluationMode = EvaluationMode.VISION
    model: str | None = Field(default=None, pattern=MODEL_ID_PATTERN)

    @field_validator("task_ids")
    @classmethod
    def _dedupe_tasks(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))


class ProviderInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: ProviderName
    label: str
    available: bool
    requires_key: bool
    key_configured: bool
    default_model: str
    description: str


class ProviderListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    providers: list[ProviderInfo]


class EvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    eval_id: str
    evaluation_batch_id: str
    task_id: str
    task_type: TaskType
    difficulty: DifficultyTier
    provider: ProviderName
    model: str
    mode: EvaluationMode
    status: Literal["ok", "error"]
    predicted_raw: str
    extracted_answer: str | None
    ground_truth_display: str
    correct: bool | None
    error_type: str | None
    error_message: str | None = None
    latency_ms: float
    simulated: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class GroupStats(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str
    total: int
    evaluated: int
    correct: int
    errored: int
    accuracy: float


class EvalSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    total: int
    evaluated: int
    correct: int
    errored: int
    accuracy: float
    avg_latency_ms: float
    by_mode: list[GroupStats]
    by_difficulty: list[GroupStats]
    by_task_type: list[GroupStats]


class EvaluateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evaluation_batch_id: str
    provider: ProviderName
    model: str
    mode: EvaluationMode
    summary: EvalSummary
    results: list[EvalResult]
    warnings: list[str] = Field(default_factory=list)


class ResultsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    total: int
    limit: int
    offset: int
    summary: EvalSummary
    results: list[EvalResult]


class EvaluationBatchListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    total: int
    items: list[EvaluateResponse]
