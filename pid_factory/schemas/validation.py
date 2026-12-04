"""Validation and mutation-testing contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pid_factory.schemas.task import GroundTruth
from pid_factory.schemas.world import ValveState


class ValidationCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    passed: bool
    detail: str


class MutationInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    valve_id: str
    from_state: ValveState
    to_state: ValveState
    description: str
    sha256_before: str
    sha256_after: str
    pixels_changed_ratio: float = Field(ge=0.0, le=1.0)
    mutated_image_path: str | None = None
    mutated_image_url: str | None = None
    answer_before: GroundTruth
    answer_after: GroundTruth | None
    stale_answer_still_valid: bool


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    validation_id: str
    task_id: str
    verdict: Literal["pass", "fail"]
    checks: list[ValidationCheck]
    mutation: MutationInfo | None
    recomputed_answer: GroundTruth | None
    duration_ms: float
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=4, max_length=80)


class ValidationListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    total: int
    items: list[ValidationReport]
