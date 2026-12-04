"""Task contract: verified visual question, query context, ground truth."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pid_factory.schemas.world import DifficultyTier, WorldState

TaskId = str


class TaskType(StrEnum):
    FLOW_REACHABILITY = "flow_reachability"
    FAULT_ISOLATION = "fault_isolation"
    CONDITIONAL_COUNTING = "conditional_counting"
    COMPLIANCE_CHECK = "compliance_check"


class AnswerKind(StrEnum):
    BOOLEAN = "boolean"
    INTEGER = "integer"
    VALVE_ID = "valve_id"
    SENSOR_ID = "sensor_id"


class GroundTruth(BaseModel):
    """Symbolically computed answer; never produced by a language model."""

    model_config = ConfigDict(extra="forbid")

    kind: AnswerKind
    value: bool | int | str
    display: str = Field(min_length=1, max_length=40)

    @model_validator(mode="after")
    def _value_matches_kind(self) -> GroundTruth:
        if self.kind is AnswerKind.BOOLEAN and not isinstance(self.value, bool):
            raise ValueError("boolean answer must carry a bool value")
        if self.kind is AnswerKind.INTEGER and (
            not isinstance(self.value, int) or isinstance(self.value, bool)
        ):
            raise ValueError("integer answer must carry an int value")
        if self.kind in (AnswerKind.VALVE_ID, AnswerKind.SENSOR_ID) and not isinstance(
            self.value, str
        ):
            raise ValueError("ID answer must carry a string value")
        return self

    @classmethod
    def boolean(cls, value: bool) -> GroundTruth:
        return cls(kind=AnswerKind.BOOLEAN, value=value, display="YES" if value else "NO")

    @classmethod
    def integer(cls, value: int) -> GroundTruth:
        return cls(kind=AnswerKind.INTEGER, value=value, display=str(value))

    @classmethod
    def valve(cls, valve_id: str) -> GroundTruth:
        return cls(kind=AnswerKind.VALVE_ID, value=valve_id, display=valve_id)

    @classmethod
    def sensor(cls, sensor_id: str) -> GroundTruth:
        return cls(kind=AnswerKind.SENSOR_ID, value=sensor_id, display=sensor_id)

    def normalized(self) -> str:
        if self.kind is AnswerKind.BOOLEAN:
            return "YES" if bool(self.value) else "NO"
        return str(self.value).strip().upper()


class FlowReachabilityQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["flow_reachability"] = "flow_reachability"
    pump_id: str
    tank_id: str


class FaultIsolationQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["fault_isolation"] = "fault_isolation"
    pump_id: str
    tank_id: str


class ConditionalCountingQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["conditional_counting"] = "conditional_counting"
    junction_id: str


class ComplianceQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["compliance_check"] = "compliance_check"


TaskQuery = Annotated[
    FlowReachabilityQuery
    | FaultIsolationQuery
    | ConditionalCountingQuery
    | ComplianceQuery,
    Field(discriminator="kind"),
]


class TaskRecord(BaseModel):
    """Self-contained artifact: question + world + deterministic answer + image."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=4, max_length=80)
    batch_id: str = Field(min_length=3, max_length=80)
    task_type: TaskType
    difficulty: DifficultyTier
    seed: int = Field(ge=0)
    question: str = Field(min_length=10, max_length=1000)
    query: TaskQuery
    ground_truth: GroundTruth
    world: WorldState
    image_path: str = Field(description="Artifact-root-relative POSIX path")
    image_url: str
    image_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    generation_notes: str | None = Field(default=None, max_length=500)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _query_matches_type(self) -> TaskRecord:
        if self.task_type.value != self.query.kind:
            raise ValueError(
                f"task_type {self.task_type.value} does not match query {self.query.kind}"
            )
        return self

    def to_summary(self, validation_verdict: str | None = None) -> TaskSummary:
        return TaskSummary(
            task_id=self.task_id,
            batch_id=self.batch_id,
            task_type=self.task_type,
            difficulty=self.difficulty,
            question=self.question,
            answer_display=self.ground_truth.display,
            image_url=self.image_url,
            world_id=self.world.world_id,
            created_at=self.created_at,
            validation_verdict=validation_verdict,
        )


class TaskSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str
    batch_id: str
    task_type: TaskType
    difficulty: DifficultyTier
    question: str
    answer_display: str
    image_url: str
    world_id: str
    created_at: datetime
    validation_verdict: str | None = None


class GenerateDifficulty(StrEnum):
    CLEAN = "clean"
    CLUTTERED = "cluttered"
    DEGRADED = "degraded_scan"
    MIXED = "mixed"


class TopologyFamily(StrEnum):
    FEED_TRANSFER = "feed_transfer"
    RECYCLE_LOOP = "recycle_loop"
    UTILITY_STATION = "utility_station"
    SERIES_PARALLEL = "series_parallel"


class RenderOptions(BaseModel):
    """Continuous visual rendering controls."""
    model_config = ConfigDict(extra="forbid")

    # Base paper
    background_color: str = "#FFFFFF"
    # Grid
    show_grid: bool = False
    grid_step: int = 40
    grid_color: str = "#E2E8F0"
    # Clutter
    clutter_density: float = Field(default=0.0, ge=0.0, le=1.0)
    clutter_label_color: str = "#64748B"
    # Scan degradation
    scan_tint_color: str = "#FFF6E6"
    scan_tint_opacity: float = Field(default=0.0, ge=0.0, le=1.0)
    scan_grain_opacity: float = Field(default=0.0, ge=0.0, le=1.0)
    scan_line_spacing: int = Field(default=0, ge=0)
    scan_line_opacity: int = Field(default=0, ge=0, le=255)
    scan_blur_radius: float = Field(default=0.0, ge=0.0)
    scan_rotation_deg: float = Field(default=0.0)
    # Line quality
    pipe_width: int = Field(default=4, ge=1, le=10)
    pipe_color: str = "#334155"
    # Legend/title
    show_legend: bool = True
    show_title_block: bool = True


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    worlds: int = Field(default=2, ge=1, le=200)
    difficulty: GenerateDifficulty = GenerateDifficulty.CLEAN
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    task_types: list[TaskType] = Field(
        default_factory=lambda: list(TaskType), min_length=1, max_length=4
    )
    # New parametric options
    topology_family: TopologyFamily = TopologyFamily.FEED_TRANSFER
    pump_count: int = Field(default=2, ge=1, le=4)
    tank_count: int = Field(default=2, ge=1, le=4)
    valve_count: int = Field(default=9, ge=4, le=16)
    junction_count: int = Field(default=4, ge=2, le=8)
    sensor_count: int = Field(default=3, ge=2, le=6)
    render_options: RenderOptions | None = None

    @model_validator(mode="after")
    def _dedupe_task_types(self) -> GenerateRequest:
        self.task_types = list(dict.fromkeys(self.task_types))
        return self


class GenerateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    batch_id: str
    seed: int
    difficulty: str
    world_count: int
    task_count: int
    tasks: list[TaskSummary]
    duration_ms: float


class TaskListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    total: int
    limit: int
    offset: int
    items: list[TaskSummary]


class WorldListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    total: int
    items: list[dict[str, Any]]


class ProviderName(StrEnum):
    GEMINI = "gemini"
    OPENAI = "openai"
    OPENROUTER = "openrouter"
    OFFLINE = "offline"
