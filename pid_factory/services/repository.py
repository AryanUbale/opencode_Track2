"""Thread-safe artifact-backed task and evaluation repository."""

from __future__ import annotations

import threading

from pid_factory.core.exceptions import ArtifactError, ResourceNotFoundError
from pid_factory.core.logging import get_logger
from pid_factory.schemas.evaluation import EvalResult, EvaluateResponse, EvaluationMode
from pid_factory.schemas.task import (
    DifficultyTier,
    TaskRecord,
    TaskSummary,
    TaskType,
)
from pid_factory.schemas.validation import ValidationReport
from pid_factory.schemas.world import WorldState
from pid_factory.services.analytics import summarize_eval_results
from pid_factory.services.artifact_store import ArtifactStore
from pid_factory.services.generator_service import GenerationResult

logger = get_logger(__name__)


class TaskRepository:
    """Disk-backed repository. Written synchronously from worker threads."""

    def __init__(self, store: ArtifactStore) -> None:
        self.store = store
        self._lock = threading.RLock()
        self._tasks: dict[str, TaskRecord] = {}
        self._validation_verdicts: dict[str, str] = {}
        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        with self._lock:
            for path in self.store.list_files(self.store.tasks_dir):
                try:
                    task = TaskRecord.model_validate_json(path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    logger.warning("skipping unreadable task artifact %s: %s", path.name, exc)
                    continue
                self._tasks[task.task_id] = task
            for path in self.store.list_files(self.store.validations_dir):
                try:
                    report = ValidationReport.model_validate_json(
                        path.read_text(encoding="utf-8")
                    )
                except (OSError, ValueError):
                    continue
                self._validation_verdicts[report.task_id] = report.verdict
            if self._tasks:
                logger.info("loaded %d tasks from artifact store", len(self._tasks))

    # ------------------------------------------------------------------
    def save_generation(self, result: GenerationResult) -> None:
        with self._lock:
            for generated in result.worlds:
                world_payload = generated.world.model_dump(mode="json")
                self.store.write_json(
                    f"worlds/{generated.world.world_id}.json", world_payload
                )
                self.store.write_bytes(
                    f"images/{generated.world.world_id}.png", generated.image_png
                )
            for task in result.tasks:
                self.store.write_json(
                    f"tasks/{task.task_id}.json", task.model_dump(mode="json")
                )
                self._tasks[task.task_id] = task

    # ------------------------------------------------------------------
    def list_tasks(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        batch_id: str | None = None,
        difficulty: DifficultyTier | None = None,
        task_type: TaskType | None = None,
    ) -> tuple[int, list[TaskSummary]]:
        with self._lock:
            records = list(self._tasks.values())
        filtered = [
            task
            for task in records
            if (batch_id is None or task.batch_id == batch_id)
            and (difficulty is None or task.difficulty is difficulty)
            and (task_type is None or task.task_type is task_type)
        ]
        filtered.sort(key=lambda task: task.created_at, reverse=True)
        page = filtered[offset : offset + limit]
        items = [
            task.to_summary(self._validation_verdicts.get(task.task_id))
            for task in page
        ]
        return len(filtered), items

    def get_task(self, task_id: str) -> TaskRecord:
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            raise ResourceNotFoundError(f"task {task_id} was not found")
        return task

    def all_tasks(self) -> list[TaskRecord]:
        with self._lock:
            return sorted(
                self._tasks.values(), key=lambda task: task.created_at, reverse=True
            )

    def list_worlds(self, limit: int = 100) -> tuple[int, list[dict]]:
        files = self.store.list_files(self.store.worlds_dir)
        items: list[dict] = []
        for path in reversed(files[-limit:]):
            try:
                world = WorldState.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            items.append(
                {
                    "world_id": world.world_id,
                    "seed": world.seed,
                    "difficulty": world.difficulty.value,
                    "node_count": len(world.nodes),
                    "edge_count": len(world.edges),
                    "created_at": world.created_at.isoformat(),
                    "world_url": f"/api/worlds/{world.world_id}",
                }
            )
        return len(files), items

    def get_world(self, world_id: str) -> WorldState:
        if not world_id.startswith("w_"):
            raise ResourceNotFoundError(f"world {world_id} was not found")
        relative = f"worlds/{world_id}.json"
        if not self.store.exists(relative):
            raise ResourceNotFoundError(f"world {world_id} was not found")
        payload = self.store.read_json(relative)
        try:
            return WorldState.model_validate(payload)
        except ValueError as exc:
            raise ArtifactError("stored world artifact is invalid") from exc

    # ------------------------------------------------------------------
    def save_validation(self, report: ValidationReport) -> None:
        with self._lock:
            self.store.write_json(
                f"reports/validations/{report.task_id}.json",
                report.model_dump(mode="json"),
            )
            self.store.append_jsonl(
                "reports/validation_log.jsonl",
                {
                    "validation_id": report.validation_id,
                    "task_id": report.task_id,
                    "verdict": report.verdict,
                    "duration_ms": report.duration_ms,
                    "created_at": report.created_at.isoformat(),
                },
            )
            self._validation_verdicts[report.task_id] = report.verdict

    def get_validation(self, task_id: str) -> ValidationReport | None:
        relative = f"reports/validations/{task_id}.json"
        if not self.store.exists(relative):
            return None
        try:
            return ValidationReport.model_validate(self.store.read_json(relative))
        except ValueError:
            return None

    def list_validations(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[int, list[ValidationReport]]:
        reports: list[ValidationReport] = []
        for path in self.store.list_files(self.store.validations_dir):
            try:
                reports.append(
                    ValidationReport.model_validate_json(
                        path.read_text(encoding="utf-8")
                    )
                )
            except (OSError, ValueError):
                continue
        reports.sort(key=lambda report: report.created_at, reverse=True)
        return len(reports), reports[offset : offset + limit]

    # ------------------------------------------------------------------
    def save_evaluation(self, response: EvaluateResponse) -> None:
        with self._lock:
            self.store.write_json(
                f"reports/evaluations/{response.evaluation_batch_id}.json",
                response.model_dump(mode="json"),
            )
            for result in response.results:
                self.store.append_jsonl(
                    "reports/eval_results.jsonl", result.model_dump(mode="json")
                )

    def get_results(
        self,
        *,
        limit: int = 200,
        offset: int = 0,
        provider: str | None = None,
        mode: EvaluationMode | None = None,
        difficulty: DifficultyTier | None = None,
        task_type: TaskType | None = None,
    ):
        raw = self.store.read_jsonl("reports/eval_results.jsonl")
        results: list[EvalResult] = []
        for payload in raw:
            try:
                result = EvalResult.model_validate(payload)
            except ValueError:
                continue
            if provider and result.provider.value != provider:
                continue
            if mode and result.mode is not mode:
                continue
            if difficulty and result.difficulty is not difficulty:
                continue
            if task_type and result.task_type is not task_type:
                continue
            results.append(result)
        results.sort(key=lambda item: item.created_at, reverse=True)
        summary = summarize_eval_results(results)
        return len(results), summary, results[offset : offset + limit]

    def list_evaluation_batches(self, limit: int = 50) -> list[EvaluateResponse]:
        batches: list[EvaluateResponse] = []
        for path in reversed(self.store.list_files(self.store.evaluations_dir)):
            try:
                batches.append(
                    EvaluateResponse.model_validate_json(path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError):
                continue
            if len(batches) >= limit:
                break
        return batches

    def save_failure_log(self, filename: str, payload: dict) -> None:
        self.store.write_json(f"reports/failures/{filename}", payload)
