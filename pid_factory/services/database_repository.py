"""Database-backed repository implementing the same interface as TaskRepository."""

from __future__ import annotations

import threading
from typing import Any

from pid_factory.core.config import Settings
from pid_factory.core.exceptions import ResourceNotFoundError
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
from pid_factory.services.database import Database

logger = get_logger(__name__)


class DatabaseRepository:
    """Database-backed repository with the same interface as TaskRepository."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = Database(settings)
        self._lock = threading.RLock()
        # Provide store for image access
        self.store = ArtifactStore(settings.artifact_root)

    # ------------------------------------------------------------------
    # Generation persistence
    # ------------------------------------------------------------------
    def save_generation(self, result: Any) -> None:
        """Persist a generation result (worlds, tasks, images)."""
        with self._lock:
            # Save batch
            batch_data = {
                "batch_id": result.batch_id,
                "seed": result.seed,
                "difficulty": result.difficulty_label,
                "topology_family": getattr(result, "topology_family", "feed_transfer"),
                "world_count": len(result.worlds),
                "task_count": len(result.tasks),
                "duration_ms": result.duration_ms,
                "config": {"topology_family": "feed_transfer"},
            }
            self.db.save_batch(batch_data)

            for generated in result.worlds:
                # Save world
                world_payload = generated.world.model_dump(mode="json")
                # Add image as base64
                import base64
                world_payload["image_png"] = base64.b64encode(generated.image_png).decode("ascii")
                world_payload["image_sha256"] = generated.image_png and generated.image_png.hex()[:64] or ""
                self.db.save_world(world_payload)

                # Also write image to disk for static serving
                from pid_factory.services.artifact_store import ArtifactStore
                store = ArtifactStore(self.settings.artifact_root)
                store.write_bytes(f"images/{generated.world.world_id}.png", generated.image_png)

            for task in result.tasks:
                task_payload = task.model_dump(mode="json")
                self.db.save_task(task_payload)

    # ------------------------------------------------------------------
    # Task operations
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
        total, items = self.db.list_tasks(
            limit=limit,
            offset=offset,
            batch_id=batch_id,
            difficulty=difficulty.value if difficulty else None,
            task_type=task_type.value if task_type else None,
        )
        return total, [TaskSummary(**item) for item in items]

    def get_task(self, task_id: str) -> TaskRecord:
        task_data = self.db.get_task(task_id)
        if not task_data:
            raise ResourceNotFoundError(f"task {task_id} was not found")
        return TaskRecord(**task_data)

    def all_tasks(self) -> list[TaskRecord]:
        # For CLI operations that need all tasks
        total, items = self.db.list_tasks(limit=10000, offset=0)
        return [TaskRecord(**self.db.get_task(item["task_id"])) for item in items]

    def list_worlds(self, limit: int = 100) -> tuple[int, list[dict]]:
        # Not fully implemented - fallback to file-based
        from pid_factory.services.artifact_store import ArtifactStore
        store = ArtifactStore(self.settings.artifact_root)
        files = store.list_files(store.worlds_dir)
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
        world_data = self.db.get_world(world_id)
        if not world_data:
            raise ResourceNotFoundError(f"world {world_id} was not found")
        # Reconstruct from database
        return WorldState(**world_data)

    # ------------------------------------------------------------------
    # Validation operations
    # ------------------------------------------------------------------
    def save_validation(self, report: ValidationReport) -> None:
        val_data = report.model_dump(mode="json")
        self.db.save_validation(val_data)

    def get_validation(self, task_id: str) -> ValidationReport | None:
        val_data = self.db.get_validation(task_id)
        if not val_data:
            return None
        return ValidationReport(**val_data)

    def list_validations(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[int, list[ValidationReport]]:
        total, items = self.db.list_validations(limit=limit, offset=offset)
        return total, [ValidationReport(**item) for item in items]

    # ------------------------------------------------------------------
    # Evaluation operations
    # ------------------------------------------------------------------
    def save_evaluation(self, response: EvaluateResponse) -> None:
        batch_data = response.model_dump(mode="json")
        self.db.save_evaluation_batch(batch_data)
        self.db.save_evaluations(response.results)

    def get_results(
        self,
        *,
        limit: int = 200,
        offset: int = 0,
        provider: str | None = None,
        mode: EvaluationMode | None = None,
        difficulty: DifficultyTier | None = None,
        task_type: TaskType | None = None,
    ) -> tuple[int, Any, list[EvalResult]]:
        total, items = self.db.get_results(
            limit=limit,
            offset=offset,
            provider=provider,
            mode=mode.value if mode else None,
            difficulty=difficulty.value if difficulty else None,
            task_type=task_type.value if task_type else None,
        )
        results = [EvalResult(**item) for item in items]
        summary = summarize_eval_results(results)
        return total, summary, results

    def list_evaluation_batches(self, limit: int = 50) -> list[EvaluateResponse]:
        total, items = self.db.list_evaluation_batches(limit=limit, offset=0)
        batches = []
        for item in items:
            batch_data = self.db.get_evaluation_batch(item["evaluation_batch_id"])
            if batch_data:
                batches.append(EvaluateResponse(**batch_data))
        return batches

    def save_failure_log(self, filename: str, payload: dict) -> None:
        # Still use file-based for failure logs
        from pid_factory.services.artifact_store import ArtifactStore
        store = ArtifactStore(self.settings.artifact_root)
        store.write_json(f"reports/failures/{filename}", payload)