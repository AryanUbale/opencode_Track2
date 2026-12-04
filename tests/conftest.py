"""Shared fixtures: one immutable generated batch reused across tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from pid_factory.core.config import Settings
from pid_factory.schemas.task import GenerateDifficulty, GenerateRequest, TaskType
from pid_factory.services.artifact_store import ArtifactStore
from pid_factory.services.evaluator_service import EvaluatorService
from pid_factory.services.generator_service import GeneratorService
from pid_factory.services.renderer import PidRenderer
from pid_factory.services.repository import TaskRepository
from pid_factory.services.validator_service import ValidatorService

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("pid_artifacts")
    settings = Settings(
        artifact_root=root,
        static_dir=REPO_ROOT / "static",
        app_env="test",
        offline_latency_ms=2,
        log_json=False,
        log_level="WARNING",
    )
    renderer = PidRenderer()
    store = ArtifactStore(settings.artifact_root)
    repository = TaskRepository(store)
    generator = GeneratorService(renderer)
    batch = generator.generate_batch(
        GenerateRequest(
            worlds=3,
            difficulty=GenerateDifficulty.MIXED,
            seed=424242,
            task_types=list(TaskType),
        )
    )
    repository.save_generation(batch)
    return SimpleNamespace(
        settings=settings,
        root=root,
        store=store,
        repository=repository,
        renderer=renderer,
        generator=generator,
        validator=ValidatorService(repository, renderer),
        evaluator=EvaluatorService(settings, repository),
        batch=batch,
    )


@pytest.fixture(scope="session")
def batch(pipeline: SimpleNamespace):
    return pipeline.batch


@pytest.fixture(scope="session")
def tasks_by_type(batch):
    grouped: dict[str, list] = {}
    for task in batch.tasks:
        grouped.setdefault(task.task_type.value, []).append(task)
    return grouped
