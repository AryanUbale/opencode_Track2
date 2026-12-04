"""Artifact storage safety and disk-backed repository behaviour."""

from __future__ import annotations

import json

import pytest

from pid_factory.core.exceptions import ArtifactError, ResourceNotFoundError
from pid_factory.services.artifact_store import ArtifactStore
from pid_factory.services.repository import TaskRepository


def test_json_roundtrip_and_atomic_leftovers(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    payload = {"task_id": "task_1", "answer": "YES", "nested": {"n": 3}}
    store.write_json("tasks/task_1.json", payload)
    assert store.read_json("tasks/task_1.json") == payload
    assert not list((tmp_path / "artifacts" / "tasks").glob("*.tmp"))
    raw = (store.root / "tasks" / "task_1.json").read_text(encoding="utf-8")
    assert json.loads(raw) == payload


def test_jsonl_append_and_read(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    for index in range(4):
        store.append_jsonl("reports/eval_results.jsonl", {"index": index})
    rows = store.read_jsonl("reports/eval_results.jsonl")
    assert [row["index"] for row in rows] == [0, 1, 2, 3]
    assert store.read_jsonl("reports/missing.jsonl") == []


@pytest.mark.parametrize(
    "path",
    ["../escape.json", "tasks/../../escape.json", "tasks/../secret.json", "C:/windows/system.ini"],
)
def test_path_traversal_is_rejected(tmp_path, path: str) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    with pytest.raises(ArtifactError):
        store.resolve(path)


@pytest.mark.parametrize("value", ["..", "../evil", "", "a", "bad/id", "task id"])
def test_invalid_artifact_ids_are_rejected(tmp_path, value: str) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    with pytest.raises(ArtifactError):
        store.safe_id(value)


def test_missing_artifact_raises_artifact_error(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    with pytest.raises(ArtifactError):
        store.read_json("tasks/nope.json")


def test_repository_reloads_and_filters_tasks(tmp_path, batch) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    source = batch.tasks[0]
    store.write_json(f"tasks/{source.task_id}.json", source.model_dump(mode="json"))
    repository = TaskRepository(store)

    assert repository.get_task(source.task_id).question == source.question
    assert repository.all_tasks()[0].task_id == source.task_id
    total, items = repository.list_tasks(
        limit=10,
        offset=0,
        difficulty=source.difficulty,
        task_type=source.task_type,
    )
    assert total == 1
    assert items[0].task_id == source.task_id
    assert items[0].answer_display == source.ground_truth.display

    total, items = repository.list_tasks(
        limit=10,
        offset=0,
        task_type=None if source.task_type.value == "compliance_check" else source.task_type,
        batch_id="b_other",
    )
    assert total == 0 and items == []


def test_repository_unknown_task_raises(tmp_path) -> None:
    repository = TaskRepository(ArtifactStore(tmp_path / "artifacts"))
    with pytest.raises(ResourceNotFoundError):
        repository.get_task("task_missing")


def test_store_rejects_corrupt_world_artifact(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    store.write_json("worlds/w_broken.json", {"not": "a world"})
    repository = TaskRepository(store)
    with pytest.raises(ArtifactError):
        repository.get_world("w_broken")
