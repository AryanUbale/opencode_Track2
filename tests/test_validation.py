"""Mutation-test evidence, persistence and tamper detection."""

from __future__ import annotations

import hashlib

from pid_factory.schemas.task import GroundTruth
from pid_factory.services.semantics import answers_equivalent

REQUIRED_CHECKS = {
    "symbolic_ground_truth",
    "image_integrity",
    "image_decodable",
    "world_artifact_consistency",
    "mutation_pixel_hash",
    "mutation_visual_delta",
    "mutation_region_localized",
    "stale_answer_rejected",
    "mutation_answer_changing",
}


def test_validator_passes_every_task_in_first_world(pipeline) -> None:
    tasks = pipeline.batch.tasks[:5]
    assert len(tasks) == 5
    for task in tasks:
        report = pipeline.validator.validate_task(task.task_id)
        assert report.verdict == "pass", [
            check.name for check in report.checks if not check.passed
        ]
        check_names = {check.name for check in report.checks}
        assert check_names >= REQUIRED_CHECKS
        assert all(check.passed for check in report.checks)

        mutation = report.mutation
        assert mutation is not None
        assert mutation.sha256_before == task.image_sha256
        assert mutation.sha256_before != mutation.sha256_after
        assert mutation.pixels_changed_ratio > 0
        assert mutation.stale_answer_still_valid is False
        assert mutation.answer_after is None or not answers_equivalent(
            mutation.answer_before, mutation.answer_after
        )
        assert mutation.mutated_image_path is not None
        assert pipeline.store.exists(mutation.mutated_image_path)
        mutated_bytes = pipeline.store.read_bytes(mutation.mutated_image_path)
        assert hashlib.sha256(mutated_bytes).hexdigest() == mutation.sha256_after
        assert report.recomputed_answer is not None
        assert report.duration_ms >= 0

        persisted = pipeline.repository.get_validation(task.task_id)
        assert persisted is not None
        assert persisted.verdict == "pass"
        assert persisted.validation_id == report.validation_id


def _freeze_task(pipeline, monkeypatch, task) -> None:
    monkeypatch.setattr(pipeline.repository, "get_task", lambda task_id: task)
    monkeypatch.setattr(pipeline.repository, "save_validation", lambda report: None)


def test_stored_image_hash_matches_bytes(pipeline) -> None:
    task = pipeline.batch.tasks[0]
    data = pipeline.store.read_bytes(task.image_path)
    assert hashlib.sha256(data).hexdigest() == task.image_sha256


def test_tampered_image_hash_fails(pipeline, monkeypatch) -> None:
    task = pipeline.batch.tasks[5]
    tampered = task.model_copy(update={"image_sha256": "0" * 64})
    _freeze_task(pipeline, monkeypatch, tampered)
    report = pipeline.validator.validate_task(task.task_id)
    assert report.verdict == "fail"
    integrity = next(check for check in report.checks if check.name == "image_integrity")
    assert integrity.passed is False


def test_tampered_answer_fails_symbolic_check(pipeline, monkeypatch) -> None:
    task = next(
        item for item in pipeline.batch.tasks if item.ground_truth.kind.value == "boolean"
    )
    tampered = task.model_copy(
        update={"ground_truth": GroundTruth.boolean(not bool(task.ground_truth.value))}
    )
    _freeze_task(pipeline, monkeypatch, tampered)
    report = pipeline.validator.validate_task(task.task_id)
    assert report.verdict == "fail"
    symbolic = next(check for check in report.checks if check.name == "symbolic_ground_truth")
    assert symbolic.passed is False


def test_missing_image_fails_gracefully(pipeline, monkeypatch) -> None:
    task = pipeline.batch.tasks[6]
    tampered = task.model_copy(update={"image_path": "images/does-not-exist.png"})
    _freeze_task(pipeline, monkeypatch, tampered)
    report = pipeline.validator.validate_task(task.task_id)
    assert report.verdict == "fail"
    assert report.mutation is None
    integrity = next(check for check in report.checks if check.name == "image_integrity")
    assert integrity.passed is False


def test_world_artifact_mismatch_is_detected(pipeline, monkeypatch) -> None:
    task = pipeline.batch.tasks[7]
    broken_world = task.world.model_copy(update={"world_id": "w_missing_artifact"})
    tampered = task.model_copy(update={"world": broken_world})
    _freeze_task(pipeline, monkeypatch, tampered)
    report = pipeline.validator.validate_task(task.task_id)
    assert report.verdict == "fail"
    consistency = next(
        check for check in report.checks if check.name == "world_artifact_consistency"
    )
    assert consistency.passed is False
