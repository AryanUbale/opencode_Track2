"""Seed determinism, task compilation and rendering determinism."""

from __future__ import annotations

import hashlib
import io

from PIL import Image

from pid_factory.schemas.task import GenerateDifficulty, GenerateRequest, TaskType
from pid_factory.services.generator_service import GeneratorService
from pid_factory.services.renderer import PidRenderer
from pid_factory.services.semantics import find_answer_changing_mutation, solve_task


def _generate(seed: int, difficulty: GenerateDifficulty = GenerateDifficulty.CLEAN):
    generator = GeneratorService(PidRenderer())
    return generator.generate_batch(
        GenerateRequest(
            worlds=1,
            difficulty=difficulty,
            seed=seed,
            task_types=list(TaskType),
        )
    )


def test_same_seed_produces_identical_render() -> None:
    first = _generate(9001)
    second = _generate(9001)
    assert first.worlds[0].image_png == second.worlds[0].image_png
    assert first.worlds[0].world.valve_states() == second.worlds[0].world.valve_states()
    first_nodes = [
        (node.id, node.kind, node.position.x, node.position.y)
        for node in first.worlds[0].world.nodes
    ]
    second_nodes = [
        (node.id, node.kind, node.position.x, node.position.y)
        for node in second.worlds[0].world.nodes
    ]
    assert first_nodes == second_nodes
    assert [task.ground_truth.display for task in first.tasks] == [
        task.ground_truth.display for task in second.tasks
    ]


def test_different_seed_changes_render() -> None:
    first = _generate(11)
    second = _generate(12)
    assert first.worlds[0].image_png != second.worlds[0].image_png


def test_batch_compiles_five_verified_tasks_per_world() -> None:
    batch = _generate(321)
    assert len(batch.tasks) == 5
    types = [task.task_type for task in batch.tasks]
    assert types.count(TaskType.FLOW_REACHABILITY) == 2
    reachability_answers = {
        bool(task.ground_truth.value)
        for task in batch.tasks
        if task.task_type is TaskType.FLOW_REACHABILITY
    }
    assert reachability_answers == {True, False}
    for task in batch.tasks:
        assert solve_task(task) is not None
        assert find_answer_changing_mutation(task) is not None
        assert task.image_sha256 == hashlib.sha256(batch.worlds[0].image_png).hexdigest()
        assert task.image_path == f"images/{task.world.world_id}.png"
        assert task.image_url.startswith("/artifacts/images/")
        assert "FINAL ANSWER" in task.question
        assert len(task.question) <= 1000


def test_requested_task_types_are_honored() -> None:
    generator = GeneratorService()
    batch = generator.generate_batch(
        GenerateRequest(
            worlds=2,
            difficulty=GenerateDifficulty.CLUTTERED,
            seed=55,
            task_types=[TaskType.FLOW_REACHABILITY, TaskType.COMPLIANCE_CHECK],
        )
    )
    assert {task.task_type for task in batch.tasks} == {
        TaskType.FLOW_REACHABILITY,
        TaskType.COMPLIANCE_CHECK,
    }
    # 2 worlds * (2 reachability + 1 compliance) = 6, but compliance may be skipped if no violation
    assert len(batch.tasks) >= 4


def test_mixed_tiers_rotate_across_worlds() -> None:
    batch = GeneratorService().generate_batch(
        GenerateRequest(
            worlds=3,
            difficulty=GenerateDifficulty.MIXED,
            seed=77,
            task_types=[TaskType.FLOW_REACHABILITY],
        )
    )
    tiers = {world.world.difficulty.value for world in batch.worlds}
    assert tiers == {"clean", "cluttered", "degraded_scan"}


def test_degraded_render_is_larger_and_decodable() -> None:
    clean = _generate(5, GenerateDifficulty.CLEAN)
    degraded = _generate(5, GenerateDifficulty.DEGRADED)
    assert clean.worlds[0].image_png != degraded.worlds[0].image_png
    image = Image.open(io.BytesIO(degraded.worlds[0].image_png))
    image.load()
    assert image.size == (1600, 1000)
    assert image.mode == "RGB"
    colors = image.getcolors(maxcolors=10_000_000)
    assert colors is not None and len(colors) > 40
