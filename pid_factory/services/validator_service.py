"""Deterministic validation and mutation testing.

For every task we prove four independent facts:
  1. the stored answer recomputes symbolically from the world state,
  2. the stored image is intact (size + SHA-256 + decodable),
  3. a targeted single-valve mutation changes the rendered pixels,
  4. the stale answer is rejected by the symbolic grader after mutation.
"""

from __future__ import annotations

import hashlib
import io
import secrets
import time
from datetime import UTC, datetime

from PIL import Image, ImageChops

from pid_factory.core.exceptions import ArtifactError
from pid_factory.core.logging import get_logger
from pid_factory.schemas.validation import (
    MutationInfo,
    ValidationCheck,
    ValidationReport,
)
from pid_factory.schemas.world import WorldState
from pid_factory.services.renderer import PidRenderer
from pid_factory.services.repository import TaskRepository
from pid_factory.services.semantics import (
    answers_equivalent,
    find_answer_changing_mutation,
    solve_task,
)

logger = get_logger(__name__)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _changed_ratio(first: Image.Image, second: Image.Image, threshold: int = 8) -> float:
    diff = ImageChops.difference(first, second).convert("L")
    histogram = diff.histogram()
    changed = sum(histogram[threshold + 1 :])
    total = first.size[0] * first.size[1]
    return changed / total if total else 0.0


def _changed_pixels_in_box(
    first: Image.Image,
    second: Image.Image,
    box: tuple[int, int, int, int],
    threshold: int = 8,
) -> int:
    width, height = first.size
    left = max(0, min(box[0], width - 1))
    top = max(0, min(box[1], height - 1))
    right = max(left + 1, min(box[2], width))
    bottom = max(top + 1, min(box[3], height))
    crop_a = first.crop((left, top, right, bottom))
    crop_b = second.crop((left, top, right, bottom))
    diff = ImageChops.difference(crop_a, crop_b).convert("L")
    histogram = diff.histogram()
    return sum(histogram[threshold + 1 :])


class ValidatorService:
    def __init__(self, repository: TaskRepository, renderer: PidRenderer) -> None:
        self.repository = repository
        self.store = repository.store
        self.renderer = renderer

    # ------------------------------------------------------------------
    def validate_task(self, task_id: str) -> ValidationReport:
        started = time.perf_counter()
        task = self.repository.get_task(task_id)
        checks: list[ValidationCheck] = []
        mutated_image_relative: str | None = None
        mutated_image_url: str | None = None
        mutation_info: MutationInfo | None = None

        recomputed = solve_task(task)
        answer_ok = recomputed is not None and answers_equivalent(
            task.ground_truth, recomputed
        )
        checks.append(
            ValidationCheck(
                name="symbolic_ground_truth",
                passed=answer_ok,
                detail=(
                    f"stored={task.ground_truth.display}; recomputed="
                    f"{recomputed.display if recomputed else 'no deterministic answer'}"
                ),
            )
        )

        original_bytes: bytes | None = None
        image_ok = False
        try:
            original_bytes = self.store.read_bytes(task.image_path)
            actual_sha = _sha256(original_bytes)
            sha_ok = actual_sha == task.image_sha256
            checks.append(
                ValidationCheck(
                    name="image_integrity",
                    passed=sha_ok,
                    detail=f"sha256={actual_sha[:16]}... expected={task.image_sha256[:16]}...",
                )
            )
            image = Image.open(io.BytesIO(original_bytes))
            image.load()
            image_ok = True
            checks.append(
                ValidationCheck(
                    name="image_decodable",
                    passed=True,
                    detail=f"{image.size[0]}x{image.size[1]} {image.mode} PNG",
                )
            )
        except (ArtifactError, OSError, ValueError) as exc:
            checks.append(
                ValidationCheck(
                    name="image_integrity",
                    passed=False,
                    detail=f"image could not be loaded: {exc}",
                )
            )
            image = None

        world_ok = self._world_artifact_matches(task.world)
        checks.append(
            ValidationCheck(
                name="world_artifact_consistency",
                passed=world_ok,
                detail=(
                    "embedded task world matches stored world artifact"
                    if world_ok
                    else "task world diverges from stored world artifact"
                ),
            )
        )

        if original_bytes is not None and image_ok and image is not None:
            candidate = find_answer_changing_mutation(task)
            if candidate is None:
                checks.append(
                    ValidationCheck(
                        name="mutation_answer_changing",
                        passed=False,
                        detail="no single-valve mutation changes the ground-truth answer",
                    )
                )
            else:
                mutated_bytes = self.renderer.render(candidate.mutated_world)
                mutated_sha = _sha256(mutated_bytes)
                mutated_image = Image.open(io.BytesIO(mutated_bytes))
                mutated_image.load()

                mutated_relative = (
                    f"mutants/{task.task_id}_{candidate.valve_id}_"
                    f"{candidate.to_state.value}.png"
                )
                self.store.write_bytes(mutated_relative, mutated_bytes)
                mutated_image_relative = mutated_relative
                mutated_image_url = f"/artifacts/{mutated_relative}"

                sha_changed = mutated_sha != task.image_sha256
                checks.append(
                    ValidationCheck(
                        name="mutation_pixel_hash",
                        passed=sha_changed,
                        detail=(
                            f"{task.image_sha256[:16]}... -> {mutated_sha[:16]}..."
                        ),
                    )
                )

                changed_ratio = _changed_ratio(image, mutated_image)
                visual_ok = changed_ratio > 0.0002
                checks.append(
                    ValidationCheck(
                        name="mutation_visual_delta",
                        passed=visual_ok,
                        detail=f"{changed_ratio * 100:.3f}% of pixels changed (>0.02% required)",
                    )
                )

                valve_node = candidate.mutated_world.node(candidate.valve_id)
                box = (
                    int(valve_node.position.x - 70),
                    int(valve_node.position.y - 70),
                    int(valve_node.position.x + 70),
                    int(valve_node.position.y + 70),
                )
                region_changed = _changed_pixels_in_box(image, mutated_image, box)
                region_ok = region_changed > 20
                checks.append(
                    ValidationCheck(
                        name="mutation_region_localized",
                        passed=region_ok,
                        detail=(
                            f"{region_changed} changed pixels around mutated valve "
                            f"{candidate.valve_id}"
                        ),
                    )
                )

                mutated_task = task.model_copy(
                    update={"world": candidate.mutated_world}
                )
                mutated_answer = solve_task(mutated_task)
                stale_valid = answers_equivalent(task.ground_truth, mutated_answer)
                checks.append(
                    ValidationCheck(
                        name="stale_answer_rejected",
                        passed=not stale_valid,
                        detail=(
                            f"stale {task.ground_truth.display} -> mutated answer "
                            f"{mutated_answer.display if mutated_answer else 'none'}"
                        ),
                    )
                )
                checks.append(
                    ValidationCheck(
                        name="mutation_answer_changing",
                        passed=not answers_equivalent(
                            task.ground_truth, candidate.answer_after
                        ),
                        detail=(
                            f"{task.ground_truth.display} is invalidated by flipping "
                            f"{candidate.valve_id} {candidate.from_state.value} -> "
                            f"{candidate.to_state.value}"
                        ),
                    )
                )

                mutation_info = MutationInfo(
                    valve_id=candidate.valve_id,
                    from_state=candidate.from_state,
                    to_state=candidate.to_state,
                    description=(
                        f"Flipped valve {candidate.valve_id} "
                        f"{candidate.from_state.value} -> {candidate.to_state.value}; "
                        "re-rendered and re-graded"
                    ),
                    sha256_before=_sha256(original_bytes),
                    sha256_after=mutated_sha,
                    pixels_changed_ratio=round(changed_ratio, 6),
                    mutated_image_path=mutated_image_relative,
                    mutated_image_url=mutated_image_url,
                    answer_before=task.ground_truth,
                    answer_after=mutated_answer,
                    stale_answer_still_valid=stale_valid,
                )

        verdict = "pass" if checks and all(check.passed for check in checks) else "fail"
        report = ValidationReport(
            validation_id=f"val_{int(time.time())}_{secrets.token_hex(4)}",
            task_id=task_id,
            verdict=verdict,
            checks=checks,
            mutation=mutation_info,
            recomputed_answer=recomputed,
            duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            created_at=datetime.now(UTC),
        )
        try:
            self.repository.save_validation(report)
        except ArtifactError:
            logger.exception("failed to persist validation report for %s", task_id)
        logger.info(
            "validation complete",
            extra={
                "event": "validation_complete",
                "task_id": task_id,
                "duration_ms": report.duration_ms,
            },
        )
        return report

    # ------------------------------------------------------------------
    def _world_artifact_matches(self, world: WorldState) -> bool:
        relative = f"worlds/{world.world_id}.json"
        if not self.store.exists(relative):
            return False
        try:
            payload = self.store.read_json(relative)
            stored = WorldState.model_validate(payload)
        except (ArtifactError, ValueError):
            return False
        if stored.seed != world.seed or stored.difficulty is not world.difficulty:
            return False
        stored_states = stored.valve_states()
        expected_states = world.valve_states()
        if stored_states != expected_states:
            return False
        return len(stored.nodes) == len(world.nodes) and len(stored.edges) == len(world.edges)
