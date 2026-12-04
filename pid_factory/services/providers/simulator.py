"""Deterministic, difficulty-aware offline VLM simulator.

This makes the platform fully runnable without credentials. It is explicitly
labelled as simulated in every result and never used to grade anything: it only
produces a model-like text response that then flows through the same symbolic
parser/grader as real models.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import time

from pid_factory.schemas.evaluation import EvaluationMode, ProviderName
from pid_factory.schemas.task import AnswerKind, TaskRecord, TaskType
from pid_factory.services.providers.base import ProviderRequest, ProviderResponse, VLMProvider
from pid_factory.services.semantics import solve_task


class OfflineSimulator(VLMProvider):
    name = ProviderName.OFFLINE
    requires_key = False
    default_model = "pid-sim-1.0"
    description = (
        "Tier-aware offline simulator for keyless demos. Simulated accuracy is "
        "deterministic and illustrative only, not a real model measurement."
    )

    def __init__(self, base_latency_ms: int = 250) -> None:
        self.base_latency_ms = base_latency_ms

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        task = request.task
        if task is None:
            return ProviderResponse(
                text="No task context available.\nFINAL ANSWER: UNKNOWN",
                latency_ms=0.0,
                simulated=True,
            )
        seed_material = (
            f"{task.task_id}|{task.difficulty.value}|{request.mode.value}|"
            f"{task.task_type.value}|{request.model}"
        )
        seed = int.from_bytes(hashlib.sha256(seed_material.encode()).digest()[:8], "big")
        rng = random.Random(seed)
        expected = solve_task(task) or task.ground_truth

        if request.mode is EvaluationMode.BLIND:
            answer = self._blind_answer(task, expected, rng)
            reasoning = (
                "Blind text-only baseline: the drawing is unavailable, so valve "
                "states, junction adjacency and instrument attachments cannot be "
                "observed. I cannot verify any route visually; using prior knowledge "
                "of redundant process designs, my best guess is below."
            )
        else:
            accuracy = self._vision_accuracy(task)
            roll = rng.random()
            if roll <= accuracy:
                answer = expected.display
                reasoning = self._correct_reasoning(task, expected)
            else:
                answer = self._wrong_answer(task, expected, rng)
                reasoning = self._error_reasoning(task, expected, answer)

        latency_target = self.base_latency_ms * {
            "clean": 0.8,
            "cluttered": 1.0,
            "degraded_scan": 1.35,
        }[task.difficulty.value]
        latency_target *= 0.6 + rng.random() * 0.8
        started = time.perf_counter()
        if latency_target > 0:
            await asyncio.sleep(latency_target / 1000.0)
        measured = (time.perf_counter() - started) * 1000.0
        text = f"REASONING:\n{reasoning}\n\nFINAL ANSWER: {answer}"
        return ProviderResponse(text=text, latency_ms=round(measured, 2), simulated=True)

    # ------------------------------------------------------------------
    @staticmethod
    def _vision_accuracy(task: TaskRecord) -> float:
        accuracy = 0.90
        accuracy += {
            "clean": 0.03,
            "cluttered": -0.10,
            "degraded_scan": -0.18,
        }[task.difficulty.value]
        accuracy += {
            TaskType.FLOW_REACHABILITY: 0.02,
            TaskType.FAULT_ISOLATION: -0.08,
            TaskType.CONDITIONAL_COUNTING: -0.05,
            TaskType.COMPLIANCE_CHECK: -0.02,
        }[task.task_type]
        return max(0.30, min(0.97, accuracy))

    @staticmethod
    def _blind_answer(task: TaskRecord, expected, rng: random.Random) -> str:
        kind = task.ground_truth.kind
        if kind is AnswerKind.BOOLEAN:
            return rng.choice(["YES", "NO"])
        if kind is AnswerKind.INTEGER:
            return str(rng.choice([0, 1, 2, 3, 4]))
        if kind is AnswerKind.VALVE_ID:
            ids = sorted(node.id for node in task.world.valve_nodes)
            return rng.choice(ids)
        if kind is AnswerKind.SENSOR_ID:
            ids = sorted(node.id for node in task.world.sensor_nodes)
            return rng.choice(ids)
        return "UNKNOWN"

    @staticmethod
    def _wrong_answer(task: TaskRecord, expected, rng: random.Random) -> str:
        kind = task.ground_truth.kind
        if kind is AnswerKind.BOOLEAN:
            return "NO" if expected.normalized() == "YES" else "YES"
        if kind is AnswerKind.INTEGER:
            gold = int(expected.value)
            candidates = [value for value in range(0, 7) if value != gold]
            adjacent = [gold - 1, gold + 1]
            weighted = [value for value in adjacent if value in candidates]
            pool = weighted if weighted and rng.random() < 0.75 else candidates
            return str(rng.choice(pool))
        if kind is AnswerKind.VALVE_ID:
            ids = sorted(
                node.id for node in task.world.valve_nodes if node.id != expected.value
            )
            return rng.choice(ids) if ids else "V-99"
        if kind is AnswerKind.SENSOR_ID:
            ids = sorted(
                node.id for node in task.world.sensor_nodes if node.id != expected.value
            )
            return rng.choice(ids) if ids else "S-99"
        return "UNKNOWN"

    @staticmethod
    def _correct_reasoning(task: TaskRecord, expected) -> str:
        if task.task_type is TaskType.FLOW_REACHABILITY:
            return (
                "I followed the dark orthogonal pipe runs from the source pump, "
                "admitting flow only through green bow-tie valves. I did not treat "
                "crossing pipes without a junction dot as connected. At least one "
                "fully open route reaches the target tank."
            )
        if task.task_type is TaskType.FAULT_ISOLATION:
            return (
                "I enumerated the routes to the target tank and looked for the red "
                "barred valve that sits on every route. Opening the bypass route is "
                "not possible because the cross-tie or parallel branch has its own "
                "closed isolation state; one common closed valve remains."
            )
        if task.task_type is TaskType.CONDITIONAL_COUNTING:
            return (
                "I inspected every pipe segment touching the junction dot and counted "
                "only the adjacent valve symbols whose fill is green (OPEN). Red "
                "barred valves and non-valve symbols were excluded."
            )
        return (
            "I located each instrument bubble and followed its dashed leader to the "
            "pipe segment. I then inspected the valve terminating that segment and "
            "selected the instrument whose segment ends at a red barred valve."
        )

    @staticmethod
    def _error_reasoning(task: TaskRecord, expected, answer: str) -> str:
        if task.task_type is TaskType.FLOW_REACHABILITY:
            return (
                "I found a promising route but stopped at the first red valve, or "
                "treated a crossing line as a connection, which changed my final "
                "reachability judgement."
            )
        if task.task_type is TaskType.FAULT_ISOLATION:
            return (
                "I identified a nearby closed valve on the branch serving the tank "
                "instead of verifying that the selected valve lies on every route."
            )
        if task.task_type is TaskType.CONDITIONAL_COUNTING:
            return (
                "I miscounted the incident edges at the junction, likely including a "
                "closed valve or missing one of the branch connections."
            )
        return (
            "I matched the instrument to the nearest closed valve symbol rather than "
            "to the pipe segment that terminates at that valve."
        )
