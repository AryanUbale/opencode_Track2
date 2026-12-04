"""Procedural world synthesis and task compilation.

Generation is seed-deterministic and self-checking: before a world is rendered,
every compiled task is re-solved symbolically and an answer-invalidating
single-valve mutation must exist. If either check fails the generator retries
with a derived seed, so exported tasks are guaranteed mutation-testable.
"""

from __future__ import annotations

import hashlib
import random
import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from pid_factory.core.exceptions import GenerationError, InvalidRequestError
from pid_factory.core.logging import get_logger
from pid_factory.schemas.task import (
    ComplianceQuery,
    ConditionalCountingQuery,
    FaultIsolationQuery,
    FlowReachabilityQuery,
    GenerateDifficulty,
    GenerateRequest,
    GroundTruth,
    TaskRecord,
    TaskType,
)
from pid_factory.schemas.world import (
    DifficultyTier,
    Node,
    NodeKind,
    WorldState,
)
from pid_factory.services import topology
from pid_factory.services.renderer import PidRenderer, RenderOptions
from pid_factory.services.semantics import (
    closed_dominator_valves,
    find_answer_changing_mutation,
    is_reachable,
    open_valve_neighbours,
    solve_task,
    violating_sensors,
)

logger = get_logger(__name__)

MAX_ATTEMPTS = 24
COMMON_LEGEND = (
    "Graphical convention: green bow-tie valves are OPEN; red bowed valves "
    "with a blocking bar are CLOSED. A junction dot marks a real connection."
)


class _RetryWorld(Exception):
    """Internal signal that a candidate world cannot support every task."""


@dataclass(frozen=True)
class GeneratedWorld:
    world: WorldState
    image_png: bytes


@dataclass(frozen=True)
class GenerationResult:
    batch_id: str
    seed: int
    difficulty_label: str
    worlds: list[GeneratedWorld]
    tasks: list[TaskRecord]
    duration_ms: float


@dataclass
class _Scenario:
    fault_tank_role: str
    yes_tank_role: str
    fault_pump_id: str
    yes_pump_id: str
    counting_junction_id: str
    violation_sensor_id: str
    fault_iso_valve_id: str


def _new_id(prefix: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}{stamp}_{secrets.token_hex(3)}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class GeneratorService:
    """HTTP-agnostic task factory (also used by the headless CLI)."""

    def __init__(
        self,
        renderer: PidRenderer | None = None,
        *,
        max_worlds: int = 20,
    ) -> None:
        self.renderer = renderer or PidRenderer()
        self.max_worlds = max_worlds

    # ------------------------------------------------------------------
    def generate_batch(self, request: GenerateRequest) -> GenerationResult:
        started = time.perf_counter()
        if request.worlds > self.max_worlds:
            raise InvalidRequestError(
                f"worlds exceeds server limit ({self.max_worlds})"
            )
        base_seed = request.seed if request.seed is not None else secrets.randbits(32)
        batch_id = _new_id("b")
        worlds: list[GeneratedWorld] = []
        tasks: list[TaskRecord] = []
        selection_rng = random.Random(base_seed)
        mix_offset = selection_rng.randrange(3)

        for index in range(request.worlds):
            world_seed = (base_seed + index * 7919) & 0xFFFFFFFF
            difficulty = self._difficulty_for(
                index, request.difficulty, mix_offset, request.worlds
            )
            world_id = f"w_{batch_id}_{index:02d}"
            candidate = self._generate_world(
                world_seed=world_seed,
                world_id=world_id,
                batch_id=batch_id,
                difficulty=difficulty,
                requested_types=set(request.task_types),
                task_sequence=len(tasks) + 1,
                request=request,
            )
            worlds.append(candidate[0])
            tasks.extend(candidate[1])

        duration_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "generation batch complete",
            extra={
                "event": "generation_complete",
                "worlds": len(worlds),
                "tasks": len(tasks),
                "duration_ms": round(duration_ms, 2),
            },
        )
        return GenerationResult(
            batch_id=batch_id,
            seed=base_seed,
            difficulty_label=request.difficulty.value,
            worlds=worlds,
            tasks=tasks,
            duration_ms=duration_ms,
        )

    # ------------------------------------------------------------------
    def _difficulty_for(
        self,
        index: int,
        requested: GenerateDifficulty,
        mix_offset: int,
        world_count: int,
    ) -> DifficultyTier:
        if requested is not GenerateDifficulty.MIXED:
            return DifficultyTier(requested.value)
        tiers = [DifficultyTier.CLEAN, DifficultyTier.CLUTTERED, DifficultyTier.DEGRADED]
        if world_count == 1:
            return tiers[mix_offset % 3]
        return tiers[(index + mix_offset) % 3]

    # ------------------------------------------------------------------
    def _generate_world(
        self,
        *,
        world_seed: int,
        world_id: str,
        batch_id: str,
        difficulty: DifficultyTier,
        requested_types: set[TaskType],
        task_sequence: int,
        request: GenerateRequest,
    ) -> tuple[GeneratedWorld, list[TaskRecord]]:
        for attempt in range(MAX_ATTEMPTS):
            attempt_seed = (world_seed + attempt * 104729) & 0xFFFFFFFF
            try:
                return self._attempt_world(
                    attempt_seed=attempt_seed,
                    world_seed=world_seed,
                    world_id=world_id,
                    batch_id=batch_id,
                    difficulty=difficulty,
                    requested_types=requested_types,
                    task_sequence=task_sequence,
                    attempt=attempt,
                    request=request,
                )
            except _RetryWorld as retry:
                logger.debug(
                    "retrying world generation",
                    extra={"event": "generation_retry", "reason": str(retry)},
                )
                last_reason = str(retry)
                continue
        raise GenerationError(
            "unable to synthesize a mutation-testable world",
            detail=f"seed {world_seed}: {last_reason}",
        )

    # ------------------------------------------------------------------
    def _attempt_world(
        self,
        *,
        attempt_seed: int,
        world_seed: int,
        world_id: str,
        batch_id: str,
        difficulty: DifficultyTier,
        requested_types: set[TaskType],
        task_sequence: int,
        attempt: int,
        request: GenerateRequest,
    ) -> tuple[GeneratedWorld, list[TaskRecord]]:
        rng = random.Random(attempt_seed)

        # Build topology config from request
        topo_config = topology.TopologyConfig(
            family=request.topology_family,
            pump_count=(request.pump_count, request.pump_count),
            tank_count=(request.tank_count, request.tank_count),
            valve_count=(request.valve_count, request.valve_count),
            junction_count=(request.junction_count, request.junction_count),
            sensor_count=(request.sensor_count, request.sensor_count),
            jitter_amount=7.0,
            min_node_spacing=60.0,
            options={},
        )

        # Generate world using parametric topology
        world = topology.build_world(
            config=topo_config,
            seed=world_seed,
            world_id=world_id,
            difficulty=difficulty.value,
            rng=rng,
        )

        # Add scenario metadata
        world = world.model_copy(
            update={
                "metadata": {
                    **world.metadata,
                    "attempt": attempt,
                    "topology_family": request.topology_family.value,
                }
            }
        )

        # Compile tasks
        provisional = self._compile_tasks(
            world=world,
            batch_id=batch_id,
            requested_types=requested_types,
            task_sequence=task_sequence,
            rng=rng,
        )

        # Render with continuous options
        render_opts = request.render_options or RenderOptions.from_tier(difficulty)
        png = self.renderer.render(world, render_opts)
        checksum = _sha256(png)
        image_path = f"images/{world.world_id}.png"
        image_url = f"/artifacts/{image_path}"
        finalized = [
            task.model_copy(
                update={
                    "image_path": image_path,
                    "image_url": image_url,
                    "image_sha256": checksum,
                }
            )
            for task in provisional
        ]
        return GeneratedWorld(world=world, image_png=png), finalized

    # ------------------------------------------------------------------
    def _compile_tasks(
        self,
        *,
        world: WorldState,
        batch_id: str,
        requested_types: set[TaskType],
        task_sequence: int,
        rng: random.Random,
    ) -> list[TaskRecord]:
        """Compile all requested tasks for a world, ensuring mutation-testability."""
        tasks: list[TaskRecord] = []

        # Find pumps and tanks
        pumps = [n for n in world.nodes if n.kind is NodeKind.PUMP]
        tanks = [n for n in world.nodes if n.kind is NodeKind.TANK]
        junctions = [n for n in world.nodes if n.kind is NodeKind.JUNCTION]
        [n for n in world.nodes if n.kind is NodeKind.VALVE]
        sensors = [n for n in world.nodes if n.kind is NodeKind.SENSOR]

        if not pumps or not tanks:
            raise _RetryWorld("no pumps or tanks")

        # Build flow graph for reachability analysis
        # For now, use the existing semantics which expect the fixed topology
        # We'll need to adapt semantics to work with arbitrary topologies

        # Flow Reachability (YES + NO)
        if TaskType.FLOW_REACHABILITY in requested_types:
            yes_task, no_task = self._compile_reachability_tasks(
                world, batch_id, task_sequence, pumps, tanks, rng
            )
            if yes_task:
                tasks.append(yes_task)
                task_sequence += 1
            if no_task:
                tasks.append(no_task)
                task_sequence += 1

        # Fault Isolation
        if TaskType.FAULT_ISOLATION in requested_types:
            task = self._compile_fault_isolation_task(
                world, batch_id, task_sequence, pumps, tanks, rng
            )
            if task:
                tasks.append(task)
                task_sequence += 1

        # Conditional Counting
        if TaskType.CONDITIONAL_COUNTING in requested_types:
            task = self._compile_counting_task(
                world, batch_id, task_sequence, junctions, rng
            )
            if task:
                tasks.append(task)
                task_sequence += 1

        # Compliance Check
        if TaskType.COMPLIANCE_CHECK in requested_types:
            task = self._compile_compliance_task(
                world, batch_id, task_sequence, sensors, rng
            )
            if task:
                tasks.append(task)
                task_sequence += 1

        # Verify all tasks have valid mutations
        for task in tasks:
            if not solve_task(task):
                raise _RetryWorld(f"task {task.task_id} has no solution")
            mutation = find_answer_changing_mutation(task)
            if mutation is None:
                raise _RetryWorld(f"task {task.task_id} has no answer-changing mutation")

        return tasks

    def _compile_reachability_tasks(
        self,
        world: WorldState,
        batch_id: str,
        seq: int,
        pumps: list[Node],
        tanks: list[Node],
        rng: random.Random,
    ) -> tuple[TaskRecord | None, TaskRecord | None]:
        """Find one reachable and one unreachable pump-tank pair."""
        reachable_pairs = []
        unreachable_pairs = []

        for pump in pumps:
            for tank in tanks:
                reachable = is_reachable(world, pump.id, tank.id)
                if reachable:
                    reachable_pairs.append((pump.id, tank.id))
                else:
                    unreachable_pairs.append((pump.id, tank.id))

        yes_task = None
        no_task = None

        if reachable_pairs:
            pump_id, tank_id = rng.choice(reachable_pairs)
            query = FlowReachabilityQuery(pump_id=pump_id, tank_id=tank_id)
            gt = GroundTruth.boolean(True)
            yes_task = self._make_task(
                world, batch_id, seq, TaskType.FLOW_REACHABILITY, query, gt
            )

        if unreachable_pairs:
            pump_id, tank_id = rng.choice(unreachable_pairs)
            query = FlowReachabilityQuery(pump_id=pump_id, tank_id=tank_id)
            gt = GroundTruth.boolean(False)
            no_task = self._make_task(
                world, batch_id, seq + (1 if yes_task else 0), TaskType.FLOW_REACHABILITY, query, gt
            )

        return yes_task, no_task

    def _compile_fault_isolation_task(
        self,
        world: WorldState,
        batch_id: str,
        seq: int,
        pumps: list[Node],
        tanks: list[Node],
        rng: random.Random,
    ) -> TaskRecord | None:
        """Find a pump-tank pair blocked by exactly one closed dominator valve."""
        for pump in pumps:
            for tank in tanks:
                if is_reachable(world, pump.id, tank.id):
                    continue
                blockers = closed_dominator_valves(world, pump.id, tank.id)
                if len(blockers) == 1:
                    query = FaultIsolationQuery(pump_id=pump.id, tank_id=tank.id)
                    gt = GroundTruth.valve(blockers[0])
                    return self._make_task(
                        world, batch_id, seq, TaskType.FAULT_ISOLATION, query, gt
                    )
        return None

    def _compile_counting_task(
        self,
        world: WorldState,
        batch_id: str,
        seq: int,
        junctions: list[Node],
        rng: random.Random,
    ) -> TaskRecord | None:
        """Find a junction with 2+ incident open valves."""
        candidates = []
        for junction in junctions:
            open_valves = open_valve_neighbours(world, junction.id)
            if len(open_valves) >= 2:
                candidates.append((junction.id, len(open_valves)))

        if not candidates:
            return None

        junction_id, count = rng.choice(candidates)
        query = ConditionalCountingQuery(junction_id=junction_id)
        gt = GroundTruth.integer(count)
        return self._make_task(
            world, batch_id, seq, TaskType.CONDITIONAL_COUNTING, query, gt
        )

    def _compile_compliance_task(
        self,
        world: WorldState,
        batch_id: str,
        seq: int,
        sensors: list[Node],
        rng: random.Random,
    ) -> TaskRecord | None:
        """Find a world with exactly one violating sensor."""
        violations = violating_sensors(world)
        if len(violations) != 1:
            return None

        query = ComplianceQuery()
        gt = GroundTruth.sensor(violations[0])
        return self._make_task(
            world, batch_id, seq, TaskType.COMPLIANCE_CHECK, query, gt
        )

    def _make_task(
        self,
        world: WorldState,
        batch_id: str,
        seq: int,
        task_type: TaskType,
        query: FlowReachabilityQuery | FaultIsolationQuery | ConditionalCountingQuery | ComplianceQuery,
        gt: GroundTruth,
    ) -> TaskRecord:
        task_id = f"task_{batch_id}_{seq:03d}"
        question_templates = {
            TaskType.FLOW_REACHABILITY: (
                "Can fluid flow from pump {pump_id} to tank {tank_id} following open valves only? "
                "Finish with FINAL ANSWER: YES or FINAL ANSWER: NO."
            ),
            TaskType.FAULT_ISOLATION: (
                "Pump {pump_id} cannot deliver fluid to tank {tank_id}. "
                "Which single closed valve is the root cause? "
                "Answer with the valve ID (e.g., V-03). Finish with FINAL ANSWER: <valve ID>."
            ),
            TaskType.CONDITIONAL_COUNTING: (
                "How many OPEN valves are directly connected to junction {junction_id}? "
                "Count only immediately incident valves. Finish with FINAL ANSWER: <integer>."
            ),
            TaskType.COMPLIANCE_CHECK: (
                "One instrument reading is outside its normal operating range. "
                "Identify the non-compliant sensor by its ID (e.g., S-02). "
                "Finish with FINAL ANSWER: <instrument ID>."
            ),
        }
        question = question_templates[task_type].format(**query.model_dump())

        # Use placeholder SHA256 for provisional tasks (validated after render)
        placeholder_sha = "0" * 64
        return TaskRecord(
            task_id=task_id,
            batch_id=batch_id,
            task_type=task_type,
            difficulty=world.difficulty,
            question=question,
            query=query,
            ground_truth=gt,
            seed=world.seed,
            generation_notes=f"Topology: {world.metadata.get('topology_family', 'unknown')}",
            world=world,
            image_path="",
            image_url="",
            image_sha256=placeholder_sha,
            metadata={},
        )