"""Pure, deterministic P&ID semantics.

This module is the single source of truth for ground truth. It is used by the
generator (to compile answers) and by the validator/evaluator (to regrade),
so an LLM is never part of answer production or verification.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import networkx as nx
from networkx.algorithms.dominance import immediate_dominators

from pid_factory.schemas.task import (
    AnswerKind,
    ComplianceQuery,
    ConditionalCountingQuery,
    FaultIsolationQuery,
    FlowReachabilityQuery,
    GroundTruth,
    TaskRecord,
    TaskType,
)
from pid_factory.schemas.world import NodeKind, ValveState, WorldState


def build_flow_graph(world: WorldState) -> nx.DiGraph:
    """Topology graph including every pipe edge; sensors are isolated bubbles."""
    graph = nx.DiGraph()
    graph.add_nodes_from(node.id for node in world.nodes)
    graph.add_edges_from((edge.source, edge.target) for edge in world.edges)
    return graph


def open_flow_graph(world: WorldState) -> nx.DiGraph:
    """Flow graph with closed valves (and their incident edges) removed."""
    graph = build_flow_graph(world)
    for valve in world.valve_nodes:
        if valve.valve_state is ValveState.CLOSED:
            graph.remove_node(valve.id)
    return graph


def is_reachable(world: WorldState, source_id: str, target_id: str) -> bool:
    graph = open_flow_graph(world)
    if source_id not in graph or target_id not in graph:
        return False
    return nx.has_path(graph, source_id, target_id)


def _dominators_of(
    graph: nx.DiGraph, source_id: str, target_id: str
) -> set[str]:
    """Derive the full dominator set from networkx's immediate dominators."""
    if source_id not in graph or target_id not in graph:
        return set()
    try:
        immediate = immediate_dominators(graph, source_id)
    except nx.NetworkXError:
        return set()
    if target_id not in immediate:
        return set()
    dominators: set[str] = {target_id}
    current = target_id
    # Defensive bound: the chain can never exceed the node count.
    for _ in range(len(graph) + 1):
        if current == source_id:
            break
        parent = immediate.get(current)
        if parent is None or parent in dominators:
            break
        dominators.add(parent)
        current = parent
    return dominators


def dominator_valves(world: WorldState, source_id: str, target_id: str) -> list[str]:
    """Valves that lie on *every* directed route from source to target."""
    graph = build_flow_graph(world)
    dominators = _dominators_of(graph, source_id, target_id)
    if not dominators:
        return []
    valve_ids = {node.id for node in world.valve_nodes}
    return sorted(dominators & valve_ids)


def closed_dominator_valves(world: WorldState, source_id: str, target_id: str) -> list[str]:
    states = world.valve_states()
    return [
        valve_id
        for valve_id in dominator_valves(world, source_id, target_id)
        if states.get(valve_id) is ValveState.CLOSED
    ]


def reachable_tanks(world: WorldState, pump_id: str) -> list[str]:
    return sorted(
        node.id
        for node in world.nodes
        if node.kind is NodeKind.TANK and is_reachable(world, pump_id, node.id)
    )


def open_valve_neighbours(world: WorldState, junction_id: str) -> list[str]:
    """OPEN valves sharing a pipe segment with the junction (either direction)."""
    adjacent = world.neighbours(junction_id)
    return sorted(
        node.id
        for node in world.nodes
        if node.id in adjacent
        and node.kind is NodeKind.VALVE
        and node.valve_state is ValveState.OPEN
    )


def violating_sensors(world: WorldState) -> list[str]:
    """Instruments mounted on a pipe segment that terminates at a CLOSED valve."""
    states = world.valve_states()
    violations: list[str] = []
    for sensor in world.sensor_nodes:
        if not sensor.attached_edge_id:
            continue
        edge = world.edge(sensor.attached_edge_id)
        endpoints = (edge.source, edge.target)
        if any(states.get(endpoint) is ValveState.CLOSED for endpoint in endpoints):
            violations.append(sensor.id)
    return sorted(violations)


def solve_task(task: TaskRecord) -> GroundTruth | None:
    """Recompute the ground truth directly from the task's world + query."""
    world = task.world
    query = task.query

    if isinstance(query, FlowReachabilityQuery):
        return GroundTruth.boolean(is_reachable(world, query.pump_id, query.tank_id))

    if isinstance(query, FaultIsolationQuery):
        blockers = closed_dominator_valves(world, query.pump_id, query.tank_id)
        if len(blockers) != 1:
            return None
        if is_reachable(world, query.pump_id, query.tank_id):
            return None
        return GroundTruth.valve(blockers[0])

    if isinstance(query, ConditionalCountingQuery):
        return GroundTruth.integer(
            len(open_valve_neighbours(world, query.junction_id))
        )

    if isinstance(query, ComplianceQuery):
        violations = violating_sensors(world)
        if len(violations) != 1:
            return None
        return GroundTruth.sensor(violations[0])

    raise ValueError(f"unsupported task type {task.task_type}")


def apply_valve_state(
    world: WorldState, valve_id: str, new_state: ValveState
) -> WorldState:
    """Return a deep-copied world with exactly one valve state changed."""
    updated = world.model_copy(deep=True)
    for node in updated.nodes:
        if node.id == valve_id:
            if node.kind is not NodeKind.VALVE:
                raise ValueError(f"{valve_id} is not a valve")
            node.valve_state = new_state
            break
    else:
        raise KeyError(valve_id)
    updated.metadata = {**updated.metadata, "mutated_valve": valve_id}
    return updated


def normalize_answer_text(answer: GroundTruth | None) -> str | None:
    if answer is None:
        return None
    return answer.normalized()


def answers_equivalent(first: GroundTruth | None, second: GroundTruth | None) -> bool:
    if first is None or second is None:
        return first is None and second is None
    return first.kind is second.kind and first.normalized() == second.normalized()


@dataclass(frozen=True)
class MutationCandidate:
    valve_id: str
    from_state: ValveState
    to_state: ValveState
    mutated_world: WorldState
    answer_after: GroundTruth | None


def _preferred_valves(task: TaskRecord) -> list[str]:
    """Order candidate valves so the search finds an answer-changing flip fast."""
    world = task.world
    states = world.valve_states()
    preferences: list[str] = []

    if task.task_type is TaskType.FAULT_ISOLATION:
        answer = task.ground_truth.value
        if isinstance(answer, str):
            preferences.append(answer)
    elif task.task_type is TaskType.COMPLIANCE_CHECK:
        answer = task.ground_truth.value
        for sensor in world.sensor_nodes:
            if sensor.id == answer and sensor.attached_edge_id:
                edge = world.edge(sensor.attached_edge_id)
                for endpoint in (edge.source, edge.target):
                    if world.node(endpoint).kind is NodeKind.VALVE:
                        preferences.append(endpoint)
    elif task.task_type is TaskType.CONDITIONAL_COUNTING:
        query = task.query
        if isinstance(query, ConditionalCountingQuery):
            preferences.extend(
                node.id
                for node in world.nodes
                if node.id in world.neighbours(query.junction_id)
                and node.kind is NodeKind.VALVE
            )
    elif task.task_type is TaskType.FLOW_REACHABILITY:
        query = task.query
        if isinstance(query, FlowReachabilityQuery) and not task.ground_truth.value:
            preferences.extend(closed_dominator_valves(world, query.pump_id, query.tank_id))

    all_valves = sorted(states)
    ordered = list(dict.fromkeys(preferences))
    ordered.extend(valve_id for valve_id in all_valves if valve_id not in ordered)
    return ordered


def find_answer_changing_mutation(task: TaskRecord) -> MutationCandidate | None:
    """Find a single-valve flip whose recomputed answer invalidates the old one.

    A mutation to a state where the task has *no* valid answer (e.g. opening the
    only blocking valve) counts as invalidating the stale answer. Prefers
    mutations that yield a different, well-defined answer.
    """
    world = task.world
    states = world.valve_states()
    fallback: MutationCandidate | None = None

    for valve_id in _preferred_valves(task):
        current = states.get(valve_id)
        if current is None:
            continue
        flipped = ValveState.CLOSED if current is ValveState.OPEN else ValveState.OPEN
        mutated_world = apply_valve_state(world, valve_id, flipped)
        mutated_task = task.model_copy(update={"world": mutated_world})
        try:
            answer_after = solve_task(mutated_task)
        except (KeyError, ValueError):
            continue
        if answers_equivalent(task.ground_truth, answer_after):
            continue
        candidate = MutationCandidate(
            valve_id=valve_id,
            from_state=current,
            to_state=flipped,
            mutated_world=mutated_world,
            answer_after=answer_after,
        )
        if answer_after is not None:
            return candidate
        fallback = fallback or candidate
    return fallback


def describe_mutation_answer(answer: GroundTruth | None) -> str:
    if answer is None:
        return "no longer a well-posed answer"
    return answer.display


def extract_candidate_ids(world: WorldState, kind: AnswerKind) -> list[str]:
    """Valid answer vocabulary for realistic simulator mistakes."""
    if kind is AnswerKind.VALVE_ID:
        return sorted(node.id for node in world.nodes if node.kind is NodeKind.VALVE)
    if kind is AnswerKind.SENSOR_ID:
        return sorted(node.id for node in world.nodes if node.kind is NodeKind.SENSOR)
    return []


def summarize_world(world: WorldState) -> str:
    """Compact textual context for blind-mode prompts (no visual leakage)."""
    parts = [
        f"{len(world.valve_nodes)} valves (states omitted)",
        f"{len(world.sensor_nodes)} instruments",
        f"{len(world.edges)} pipe segments",
    ]
    return ", ".join(parts)


def iter_valve_ids(world: WorldState) -> Iterable[str]:
    for node in world.valve_nodes:
        yield node.id
