"""Semantic solver and mutation guarantees."""

from __future__ import annotations

import networkx as nx
import pytest

from pid_factory.schemas.task import (
    ConditionalCountingQuery,
    FaultIsolationQuery,
    FlowReachabilityQuery,
    TaskType,
)
from pid_factory.schemas.world import NodeKind, ValveState
from pid_factory.services.semantics import (
    answers_equivalent,
    apply_valve_state,
    closed_dominator_valves,
    dominator_valves,
    find_answer_changing_mutation,
    is_reachable,
    open_flow_graph,
    open_valve_neighbours,
    solve_task,
    violating_sensors,
)


def test_every_task_recomputes_to_stored_answer(batch) -> None:
    for task in batch.tasks:
        recomputed = solve_task(task)
        assert recomputed is not None, task.task_id
        assert answers_equivalent(recomputed, task.ground_truth), task.task_id


def test_flow_reachability_matches_networkx(batch) -> None:
    for task in batch.tasks:
        query = task.query
        if not isinstance(query, FlowReachabilityQuery):
            continue
        graph = open_flow_graph(task.world)
        expected = nx.has_path(graph, query.pump_id, query.tank_id)
        assert is_reachable(task.world, query.pump_id, query.tank_id) is expected
        assert bool(task.ground_truth.value) is expected


def test_fault_isolation_has_exactly_one_closed_dominator(batch) -> None:
    fault_tasks = [task for task in batch.tasks if task.task_type is TaskType.FAULT_ISOLATION]
    assert fault_tasks
    for task in fault_tasks:
        query = task.query
        assert isinstance(query, FaultIsolationQuery)
        blockers = closed_dominator_valves(task.world, query.pump_id, query.tank_id)
        assert blockers == [task.ground_truth.value]
        assert is_reachable(task.world, query.pump_id, query.tank_id) is False
        # A closed valve that dominates every route is the only valid answer.
        dominators = dominator_valves(task.world, query.pump_id, query.tank_id)
        assert task.ground_truth.value in dominators


def test_counting_matches_open_neighbours(batch) -> None:
    count_tasks = [task for task in batch.tasks if task.task_type is TaskType.CONDITIONAL_COUNTING]
    assert count_tasks
    for task in count_tasks:
        query = task.query
        assert isinstance(query, ConditionalCountingQuery)
        neighbours = open_valve_neighbours(task.world, query.junction_id)
        assert len(neighbours) == task.ground_truth.value
        for valve_id in neighbours:
            assert task.world.node(valve_id).valve_state is ValveState.OPEN


def test_compliance_has_exactly_one_violation(batch) -> None:
    compliance_tasks = [task for task in batch.tasks if task.task_type is TaskType.COMPLIANCE_CHECK]
    assert compliance_tasks
    for task in compliance_tasks:
        violations = violating_sensors(task.world)
        assert violations == [task.ground_truth.value]


def test_valve_flip_is_copy_on_write(batch) -> None:
    world = batch.worlds[0].world
    valve = next(node for node in world.valve_nodes)
    before = world.valve_states()
    mutated = apply_valve_state(
        world,
        valve.id,
        ValveState.CLOSED if valve.valve_state is ValveState.OPEN else ValveState.OPEN,
    )
    assert world.valve_states() == before
    assert mutated.valve_states() != before
    assert mutated.node(valve.id).valve_state is not valve.valve_state


@pytest.mark.parametrize("index", range(5))
def test_mutation_exists_and_changes_answer(batch, index: int) -> None:
    task = batch.tasks[index]
    candidate = find_answer_changing_mutation(task)
    assert candidate is not None
    assert candidate.valve_id != ""
    assert candidate.from_state is not candidate.to_state
    # Exactly one valve differs between the original and mutated worlds.
    original = task.world.valve_states()
    mutated = candidate.mutated_world.valve_states()
    differences = [key for key in original if original[key] is not mutated[key]]
    assert differences == [candidate.valve_id]
    assert not answers_equivalent(task.ground_truth, candidate.answer_after)


def test_world_contains_expected_industrial_components(batch) -> None:
    for generated in batch.worlds:
        world = generated.world
        # Parametric topology: node counts vary by configuration
        assert len(world.nodes) >= 18
        assert len(world.edges) >= 16
        assert len(world.valve_nodes) >= 7
        assert len(world.sensor_nodes) >= 3
        assert len([node for node in world.nodes if node.kind is NodeKind.PUMP]) >= 1
        assert len([node for node in world.nodes if node.kind is NodeKind.TANK]) >= 1
        closed = [node.id for node in world.valve_nodes if node.valve_state is ValveState.CLOSED]
        assert closed, "at least the fault isolation and one loop valve are closed"
