"""Typed P&ID world-state schema (the single source of truth per image)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

NODE_ID_PATTERN = r"^(P|T|J|V|S)-\d{2}$"
EDGE_ID_PATTERN = r"^E-\d{3}$"


class DifficultyTier(StrEnum):
    CLEAN = "clean"
    CLUTTERED = "cluttered"
    DEGRADED = "degraded_scan"


class TopologyFamily(StrEnum):
    FEED_TRANSFER = "feed_transfer"
    RECYCLE_LOOP = "recycle_loop"
    UTILITY_STATION = "utility_station"
    SERIES_PARALLEL = "series_parallel"
    CUSTOM = "custom"


class NodeKind(StrEnum):
    PUMP = "pump"
    TANK = "tank"
    JUNCTION = "junction"
    VALVE = "valve"
    SENSOR = "sensor"


class ValveState(StrEnum):
    OPEN = "open"
    CLOSED = "closed"


class ValveOrientation(StrEnum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


class Position(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: float
    y: float


class CanvasSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    width: int = Field(ge=320, le=4096)
    height: int = Field(ge=240, le=4096)


class Node(BaseModel):
    """A single P&ID symbol placed at an absolute canvas position."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=NODE_ID_PATTERN)
    kind: NodeKind
    position: Position
    valve_state: ValveState | None = None
    orientation: ValveOrientation | None = None
    attached_edge_id: str | None = Field(default=None, pattern=EDGE_ID_PATTERN)
    instrument_type: str | None = Field(default=None, max_length=4)

    @model_validator(mode="after")
    def _kind_specific_fields(self) -> Node:
        if self.kind is NodeKind.VALVE:
            if self.valve_state is None:
                raise ValueError(f"valve {self.id} must declare valve_state")
            if self.orientation is None:
                raise ValueError(f"valve {self.id} must declare orientation")
        else:
            if self.valve_state is not None:
                raise ValueError(f"non-valve {self.id} must not declare valve_state")
        if self.kind is NodeKind.SENSOR:
            if not self.attached_edge_id:
                raise ValueError(f"sensor {self.id} must declare attached_edge_id")
            if not self.instrument_type:
                raise ValueError(f"sensor {self.id} must declare instrument_type")
        else:
            if self.attached_edge_id is not None:
                raise ValueError(f"non-sensor {self.id} must not declare attached_edge_id")
        return self


class Edge(BaseModel):
    """A directed pipeline segment with a precomputed orthogonal polyline."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=EDGE_ID_PATTERN)
    source: str = Field(pattern=NODE_ID_PATTERN)
    target: str = Field(pattern=NODE_ID_PATTERN)
    route: list[Position] = Field(min_length=2, max_length=24)

    @model_validator(mode="after")
    def _validate_route(self) -> Edge:
        if self.source == self.target:
            raise ValueError(f"edge {self.id} is a self-loop")
        for first, second in zip(self.route, self.route[1:], strict=False):
            if abs(first.x - second.x) > 1e-6 and abs(first.y - second.y) > 1e-6:
                raise ValueError(f"edge {self.id} contains a non-orthogonal segment")
        return self


class WorldState(BaseModel):
    """Complete generated diagram sample; sufficient to render and grade."""

    model_config = ConfigDict(extra="forbid")

    world_id: str = Field(min_length=3, max_length=80)
    seed: int = Field(ge=0, le=2**32 - 1)
    difficulty: DifficultyTier
    canvas: CanvasSpec = CanvasSpec(width=1600, height=1000)
    nodes: list[Node] = Field(min_length=6)
    edges: list[Edge] = Field(min_length=4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _referential_integrity(self) -> WorldState:
        node_ids = [node.id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("node IDs must be unique")
        edge_ids = [edge.id for edge in self.edges]
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("edge IDs must be unique")
        known_nodes = set(node_ids)
        known_edges = set(edge_ids)
        for edge in self.edges:
            if edge.source not in known_nodes or edge.target not in known_nodes:
                raise ValueError(f"edge {edge.id} references an unknown node")
        for node in self.nodes:
            if node.attached_edge_id and node.attached_edge_id not in known_edges:
                raise ValueError(
                    f"sensor {node.id} references unknown edge {node.attached_edge_id}"
                )
        kinds = {node.kind for node in self.nodes}
        if NodeKind.PUMP not in kinds or NodeKind.TANK not in kinds:
            raise ValueError("world must contain at least one pump and one tank")
        self._assert_acyclic()
        return self

    def _assert_acyclic(self) -> None:
        """Kahn's algorithm over the directed flow graph."""
        successor: dict[str, list[str]] = {node.id: [] for node in self.nodes}
        indegree: dict[str, int] = {node.id: 0 for node in self.nodes}
        for edge in self.edges:
            successor[edge.source].append(edge.target)
            indegree[edge.target] += 1
        queue = [node_id for node_id, deg in indegree.items() if deg == 0]
        visited = 0
        while queue:
            current = queue.pop()
            visited += 1
            for target in successor[current]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
        if visited != len(self.nodes):
            raise ValueError("flow graph contains a cycle")

    # ------------------------------------------------------------------
    # Convenience accessors used by services (no hidden I/O).
    # ------------------------------------------------------------------
    def node(self, node_id: str) -> Node:
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(node_id)

    def edge(self, edge_id: str) -> Edge:
        for edge in self.edges:
            if edge.id == edge_id:
                return edge
        raise KeyError(edge_id)

    @property
    def valve_nodes(self) -> list[Node]:
        return [node for node in self.nodes if node.kind is NodeKind.VALVE]

    @property
    def sensor_nodes(self) -> list[Node]:
        return [node for node in self.nodes if node.kind is NodeKind.SENSOR]

    def valve_states(self) -> dict[str, ValveState]:
        return {node.id: node.valve_state for node in self.valve_nodes if node.valve_state}

    def neighbours(self, node_id: str) -> set[str]:
        adjacent: set[str] = set()
        for edge in self.edges:
            if edge.source == node_id:
                adjacent.add(edge.target)
            if edge.target == node_id:
                adjacent.add(edge.source)
        return adjacent
