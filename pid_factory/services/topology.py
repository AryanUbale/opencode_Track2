"""Parametric P&ID topology generation.

Replaces the fixed 18-node blueprint with configurable graph families:
- feed_transfer: classic pump→tank with parallel control loop
- recycle_loop: reactor with recycle stream and purge
- utility_station: steam/air/water headers with multiple consumers
- series_parallel: configurable series/parallel pump arrangements
- custom: user-defined node/edge specifications

All generation is seed-deterministic with collision-aware layout.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pid_factory.schemas.world import (
    CanvasSpec,
    Edge,
    Node,
    NodeKind,
    Position,
    ValveOrientation,
    ValveState,
    WorldState,
)

CANVAS = CanvasSpec(width=1600, height=1000)

# Reserved areas for header, legend, title block
RESERVED_RECTS: tuple[tuple[float, float, float, float], ...] = (
    (30.0, 20.0, 1570.0, 92.0),     # header strip
    (36.0, 798.0, 664.0, 980.0),    # legend panel
    (998.0, 818.0, 1570.0, 980.0),  # title block
)

# Node rendering extents (half-width, half-height)
NODE_EXTENTS: dict[NodeKind, dict[ValveOrientation | None, tuple[float, float]]] = {
    NodeKind.PUMP: {None: (38.0, 38.0)},
    NodeKind.TANK: {None: (54.0, 64.0)},
    NodeKind.JUNCTION: {None: (8.0, 8.0)},
    NodeKind.VALVE: {
        ValveOrientation.HORIZONTAL: (30.0, 22.0),
        ValveOrientation.VERTICAL: (22.0, 30.0),
        None: (30.0, 22.0),
    },
    NodeKind.SENSOR: {None: (33.0, 28.0)},
}


class TopologyFamily(StrEnum):
    FEED_TRANSFER = "feed_transfer"
    RECYCLE_LOOP = "recycle_loop"
    UTILITY_STATION = "utility_station"
    SERIES_PARALLEL = "series_parallel"
    CUSTOM = "custom"


@dataclass(frozen=True)
class TopologyConfig:
    """Configuration for a topology family."""
    family: TopologyFamily
    # Node count ranges (will be clamped to valid ranges per family)
    pump_count: tuple[int, int] = (1, 4)
    tank_count: tuple[int, int] = (1, 4)
    valve_count: tuple[int, int] = (4, 16)
    junction_count: tuple[int, int] = (2, 8)
    sensor_count: tuple[int, int] = (2, 6)
    # Layout parameters
    jitter_amount: float = 8.0
    min_node_spacing: float = 60.0
    # Family-specific options
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NodeSpec:
    """Specification for a node to be placed."""
    role: str
    kind: NodeKind
    preferred_position: tuple[float, float] | None = None
    valve_state: ValveState | None = None
    orientation: ValveOrientation | None = None
    instrument_type: str | None = None
    attached_edge_role: str | None = None


@dataclass(frozen=True)
class EdgeSpec:
    """Specification for an edge between roles."""
    role_key: str
    source_role: str
    target_role: str
    lane: float = 0.0


def node_extent(kind: NodeKind, orientation: ValveOrientation | None = None) -> tuple[float, float]:
    """Get rendering half-extents for a node kind."""
    extents = NODE_EXTENTS.get(kind, {})
    return extents.get(orientation, extents.get(None, (28.0, 24.0)))


def node_collision_box(node: Node) -> tuple[float, float, float, float]:
    """Get collision box for a node with padding."""
    hx, hy = node_extent(node.kind, node.orientation)
    padding = 8.0
    return (
        node.position.x - hx - padding,
        node.position.y - hy - padding,
        node.position.x + hx + padding,
        node.position.y + hy + padding,
    )


def _intersects(box1: tuple[float, float, float, float], box2: tuple[float, float, float, float]) -> bool:
    return not (box1[2] <= box2[0] or box1[0] >= box2[2] or box1[3] <= box2[1] or box1[1] >= box2[3])


def _dedupe(points: list[Position]) -> list[Position]:
    cleaned: list[Position] = []
    for point in points:
        if cleaned and abs(cleaned[-1].x - point.x) < 0.5 and abs(cleaned[-1].y - point.y) < 0.5:
            continue
        cleaned.append(point)
    return cleaned


def _side_towards(source: Node, target: Node) -> str:
    dx = target.position.x - source.position.x
    dy = target.position.y - source.position.y

    if source.kind is NodeKind.VALVE:
        if source.orientation is ValveOrientation.VERTICAL:
            return "bottom" if dy >= 0 else "top"
        return "right" if dx >= 0 else "left"

    if target.kind is NodeKind.VALVE and target.orientation is ValveOrientation.HORIZONTAL:
        return "right" if dx >= 0 else "left"
    if target.kind is NodeKind.VALVE and target.orientation is ValveOrientation.VERTICAL:
        return "bottom" if dy >= 0 else "top"

    if abs(dx) >= abs(dy):
        return "right" if dx >= 0 else "left"
    return "bottom" if dy >= 0 else "top"


def _anchor(node: Node, side: str) -> Position:
    hx, hy = node_extent(node.kind, node.orientation)
    if side == "right":
        return Position(x=node.position.x + hx, y=node.position.y)
    if side == "left":
        return Position(x=node.position.x - hx, y=node.position.y)
    if side == "bottom":
        return Position(x=node.position.x, y=node.position.y + hy)
    return Position(x=node.position.x, y=node.position.y - hy)


def _is_horizontal(side: str) -> bool:
    return side in ("left", "right")


def route_edge(source: Node, target: Node, lane: float = 0.0) -> list[Position]:
    """Manhattan route between two symbols respecting valve port orientation."""
    source_side = _side_towards(source, target)
    target_side = {"right": "left", "left": "right", "bottom": "top", "top": "bottom"}[_side_towards(target, source)]
    start = _anchor(source, source_side)
    end = _anchor(target, target_side)
    h_start = _is_horizontal(source_side)
    h_end = _is_horizontal(target_side)

    if h_start and h_end:
        if abs(start.y - end.y) < 0.75:
            return _dedupe([start, Position(x=end.x, y=start.y)])
        horizontal_span = abs(end.x - start.x)
        if horizontal_span < 40:
            elbow_x = (start.x + end.x) / 2
        elif source.kind is NodeKind.JUNCTION:
            elbow_x = start.x + 46 + lane
        elif target.kind is NodeKind.JUNCTION:
            elbow_x = end.x - 46 - lane
        else:
            elbow_x = (start.x + end.x) / 2 + lane
        return _dedupe([start, Position(x=elbow_x, y=start.y), Position(x=elbow_x, y=end.y), end])

    if not h_start and not h_end:
        if abs(start.x - end.x) < 0.75:
            return _dedupe([start, Position(x=start.x, y=end.y)])
        if source.kind is NodeKind.JUNCTION:
            elbow_y = start.y + 40 + lane
        elif target.kind is NodeKind.JUNCTION:
            elbow_y = end.y - 40 - lane
        else:
            elbow_y = (start.y + end.y) / 2 + lane
        return _dedupe([start, Position(x=start.x, y=elbow_y), Position(x=end.x, y=elbow_y), end])

    if h_start:
        return _dedupe([start, Position(x=end.x, y=start.y), end])
    return _dedupe([start, Position(x=start.x, y=end.y), end])


def build_routes(
    nodes: dict[str, Node],
    edge_specs: list[EdgeSpec],
    role_to_id: dict[str, str] | None = None,
) -> list[Edge]:
    routes: list[Edge] = []
    for index, spec in enumerate(edge_specs, start=1):
        src_role = spec.source_role
        tgt_role = spec.target_role
        if role_to_id:
            src_id = role_to_id[src_role]
            tgt_id = role_to_id[tgt_role]
            source = nodes[src_id]
            target = nodes[tgt_id]
        else:
            source = nodes[src_role]
            target = nodes[tgt_role]
        polyline = route_edge(source, target, spec.lane)
        routes.append(Edge(id=f"E-{index:03d}", source=source.id, target=target.id, route=polyline))
    return routes


# ============================================================
# Topology Family Generators
# ============================================================

def generate_feed_transfer(rng: random.Random, config: TopologyConfig) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    """Classic feed/transfer: 2 pumps, 2 tanks, parallel control loop, cross-tie."""
    pump_count = rng.randint(*config.pump_count)
    tank_count = rng.randint(*config.tank_count)
    pump_count = max(1, min(pump_count, 4))
    tank_count = max(1, min(tank_count, 4))

    # Base layout positions for 2x2 grid
    roles: list[NodeSpec] = []
    edges: list[EdgeSpec] = []

    # Pumps (left side)
    for i in range(pump_count):
        y = 250 + i * 400 / max(1, pump_count - 1) if pump_count > 1 else 495
        roles.append(NodeSpec(f"pump_{i}", NodeKind.PUMP, (165.0, y)))

    # Intake valves
    for i in range(pump_count):
        roles.append(NodeSpec(f"intake_{i}", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))

    # Branch junction
    branch_y = 495
    roles.append(NodeSpec("branch", NodeKind.JUNCTION, (490.0, branch_y)))

    # Parallel loop valves + junctions
    loop_positions = []
    for i in range(2):
        y = 380 + i * 230
        roles.append(NodeSpec(f"loop_{i}", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))
        loop_positions.append(y)

    # Merge junction
    roles.append(NodeSpec("merge", NodeKind.JUNCTION, (800.0, branch_y)))

    # Outlet valves + tank junctions
    for i in range(tank_count):
        y = 315 + i * 360
        roles.append(NodeSpec(f"out_{i}", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))
        roles.append(NodeSpec(f"jt_{i}", NodeKind.JUNCTION, (1105.0, y)))

    # Cross-tie (if >1 tank)
    if tank_count > 1:
        roles.append(NodeSpec("cross", NodeKind.VALVE, valve_state=ValveState.CLOSED, orientation=ValveOrientation.VERTICAL))
        roles.append(NodeSpec("cross_jt", NodeKind.JUNCTION, (1205.0, 495)))

    # Isolation valves + tanks
    for i in range(tank_count):
        y = 315 + i * 360
        roles.append(NodeSpec(f"iso_{i}", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))
        roles.append(NodeSpec(f"tank_{i}", NodeKind.TANK, (1450.0, y)))

    # Build edges
    for i in range(pump_count):
        edges.append(EdgeSpec(f"pump_{i}__intake_{i}", f"pump_{i}", f"intake_{i}"))
        edges.append(EdgeSpec(f"intake_{i}__branch", f"intake_{i}", "branch"))

    for i in range(2):
        edges.append(EdgeSpec(f"branch__loop_{i}", "branch", f"loop_{i}", 18.0 if i == 0 else 42.0))
        edges.append(EdgeSpec(f"loop_{i}__merge", f"loop_{i}", "merge", 18.0 if i == 0 else 42.0))

    for i in range(tank_count):
        lane = 16.0 if i == 0 else 36.0
        edges.append(EdgeSpec(f"merge__out_{i}", "merge", f"out_{i}", lane))
        edges.append(EdgeSpec(f"out_{i}__jt_{i}", f"out_{i}", f"jt_{i}"))

    if tank_count > 1:
        edges.append(EdgeSpec("jt_0__cross", "jt_0", "cross", 12.0))
        edges.append(EdgeSpec("cross__jt_1", "cross", "jt_1", 12.0))

    for i in range(tank_count):
        edges.append(EdgeSpec(f"jt_{i}__iso_{i}", f"jt_{i}", f"iso_{i}"))
        edges.append(EdgeSpec(f"iso_{i}__tank_{i}", f"iso_{i}", f"tank_{i}"))

    return roles, edges


def generate_recycle_loop(rng: random.Random, config: TopologyConfig) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    """Reactor with recycle stream, purge, and makeup."""
    roles: list[NodeSpec] = []
    edges: list[EdgeSpec] = []

    # Feed pump
    roles.append(NodeSpec("feed_pump", NodeKind.PUMP, (165.0, 495)))
    roles.append(NodeSpec("feed_valve", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))

    # Reactor (tank)
    roles.append(NodeSpec("reactor", NodeKind.TANK, (800.0, 495)))

    # Recycle loop
    roles.append(NodeSpec("recycle_junction", NodeKind.JUNCTION, (1100.0, 350)))
    roles.append(NodeSpec("recycle_valve", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.VERTICAL))
    roles.append(NodeSpec("recycle_pump", NodeKind.PUMP, (1300.0, 350)))
    roles.append(NodeSpec("recycle_cooler_junction", NodeKind.JUNCTION, (1300.0, 550)))

    # Purge
    roles.append(NodeSpec("purge_valve", NodeKind.VALVE, valve_state=ValveState.CLOSED, orientation=ValveOrientation.HORIZONTAL))
    roles.append(NodeSpec("purge_tank", NodeKind.TANK, (1500.0, 350)))

    # Makeup
    roles.append(NodeSpec("makeup_valve", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))
    roles.append(NodeSpec("makeup_source", NodeKind.TANK, (150.0, 650)))

    # Product outlet
    roles.append(NodeSpec("product_valve", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))
    roles.append(NodeSpec("product_tank", NodeKind.TANK, (1450.0, 650)))

    # Edges
    edges.extend([
        EdgeSpec("feed_pump__feed_valve", "feed_pump", "feed_valve"),
        EdgeSpec("feed_valve__reactor", "feed_valve", "reactor"),
        EdgeSpec("reactor__recycle_junction", "reactor", "recycle_junction"),
        EdgeSpec("recycle_junction__recycle_valve", "recycle_junction", "recycle_valve"),
        EdgeSpec("recycle_valve__recycle_pump", "recycle_valve", "recycle_pump"),
        EdgeSpec("recycle_pump__recycle_cooler", "recycle_pump", "recycle_cooler_junction"),
        EdgeSpec("recycle_cooler__reactor", "recycle_cooler_junction", "reactor"),
        EdgeSpec("recycle_junction__purge", "recycle_junction", "purge_valve"),
        EdgeSpec("purge_valve__purge_tank", "purge_valve", "purge_tank"),
        EdgeSpec("makeup_source__makeup_valve", "makeup_source", "makeup_valve"),
        EdgeSpec("makeup_valve__reactor", "makeup_valve", "reactor"),
        EdgeSpec("reactor__product_valve", "reactor", "product_valve"),
        EdgeSpec("product_valve__product_tank", "product_valve", "product_tank"),
    ])

    return roles, edges


def generate_utility_station(rng: random.Random, config: TopologyConfig) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    """Utility header (steam/air/water) with multiple consumers."""
    config.options.get("header_type", "steam")
    consumer_count = config.options.get("consumer_count", 3)

    roles: list[NodeSpec] = []
    edges: list[EdgeSpec] = []

    # Header supply
    roles.append(NodeSpec("supply_pump", NodeKind.PUMP, (165.0, 495)))
    roles.append(NodeSpec("supply_valve", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))
    roles.append(NodeSpec("header_jt", NodeKind.JUNCTION, (400.0, 495)))

    # Header line (horizontal)
    for i in range(consumer_count + 1):
        x = 400 + i * 250
        roles.append(NodeSpec(f"header_jt_{i}", NodeKind.JUNCTION, (x, 495)))
        if i > 0:
            edges.append(EdgeSpec(f"header_{i-1}__{i}", f"header_jt_{i-1}", f"header_jt_{i}"))

    # Consumers (vertical drops)
    for i in range(consumer_count):
        x = 650 + i * 250
        roles.append(NodeSpec(f"consumer_{i}_valve", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.VERTICAL))
        roles.append(NodeSpec(f"consumer_{i}_jt", NodeKind.JUNCTION, (x, 650)))
        roles.append(NodeSpec(f"consumer_{i}", NodeKind.TANK, (x, 800)))

        edges.append(EdgeSpec(f"header__consumer_{i}", f"header_jt_{i+1}", f"consumer_{i}_valve"))
        edges.append(EdgeSpec(f"consumer_{i}_valve__jt", f"consumer_{i}_valve", f"consumer_{i}_jt"))
        edges.append(EdgeSpec(f"consumer_{i}_jt__tank", f"consumer_{i}_jt", f"consumer_{i}"))

    # Pressure relief
    roles.append(NodeSpec("relief_valve", NodeKind.VALVE, valve_state=ValveState.CLOSED, orientation=ValveOrientation.VERTICAL))
    roles.append(NodeSpec("vent", NodeKind.TANK, (1550.0, 200)))
    edges.append(EdgeSpec("header__relief", "header_jt_0", "relief_valve"))
    edges.append(EdgeSpec("relief__vent", "relief_valve", "vent"))

    return roles, edges


def generate_series_parallel(rng: random.Random, config: TopologyConfig) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    """Configurable series/parallel pump arrangements feeding tanks."""
    pump_count = rng.randint(*config.pump_count)
    tank_count = rng.randint(*config.tank_count)
    arrangement = config.options.get("arrangement", "parallel")  # "series", "parallel", "hybrid"

    roles: list[NodeSpec] = []
    edges: list[EdgeSpec] = []

    if arrangement == "series":
        # Series chain
        prev_role = None
        for i in range(pump_count):
            y = 300 + i * 400 / max(1, pump_count - 1) if pump_count > 1 else 495
            roles.append(NodeSpec(f"pump_{i}", NodeKind.PUMP, (165.0, y)))
            roles.append(NodeSpec(f"pump_{i}_valve", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))
            if prev_role:
                edges.append(EdgeSpec(f"{prev_role}__pump_{i}_valve", prev_role, f"pump_{i}_valve"))
            prev_role = f"pump_{i}_valve"
        # Final discharge to tanks
        roles.append(NodeSpec("discharge_jt", NodeKind.JUNCTION, (600.0, 495)))
        edges.append(EdgeSpec(f"{prev_role}__discharge", prev_role, "discharge_jt"))

    elif arrangement == "parallel":
        # Parallel pumps to common header
        roles.append(NodeSpec("suction_jt", NodeKind.JUNCTION, (300.0, 495)))
        for i in range(pump_count):
            y = 300 + i * 400 / max(1, pump_count - 1) if pump_count > 1 else 495
            roles.append(NodeSpec(f"pump_{i}", NodeKind.PUMP, (165.0, y)))
            roles.append(NodeSpec(f"pump_{i}_valve", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))
            edges.append(EdgeSpec(f"pump_{i}__valve", f"pump_{i}", f"pump_{i}_valve"))
            edges.append(EdgeSpec(f"pump_{i}_valve__suction", f"pump_{i}_valve", "suction_jt"))
        roles.append(NodeSpec("discharge_jt", NodeKind.JUNCTION, (600.0, 495)))
        edges.append(EdgeSpec("suction__discharge", "suction_jt", "discharge_jt"))

    else:  # hybrid
        # Series pairs in parallel
        pair_count = max(1, pump_count // 2)
        roles.append(NodeSpec("suction_jt", NodeKind.JUNCTION, (300.0, 495)))
        for p in range(pair_count):
            y = 350 + p * 300
            for s in range(2):
                idx = p * 2 + s
                if idx >= pump_count:
                    break
                roles.append(NodeSpec(f"pump_{idx}", NodeKind.PUMP, (165.0, y - 50 + s * 100)))
                roles.append(NodeSpec(f"pump_{idx}_valve", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))
                edges.append(EdgeSpec(f"pump_{idx}__valve", f"pump_{idx}", f"pump_{idx}_valve"))
                if s == 0:
                    edges.append(EdgeSpec(f"pump_{idx}_valve__suction", f"pump_{idx}_valve", "suction_jt"))
                else:
                    edges.append(EdgeSpec(f"pump_{idx-1}_valve__pump_{idx}_valve", f"pump_{idx-1}_valve", f"pump_{idx}_valve"))
        roles.append(NodeSpec("discharge_jt", NodeKind.JUNCTION, (600.0, 495)))
        edges.append(EdgeSpec(f"pump_{pump_count-1}_valve__discharge", f"pump_{pump_count-1}_valve", "discharge_jt"))

    # Distribution to tanks
    for i in range(tank_count):
        x = 800 + i * 200
        roles.append(NodeSpec(f"dist_{i}_valve", NodeKind.VALVE, valve_state=ValveState.OPEN, orientation=ValveOrientation.HORIZONTAL))
        roles.append(NodeSpec(f"dist_{i}_jt", NodeKind.JUNCTION, (x, 495)))
        roles.append(NodeSpec(f"tank_{i}", NodeKind.TANK, (x, 300 if i % 2 == 0 else 690)))
        edges.append(EdgeSpec(f"discharge__dist_{i}", "discharge_jt", f"dist_{i}_valve"))
        edges.append(EdgeSpec(f"dist_{i}_valve__jt", f"dist_{i}_valve", f"dist_{i}_jt"))
        edges.append(EdgeSpec(f"dist_{i}_jt__tank_{i}", f"dist_{i}_jt", f"tank_{i}"))

    return roles, edges


def generate_topology(config: TopologyConfig, rng: random.Random) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    """Dispatch to family-specific generator."""
    generators = {
        TopologyFamily.FEED_TRANSFER: generate_feed_transfer,
        TopologyFamily.RECYCLE_LOOP: generate_recycle_loop,
        TopologyFamily.UTILITY_STATION: generate_utility_station,
        TopologyFamily.SERIES_PARALLEL: generate_series_parallel,
    }
    generator = generators.get(config.family)
    if not generator:
        raise ValueError(f"Unknown topology family: {config.family}")
    return generator(rng, config)


# ============================================================
# Layout Solver: Position Assignment + Collision Avoidance
# ============================================================

def assign_positions(
    node_specs: list[NodeSpec],
    rng: random.Random,
    jitter: float = 8.0,
    min_spacing: float = 60.0,
) -> dict[str, tuple[float, float]]:
    """Assign canvas positions to node roles with jitter and collision avoidance."""
    positions: dict[str, tuple[float, float]] = {}
    occupied_boxes: list[tuple[float, float, float, float]] = list(RESERVED_RECTS)

    # First pass: use preferred positions with jitter
    for spec in node_specs:
        if spec.preferred_position:
            base_x, base_y = spec.preferred_position
        else:
            # Fallback: distribute in available space
            base_x = rng.uniform(100, 1500)
            base_y = rng.uniform(150, 850)

        # Apply jitter
        for _attempt in range(20):
            dx = rng.uniform(-jitter, jitter)
            dy = rng.uniform(-jitter, jitter)
            x = round(base_x + dx, 2)
            y = round(base_y + dy, 2)

            # Check collision
            hx, hy = node_extent(spec.kind, spec.orientation)
            box = (x - hx - 8, y - hy - 8, x + hx + 8, y + hy + 8)
            if box[0] < 24 or box[1] < 104 or box[2] > CANVAS.width - 24:
                continue
            if box[3] > CANVAS.height - 14:
                continue
            if any(_intersects(box, other) for other in occupied_boxes):
                continue

            positions[spec.role] = (x, y)
            occupied_boxes.append(box)
            break
        else:
            # Fallback: place anywhere
            positions[spec.role] = (base_x, base_y)

    return positions


def place_sensors(
    world: WorldState,
    sensor_specs: list[NodeSpec],
    rng: random.Random,
) -> dict[str, Position]:
    """Place instrument bubbles on their attached edges without overlaps."""
    occupied: list[tuple[float, float, float, float]] = list(RESERVED_RECTS)
    for node in world.nodes:
        occupied.append(node_collision_box(node))

    placements: dict[str, Position] = {}
    bubble_half_w, bubble_half_h = 33.0, 28.0

    for spec in sensor_specs:
        edge = world.edge(spec.attached_edge_role)
        candidates: list[tuple[float, Position]] = []

        for first, second in zip(edge.route, edge.route[1:], strict=False):
            seg_len = math.dist((first.x, first.y), (second.x, second.y))
            if seg_len < 50:
                continue
            mid_x = (first.x + second.x) / 2
            mid_y = (first.y + second.y) / 2
            horizontal = abs(first.y - second.y) < 0.75
            for offset in (58.0, 82.0, 108.0):
                for slide in (0.0, -42.0, 42.0, -78.0, 78.0):
                    if horizontal:
                        x = mid_x + slide
                        for direction in (-1.0, 1.0):
                            candidates.append((seg_len, Position(x=x, y=mid_y + direction * offset)))
                    else:
                        y = mid_y + slide
                        for direction in (-1.0, 1.0):
                            candidates.append((seg_len, Position(x=mid_x + direction * offset, y=y)))

        rng.shuffle(candidates)
        candidates.sort(key=lambda item: -item[0])

        chosen: Position | None = None
        for _, candidate in candidates:
            box = (
                candidate.x - bubble_half_w,
                candidate.y - bubble_half_h,
                candidate.x + bubble_half_w,
                candidate.y + bubble_half_h,
            )
            if box[0] < 24 or box[1] < 104 or box[2] > CANVAS.width - 24:
                continue
            if box[3] > CANVAS.height - 14:
                continue
            if any(_intersects(box, other) for other in occupied):
                continue
            if any(
                _intersects(
                    box,
                    (
                        p.x - bubble_half_w,
                        p.y - bubble_half_h,
                        p.x + bubble_half_w,
                        p.y + bubble_half_h,
                    ),
                )
                for p in placements.values()
            ):
                continue
            chosen = candidate
            break

        if chosen is None:
            segments = list(zip(edge.route, edge.route[1:], strict=False))
            first, second = segments[0] if segments else (edge.route[0], edge.route[0])
            chosen = Position(
                x=max(70.0, min((first.x + second.x) / 2, CANVAS.width - 90.0)),
                y=max(160.0, min((first.y + second.y) / 2 + 90.0, CANVAS.height - 90.0)),
            )

        placements[spec.role] = chosen
        occupied.append((
            chosen.x - bubble_half_w,
            chosen.y - bubble_half_h,
            chosen.x + bubble_half_w,
            chosen.y + bubble_half_h,
        ))

    return placements


# ============================================================
# Valve State Assignment (Scenario Logic)
# ============================================================

@dataclass(frozen=True)
class ValveScenario:
    """Valve states and scenario metadata for task compilation."""
    states: dict[str, ValveState]
    fault_side: str
    open_loop: str
    cross_tie_state: ValveState
    fault_tank_role: str
    violation_edge_role: str


def assign_valve_states(
    node_specs: list[NodeSpec],
    rng: random.Random,
    config: TopologyConfig,
) -> ValveScenario:
    """Assign valve states ensuring mutation-testable scenarios."""
    valve_roles = [spec.role for spec in node_specs if spec.kind is NodeKind.VALVE]
    states = {role: ValveState.OPEN for role in valve_roles}

    # Identify isolation valves (connected to tanks)
    iso_roles = [r for r in valve_roles if r.startswith("iso_")]
    if not iso_roles:
        # Fallback: any valve near a tank
        iso_roles = [r for r in valve_roles if "tank" in r or "out" in r]

    fault_side = rng.choice(["0", "1"]) if len(iso_roles) >= 2 else "0"
    fault_iso = f"iso_{fault_side}"
    if fault_iso in states:
        states[fault_iso] = ValveState.CLOSED

    # Loop valves
    loop_roles = [r for r in valve_roles if r.startswith("loop_")]
    if loop_roles:
        open_loop = rng.choice(loop_roles)
        for r in loop_roles:
            states[r] = ValveState.OPEN if r == open_loop else ValveState.CLOSED

    # Cross-tie
    cross_roles = [r for r in valve_roles if r.startswith("cross")]
    if cross_roles:
        if fault_side == "0":
            states[cross_roles[0]] = ValveState.CLOSED
        else:
            states[cross_roles[0]] = rng.choice([ValveState.OPEN, ValveState.CLOSED])

    # Determine fault tank and violation edge
    fault_tank = f"tank_{fault_side}"
    violation_edge = f"iso_{fault_side}__tank_{fault_side}"

    return ValveScenario(
        states=states,
        fault_side=fault_side,
        open_loop=open_loop if loop_roles else "loop_0",
        cross_tie_state=states.get(cross_roles[0], ValveState.CLOSED) if cross_roles else ValveState.CLOSED,
        fault_tank_role=fault_tank,
        violation_edge_role=violation_edge,
    )


# ============================================================
# World Assembly
# ============================================================

def build_world(
    config: TopologyConfig,
    seed: int,
    world_id: str,
    difficulty: str,
    rng: random.Random,
) -> WorldState:
    """Generate a complete WorldState from a topology config."""
    # Generate topology
    node_specs, edge_specs = generate_topology(config, rng)

    # Assign positions
    positions = assign_positions(node_specs, rng, config.jitter_amount, config.min_node_spacing)

    # Assign valve states
    valve_scenario = assign_valve_states(node_specs, rng, config)

    # Collect auto-added sensor roles
    sensor_specs_for_ids = [s for s in node_specs if s.kind is NodeKind.SENSOR]
    extra_sensor_roles = []
    if not sensor_specs_for_ids:
        # Will auto-add 3 sensors: sensor_0, sensor_1, sensor_2
        extra_sensor_roles = ["sensor_0", "sensor_1", "sensor_2"]

    # Assign standard IDs to roles (P-01, T-01, V-01, J-01, S-01)
    role_to_id = assign_standard_ids(node_specs, rng, extra_sensor_roles)

    # Build base nodes (without sensors) with proper IDs
    base_nodes: list[Node] = []
    for spec in node_specs:
        if spec.kind is NodeKind.SENSOR:
            continue
        x, y = positions.get(spec.role, (100.0, 100.0))
        extra = {}
        if spec.kind is NodeKind.VALVE:
            extra = {
                "valve_state": valve_scenario.states.get(spec.role, ValveState.OPEN),
                "orientation": spec.orientation or ValveOrientation.HORIZONTAL,
            }
        base_nodes.append(Node(
            id=role_to_id[spec.role],
            kind=spec.kind,
            position=Position(x=x, y=y),
            **extra,
        ))

    # Build edges with remapped IDs
    node_map = {role_to_id[spec.role]: n for spec, n in zip(node_specs, base_nodes, strict=False) if spec.kind is not NodeKind.SENSOR}
    edges = build_routes(node_map, edge_specs, role_to_id)

    # Create provisional world for sensor placement
    provisional = WorldState(
        world_id=world_id,
        seed=seed,
        difficulty=difficulty,
        canvas=CANVAS,
        nodes=base_nodes,
        edges=edges,
        metadata={"generator": f"topology_{config.family.value}", "config": config.options},
    )

    # Create edge role_key -> edge_id mapping
    edge_role_to_id = {}
    for spec in edge_specs:
        src_id = role_to_id.get(spec.source_role)
        tgt_id = role_to_id.get(spec.target_role)
        for edge in edges:
            if edge.source == src_id and edge.target == tgt_id:
                edge_role_to_id[spec.role_key] = edge.id
                break

    # Place sensors using original role keys, then map to standard edge IDs
    sensor_specs = [s for s in node_specs if s.kind is NodeKind.SENSOR]
    if not sensor_specs:
        # Auto-add sensors on violation edge + 2 safe edges
        safe_edges = [e for e in edge_specs if e.role_key != valve_scenario.violation_edge_role]
        rng.shuffle(safe_edges)
        sensor_specs = [
            NodeSpec("sensor_0", NodeKind.SENSOR, instrument_type="TT", attached_edge_role=valve_scenario.violation_edge_role),
        ]
        for i, spec in enumerate(safe_edges[:2]):
            sensor_specs.append(NodeSpec(
                f"sensor_{i+1}", NodeKind.SENSOR,
                instrument_type=["PT", "FT", "LT"][i % 3],
                attached_edge_role=spec.role_key,
            ))

    # Update sensor specs with standard edge IDs for placement
    updated_sensor_specs = []
    for spec in sensor_specs:
        std_edge_id = edge_role_to_id.get(spec.attached_edge_role, spec.attached_edge_role)
        updated_sensor_specs.append(NodeSpec(
            role=spec.role,
            kind=spec.kind,
            preferred_position=spec.preferred_position,
            valve_state=spec.valve_state,
            orientation=spec.orientation,
            instrument_type=spec.instrument_type,
            attached_edge_role=std_edge_id,
        ))

    placements = place_sensors(provisional, updated_sensor_specs, rng)

    # Add sensor nodes with proper IDs
    sensor_nodes = []
    for spec in updated_sensor_specs:
        sensor_nodes.append(Node(
            id=role_to_id[spec.role],
            kind=NodeKind.SENSOR,
            position=placements[spec.role],
            attached_edge_id=spec.attached_edge_role,
            instrument_type=spec.instrument_type,
        ))

    all_nodes = base_nodes + sensor_nodes

    return WorldState(
        world_id=world_id,
        seed=seed,
        difficulty=difficulty,
        canvas=CANVAS,
        nodes=all_nodes,
        edges=edges,
        metadata={"generator": f"topology_{config.family.value}", "config": config.options},
    )


def assign_standard_ids(node_specs: list[NodeSpec], rng: random.Random, extra_roles: list[str] | None = None) -> dict[str, str]:
    """Assign standard P-01, T-01, V-01, J-01, S-01 IDs to roles."""
    # Group roles by kind
    by_kind: dict[NodeKind, list[str]] = {}
    for spec in node_specs:
        by_kind.setdefault(spec.kind, []).append(spec.role)

    # Add extra roles (e.g., auto-added sensors)
    if extra_roles:
        for role in extra_roles:
            # Infer kind from role prefix
            if role.startswith("sensor_"):
                by_kind.setdefault(NodeKind.SENSOR, []).append(role)

    # Shuffle within each kind for ID assignment
    for kind in by_kind:
        rng.shuffle(by_kind[kind])

    # Assign standard IDs
    counters: dict[NodeKind, int] = {k: 1 for k in NodeKind}
    prefix_map = {
        NodeKind.PUMP: "P",
        NodeKind.TANK: "T",
        NodeKind.JUNCTION: "J",
        NodeKind.VALVE: "V",
        NodeKind.SENSOR: "S",
    }

    role_to_id: dict[str, str] = {}
    for spec in node_specs:
        kind = spec.kind
        prefix = prefix_map[kind]
        new_id = f"{prefix}-{counters[kind]:02d}"
        counters[kind] += 1
        role_to_id[spec.role] = new_id

    # Assign IDs to extra roles
    if extra_roles:
        for role in extra_roles:
            kind = NodeKind.SENSOR if role.startswith("sensor_") else NodeKind.JUNCTION
            prefix = prefix_map[kind]
            new_id = f"{prefix}-{counters[kind]:02d}"
            counters[kind] += 1
            role_to_id[role] = new_id

    return role_to_id