"""Deterministic P&ID layout: fixed industrial topology slots, orthogonal routes,
and collision-aware instrument bubble placement.

The topology is a realistic feed/transfer loop with two pumps, a parallel
control loop, and a cross-tied dual-tank outlet. Positions are procedural
(jittered per seed) but structurally stable, which keeps every compiled task
well-posed.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from pid_factory.schemas.world import (
    CanvasSpec,
    Edge,
    Node,
    NodeKind,
    Position,
    ValveOrientation,
    WorldState,
)

CANVAS = CanvasSpec(width=1600, height=1000)

# role -> (x, y)
ROLE_POSITIONS: dict[str, tuple[float, float]] = {
    "pump_a": (165.0, 300.0),
    "pump_b": (165.0, 690.0),
    "intake_a": (330.0, 300.0),
    "intake_b": (330.0, 690.0),
    "branch": (490.0, 495.0),
    "loop_a": (645.0, 380.0),
    "loop_b": (645.0, 610.0),
    "merge": (800.0, 495.0),
    "out_a": (950.0, 315.0),
    "out_b": (950.0, 675.0),
    "jt1": (1105.0, 315.0),
    "jt2": (1105.0, 675.0),
    "cross": (1205.0, 495.0),
    "iso_a": (1275.0, 315.0),
    "iso_b": (1275.0, 675.0),
    "tank_a": (1450.0, 315.0),
    "tank_b": (1450.0, 675.0),
}

VALVE_ROLES: tuple[str, ...] = (
    "intake_a",
    "intake_b",
    "loop_a",
    "loop_b",
    "out_a",
    "out_b",
    "cross",
    "iso_a",
    "iso_b",
)

JUNCTION_ROLES: tuple[str, ...] = ("branch", "merge", "jt1", "jt2")


@dataclass(frozen=True)
class EdgeSpec:
    role_key: str
    source_role: str
    target_role: str
    lane: float = 0.0


EDGE_SPECS: tuple[EdgeSpec, ...] = (
    EdgeSpec("pump_a__intake_a", "pump_a", "intake_a"),
    EdgeSpec("intake_a__branch", "intake_a", "branch"),
    EdgeSpec("pump_b__intake_b", "pump_b", "intake_b"),
    EdgeSpec("intake_b__branch", "intake_b", "branch"),
    EdgeSpec("branch__loop_a", "branch", "loop_a", 18.0),
    EdgeSpec("branch__loop_b", "branch", "loop_b", 42.0),
    EdgeSpec("loop_a__merge", "loop_a", "merge", 18.0),
    EdgeSpec("loop_b__merge", "loop_b", "merge", 42.0),
    EdgeSpec("merge__out_a", "merge", "out_a", 16.0),
    EdgeSpec("merge__out_b", "merge", "out_b", 36.0),
    EdgeSpec("out_a__jt1", "out_a", "jt1"),
    EdgeSpec("out_b__jt2", "out_b", "jt2"),
    EdgeSpec("jt1__cross", "jt1", "cross", 12.0),
    EdgeSpec("cross__jt2", "cross", "jt2", 12.0),
    EdgeSpec("jt1__iso_a", "jt1", "iso_a"),
    EdgeSpec("iso_a__tank_a", "iso_a", "tank_a"),
    EdgeSpec("jt2__iso_b", "jt2", "iso_b"),
    EdgeSpec("iso_b__tank_b", "iso_b", "tank_b"),
)

EDGE_ROLE_BY_KEY: dict[str, EdgeSpec] = {spec.role_key: spec for spec in EDGE_SPECS}

# Canvas areas reserved for the title block, legend and drawing header.
RESERVED_RECTS: tuple[tuple[float, float, float, float], ...] = (
    (30.0, 20.0, 1570.0, 92.0),     # header strip
    (36.0, 798.0, 664.0, 980.0),    # legend panel
    (998.0, 818.0, 1570.0, 980.0),  # title block
)


def jittered_positions(rng: random.Random, amount: float = 8.0) -> dict[str, tuple[float, float]]:
    positions: dict[str, tuple[float, float]] = {}
    for role, (x, y) in ROLE_POSITIONS.items():
        dx = rng.uniform(-amount, amount)
        dy = rng.uniform(-amount, amount)
        positions[role] = (round(x + dx, 2), round(y + dy, 2))
    return positions


def valve_orientation(role: str) -> ValveOrientation:
    return ValveOrientation.VERTICAL if role == "cross" else ValveOrientation.HORIZONTAL


def node_extent(kind: NodeKind, orientation: ValveOrientation | None = None) -> tuple[float, float]:
    if kind is NodeKind.PUMP:
        return 38.0, 38.0
    if kind is NodeKind.TANK:
        return 54.0, 64.0
    if kind is NodeKind.JUNCTION:
        return 8.0, 8.0
    if kind is NodeKind.VALVE:
        if orientation is ValveOrientation.VERTICAL:
            return 22.0, 30.0
        return 30.0, 22.0
    return 28.0, 24.0  # sensor bubble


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


def _dedupe(points: list[Position]) -> list[Position]:
    cleaned: list[Position] = []
    for point in points:
        if cleaned and abs(cleaned[-1].x - point.x) < 0.5 and abs(cleaned[-1].y - point.y) < 0.5:
            continue
        cleaned.append(point)
    return cleaned


def route_edge(source: Node, target: Node, lane: float) -> list[Position]:
    """Manhattan route between two symbols respecting valve port orientation."""
    source_side = _side_towards(source, target)
    target_side = {
        "right": "left",
        "left": "right",
        "bottom": "top",
        "top": "bottom",
    }[_side_towards(target, source)]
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
        return _dedupe(
            [
                start,
                Position(x=elbow_x, y=start.y),
                Position(x=elbow_x, y=end.y),
                end,
            ]
        )

    if not h_start and not h_end:
        if abs(start.x - end.x) < 0.75:
            return _dedupe([start, Position(x=start.x, y=end.y)])
        if source.kind is NodeKind.JUNCTION:
            elbow_y = start.y + 40 + lane
        elif target.kind is NodeKind.JUNCTION:
            elbow_y = end.y - 40 - lane
        else:
            elbow_y = (start.y + end.y) / 2 + lane
        return _dedupe(
            [
                start,
                Position(x=start.x, y=elbow_y),
                Position(x=end.x, y=elbow_y),
                end,
            ]
        )

    if h_start:  # horizontal exit, vertical entry
        return _dedupe([start, Position(x=end.x, y=start.y), end])
    # vertical exit, horizontal entry
    return _dedupe([start, Position(x=start.x, y=end.y), end])


def build_routes(nodes: dict[str, Node], edge_specs: tuple[EdgeSpec, ...]) -> list[Edge]:
    routes: list[Edge] = []
    for index, spec in enumerate(edge_specs, start=1):
        source = nodes[spec.source_role]
        target = nodes[spec.target_role]
        polyline = route_edge(source, target, spec.lane)
        routes.append(
            Edge(id=f"E-{index:03d}", source=source.id, target=target.id, route=polyline)
        )
    return routes


def edge_id_for_role(role_key: str) -> str:
    for index, spec in enumerate(EDGE_SPECS, start=1):
        if spec.role_key == role_key:
            return f"E-{index:03d}"
    raise KeyError(role_key)


def segments(route: list[Position]) -> list[tuple[Position, Position]]:
    return list(zip(route, route[1:], strict=False))


def route_length(route: list[Position]) -> float:
    total = 0.0
    for first, second in segments(route):
        total += math.dist((first.x, first.y), (second.x, second.y))
    return total


def point_at_fraction(route: list[Position], fraction: float) -> tuple[Position, float]:
    """Point + heading (radians) at a fraction of the polyline length."""
    total = route_length(route)
    target = max(0.0, min(1.0, fraction)) * total
    walked = 0.0
    for first, second in segments(route):
        seg = math.dist((first.x, first.y), (second.x, second.y))
        if walked + seg >= target or seg < 1e-6:
            ratio = 0.0 if seg < 1e-6 else (target - walked) / seg
            x = first.x + (second.x - first.x) * ratio
            y = first.y + (second.y - first.y) * ratio
            heading = math.atan2(second.y - first.y, second.x - first.x)
            return Position(x=x, y=y), heading
        walked += seg
    last = route[-1]
    second_last = route[-2]
    heading = math.atan2(last.y - second_last.y, last.x - second_last.x)
    return last, heading


def node_collision_box(node: Node) -> tuple[float, float, float, float]:
    hx, hy = node_extent(node.kind, node.orientation)
    return (
        node.position.x - hx - 8,
        node.position.y - hy - 8,
        node.position.x + hx + 8,
        node.position.y + hy + 8,
    )


def _intersects(
    box: tuple[float, float, float, float],
    other: tuple[float, float, float, float],
) -> bool:
    return not (
        box[2] <= other[0]
        or box[0] >= other[2]
        or box[3] <= other[1]
        or box[1] >= other[3]
    )


@dataclass(frozen=True)
class SensorAttachment:
    sensor_id: str
    instrument_type: str
    edge_id: str


def plan_sensor_positions(
    world: WorldState,
    attachments: list[SensorAttachment],
    rng: random.Random,
) -> dict[str, Position]:
    """Place instrument bubbles near their pipe segment without overlaps."""
    occupied: list[tuple[float, float, float, float]] = list(RESERVED_RECTS)
    for node in world.nodes:
        occupied.append(node_collision_box(node))

    placements: dict[str, Position] = {}
    bubble_half_w, bubble_half_h = 33.0, 28.0

    for attachment in attachments:
        edge = world.edge(attachment.edge_id)
        candidates: list[tuple[float, Position]] = []
        for first, second in segments(edge.route):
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
                            candidates.append(
                                (seg_len, Position(x=x, y=mid_y + direction * offset))
                            )
                    else:
                        y = mid_y + slide
                        for direction in (-1.0, 1.0):
                            candidates.append(
                                (seg_len, Position(x=mid_x + direction * offset, y=y))
                            )
        rng.shuffle(candidates)
        candidates.sort(key=lambda item: -item[0])  # prefer long, clear runs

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
                        point.x - bubble_half_w,
                        point.y - bubble_half_h,
                        point.x + bubble_half_w,
                        point.y + bubble_half_h,
                    ),
                )
                for point in placements.values()
            ):
                continue
            chosen = candidate
            break

        if chosen is None:
            # Deterministic fallback: clamp near the first segment midpoint.
            first, second = segments(edge.route)[0]
            chosen = Position(
                x=max(70.0, min((first.x + second.x) / 2, CANVAS.width - 90.0)),
                y=max(160.0, min((first.y + second.y) / 2 + 90.0, CANVAS.height - 90.0)),
            )

        placements[attachment.sensor_id] = chosen
        occupied.append(
            (
                chosen.x - bubble_half_w,
                chosen.y - bubble_half_h,
                chosen.x + bubble_half_w,
                chosen.y + bubble_half_h,
            )
        )

    return placements
