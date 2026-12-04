"""Deterministic Pillow rendering of P&ID world states.

Visual encoding (documented in the on-image legend):
  * pipe = dark orthogonal line, arrowhead indicates flow direction
  * junction = solid dark dot where pipes are connected
  * valve = bow-tie; green fill = OPEN, red fill + perpendicular bar = CLOSED
  * pump = blue circle, tank = amber cylinder, instrument = purple bubble
Pipes that cross without a junction dot are not connected.
"""

from __future__ import annotations

import dataclasses
import io
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from pid_factory.schemas.world import (
    DifficultyTier,
    Edge,
    Node,
    NodeKind,
    Position,
    ValveOrientation,
    ValveState,
    WorldState,
)
from pid_factory.services.layout import point_at_fraction, segments

# Palette -------------------------------------------------------------------
INK = "#1F2933"
PIPE = "#334155"
PIPE_LIGHT = "#64748B"
PAPER = "#FFFFFF"
PAPER_CLUTTER = "#FBFBF7"
PAPER_SCAN = "#F4EBDD"
FRAME = "#94A3B8"
VALVE_OPEN = "#16A34A"
VALVE_OPEN_DARK = "#14532D"
VALVE_CLOSED = "#DC2626"
VALVE_CLOSED_DARK = "#7F1D1D"
PUMP_FILL = "#DBEAFE"
PUMP_EDGE = "#1D4ED8"
TANK_FILL = "#FEF3C7"
TANK_EDGE = "#B45309"
SENSOR_EDGE = "#6D28D9"
ANNOTATION = "#64748B"
GRID = "#E2E8F0"


@dataclass(frozen=True)
class RenderOptions:
    """Continuous visual controls for rendering (replaces fixed tiers)."""
    # Base paper
    background_color: str = PAPER
    # Grid
    show_grid: bool = False
    grid_step: int = 40
    grid_color: str = GRID
    # Clutter
    clutter_density: float = 0.0          # 0.0 - 1.0
    clutter_label_color: str = ANNOTATION
    # Scan degradation
    scan_tint_color: str = "#FFF6E6"
    scan_tint_opacity: float = 0.0        # 0.0 - 1.0
    scan_grain_opacity: float = 0.0       # 0.0 - 1.0
    scan_line_spacing: int = 0            # 0 = disabled
    scan_line_opacity: int = 0            # 0-255
    scan_blur_radius: float = 0.0         # Gaussian blur
    scan_rotation_deg: float = 0.0        # Degrees
    # Line quality
    pipe_width: int = 4
    pipe_color: str = PIPE
    # Legend/title
    show_legend: bool = True
    show_title_block: bool = True

    @staticmethod
    def from_tier(tier: DifficultyTier) -> RenderOptions:
        """Legacy: create options from a fixed tier."""
        if tier is DifficultyTier.CLEAN:
            return RenderOptions(
                background_color=PAPER,
                show_grid=False,
                clutter_density=0.0,
                scan_tint_opacity=0.0,
                scan_grain_opacity=0.0,
                scan_line_spacing=0,
                scan_blur_radius=0.0,
                scan_rotation_deg=0.0,
            )
        if tier is DifficultyTier.CLUTTERED:
            return RenderOptions(
                background_color=PAPER_CLUTTER,
                show_grid=True,
                clutter_density=0.6,
                scan_tint_opacity=0.0,
                scan_grain_opacity=0.0,
                scan_line_spacing=0,
                scan_blur_radius=0.0,
                scan_rotation_deg=0.0,
            )
        # DEGRADED
        return RenderOptions(
            background_color=PAPER_SCAN,
            show_grid=True,
            clutter_density=0.3,
            scan_tint_opacity=0.06,
            scan_grain_opacity=0.035,
            scan_line_spacing=7,
            scan_line_opacity=10,
            scan_blur_radius=0.45,
            scan_rotation_deg=1.15,
        )

    def with_overrides(self, **kwargs: Any) -> RenderOptions:
        """Create a copy with specific fields overridden."""
        return dataclasses.replace(self, **kwargs)


class FontBook:
    """Cross-platform font resolver with graceful Pillow fallback."""

    def __init__(self, explicit: Path | None = None) -> None:
        candidates_regular = [
            explicit,
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("C:/Windows/Fonts/segoeui.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
            Path("/Library/Fonts/Arial.ttf"),
        ]
        candidates_bold = [
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("C:/Windows/Fonts/segoeuib.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            Path("/Library/Fonts/Arial Bold.ttf"),
        ]
        self._regular_path = next(
            (path for path in candidates_regular if path and path.exists()), None
        )
        self._bold_path = next(
            (path for path in candidates_bold if path and path.exists()),
            self._regular_path,
        )
        self._cache: dict[tuple[int, bool], ImageFont.ImageFont] = {}

    def get(self, size: int, *, bold: bool = False) -> ImageFont.ImageFont:
        key = (size, bold)
        if key in self._cache:
            return self._cache[key]
        path = self._bold_path if bold else self._regular_path
        try:
            if path is not None:
                font = ImageFont.truetype(str(path), size=size)
            else:
                font = ImageFont.load_default(size=size)
        except OSError:
            font = ImageFont.load_default(size=size)
        self._cache[key] = font
        return font


def _text_center(
    draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font, fill: str
) -> None:
    draw.text(xy, text, font=font, fill=fill, anchor="mm")


def _valve_polygon(
    center: tuple[float, float], orientation: ValveOrientation, scale: float = 1.0
) -> list[tuple[float, float]]:
    cx, cy = center
    half_len = 26.0 * scale
    half_h = 16.0 * scale
    if orientation is ValveOrientation.HORIZONTAL:
        return [
            (cx - half_len, cy - half_h),
            (cx, cy),
            (cx - half_len, cy + half_h),
            (cx + half_len, cy - half_h),
            (cx, cy),
            (cx + half_len, cy + half_h),
        ]
    return [
        (cx - half_h, cy - half_len),
        (cx, cy),
        (cx + half_h, cy - half_len),
        (cx - half_h, cy + half_len),
        (cx, cy),
        (cx + half_h, cy + half_len),
    ]


def draw_valve_symbol(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    orientation: ValveOrientation,
    state: ValveState,
    *,
    scale: float = 1.0,
) -> None:
    points = _valve_polygon(center, orientation, scale)
    fill = VALVE_OPEN if state is ValveState.OPEN else VALVE_CLOSED
    outline = VALVE_OPEN_DARK if state is ValveState.OPEN else VALVE_CLOSED_DARK
    draw.polygon(points[:3], fill=fill, outline=outline)
    draw.polygon(points[3:], fill=fill, outline=outline)
    # Redraw outlines with consistent width.
    draw.line([points[0], points[2]], fill=outline, width=max(1, int(2 * scale)))
    draw.line([points[3], points[5]], fill=outline, width=max(1, int(2 * scale)))
    cx, cy = center
    if state is ValveState.CLOSED:
        bar = 22.0 * scale
        if orientation is ValveOrientation.HORIZONTAL:
            draw.line(
                [(cx, cy - bar), (cx, cy + bar)],
                fill=VALVE_CLOSED_DARK,
                width=max(3, int(5 * scale)),
            )
        else:
            draw.line(
                [(cx - bar, cy), (cx + bar, cy)],
                fill=VALVE_CLOSED_DARK,
                width=max(3, int(5 * scale)),
            )
    else:
        r = 3.2 * scale
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill="#F0FDF4", outline=outline)


class PidRenderer:
    def __init__(self, font_path: Path | None = None) -> None:
        self.fonts = FontBook(font_path)

    # ------------------------------------------------------------------
    def render(self, world: WorldState, options: RenderOptions | None = None) -> bytes:
        """Render with continuous visual controls."""
        opts = options or RenderOptions.from_tier(world.difficulty)
        image = Image.new("RGB", (world.canvas.width, world.canvas.height), color=opts.background_color)
        draw = ImageDraw.Draw(image)

        # Deterministic RNG from seed + options hash
        options_hash = hash((
            opts.background_color, opts.show_grid, opts.clutter_density,
            opts.scan_tint_opacity, opts.scan_grain_opacity, opts.scan_blur_radius,
            opts.scan_rotation_deg,
        ))
        rng = random.Random(world.seed * 31 + options_hash)

        self._draw_frame(draw, world)
        self._draw_header(draw, world)
        if opts.show_grid:
            self._draw_grid(draw, world, opts.grid_step, opts.grid_color)
        self._draw_edges(draw, world, opts.pipe_width, opts.pipe_color)
        self._draw_nodes(draw, world)
        self._draw_sensors(draw, world)
        if opts.show_legend:
            self._draw_legend(draw, world)
        if opts.show_title_block:
            self._draw_title_block(draw, world)
        if opts.clutter_density > 0:
            self._draw_clutter(draw, world, rng, opts.clutter_density, opts.clutter_label_color)
        if (opts.scan_tint_opacity > 0 or opts.scan_grain_opacity > 0 or
            opts.scan_line_spacing > 0 or opts.scan_blur_radius > 0 or opts.scan_rotation_deg != 0):
            image = self._apply_scan_effect(image, world, rng, opts)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()

    # ------------------------------------------------------------------
    def _draw_frame(self, draw: ImageDraw.ImageDraw, world: WorldState) -> None:
        width, height = world.canvas.width, world.canvas.height
        draw.rectangle([18, 14, width - 18, height - 14], outline=FRAME, width=2)
        draw.line([(18, 92), (width - 18, 92)], fill=FRAME, width=1)

    def _draw_header(self, draw: ImageDraw.ImageDraw, world: WorldState) -> None:
        title_font = self.fonts.get(23, bold=True)
        sub_font = self.fonts.get(11)
        draw.text(
            (44, 36),
            "PROCESS & INSTRUMENTATION DIAGRAM",
            font=title_font,
            fill=INK,
        )
        draw.text(
            (44, 68),
            "UNIT 2  /  FEED TRANSFER & STORAGE  /  SYNTHETIC TRAINING SHEET",
            font=sub_font,
            fill=ANNOTATION,
        )
        right = world.canvas.width - 44
        draw.text(
            (right, 36),
            f"DWG PID-{1000 + world.seed % 9000:04d}   REV C",
            font=self.fonts.get(14, bold=True),
            fill=INK,
            anchor="ra",
        )
        draw.text(
            (right, 59),
            f"SHEET 1 OF 1   |   MODEL SEED {world.seed}",
            font=sub_font,
            fill=ANNOTATION,
            anchor="ra",
        )
        draw.text(
            (right, 75),
            f"VISUAL TIER: {world.difficulty.value.upper().replace('_', ' ')}",
            font=sub_font,
            fill=ANNOTATION,
            anchor="ra",
        )

    def _draw_grid(self, draw: ImageDraw.ImageDraw, world: WorldState, step: int = 40, color: str = GRID) -> None:
        for x in range(60, world.canvas.width - 40, step):
            draw.line([(x, 110), (x, world.canvas.height - 110)], fill=color, width=1)
        for y in range(110, world.canvas.height - 100, step):
            draw.line([(40, y), (world.canvas.width - 40, y)], fill=color, width=1)

    # ------------------------------------------------------------------
    def _draw_edges(self, draw: ImageDraw.ImageDraw, world: WorldState, width: int = 4, color: str = PIPE) -> None:
        for edge in world.edges:
            points = [(point.x, point.y) for point in edge.route]
            draw.line(points, fill=color, width=width, joint="curve")
            arrow, heading = point_at_fraction(edge.route, 0.68)
            self._draw_arrowhead(draw, (arrow.x, arrow.y), heading)

    def _draw_arrowhead(
        self, draw: ImageDraw.ImageDraw, tip: tuple[float, float], heading: float
    ) -> None:
        length, width = 13.0, 5.5
        back = (
            tip[0] - math.cos(heading) * length,
            tip[1] - math.sin(heading) * length,
        )
        normal = (-math.sin(heading), math.cos(heading))
        points = [
            tip,
            (back[0] + normal[0] * width, back[1] + normal[1] * width),
            (back[0] - normal[0] * width, back[1] - normal[1] * width),
        ]
        draw.polygon(points, fill=PIPE)

    # ------------------------------------------------------------------
    def _draw_nodes(self, draw: ImageDraw.ImageDraw, world: WorldState) -> None:
        for node in world.nodes:
            if node.kind is NodeKind.PUMP:
                self._draw_pump(draw, node)
            elif node.kind is NodeKind.TANK:
                self._draw_tank(draw, node)
            elif node.kind is NodeKind.JUNCTION:
                self._draw_junction(draw, node)
            elif node.kind is NodeKind.VALVE:
                self._draw_valve(draw, node)

    def _draw_pump(self, draw: ImageDraw.ImageDraw, node: Node) -> None:
        cx, cy = node.position.x, node.position.y
        radius = 31
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=PUMP_FILL,
            outline=PUMP_EDGE,
            width=3,
        )
        draw.polygon(
            [(cx - 9, cy - 16), (cx - 9, cy + 16), (cx + 17, cy)],
            fill=PUMP_EDGE,
        )
        draw.text(
            (cx, cy + 44),
            node.id,
            font=self.fonts.get(16, bold=True),
            fill=INK,
            anchor="ma",
        )
        draw.text(
            (cx, cy - 44),
            "PUMP",
            font=self.fonts.get(9),
            fill=ANNOTATION,
            anchor="ma",
        )

    def _draw_tank(self, draw: ImageDraw.ImageDraw, node: Node) -> None:
        cx, cy = node.position.x, node.position.y
        width, height = 92, 108
        left, top = cx - width / 2, cy - height / 2
        right, bottom = cx + width / 2, cy + height / 2
        draw.rounded_rectangle(
            [left, top + 10, right, bottom - 10],
            radius=18,
            fill=TANK_FILL,
            outline=TANK_EDGE,
            width=3,
        )
        draw.arc([left, top - 6, right, top + 26], 180, 360, fill=TANK_EDGE, width=3)
        draw.arc([left, bottom - 26, right, bottom + 6], 0, 180, fill=TANK_EDGE, width=3)
        draw.line([(left, top + 10), (left, bottom - 10)], fill=TANK_EDGE, width=3)
        draw.line([(right, top + 10), (right, bottom - 10)], fill=TANK_EDGE, width=3)
        draw.text(
            (cx, cy - 6),
            node.id,
            font=self.fonts.get(17, bold=True),
            fill="#78350F",
            anchor="mm",
        )
        draw.text(
            (cx, cy + 18),
            "STORAGE",
            font=self.fonts.get(8),
            fill="#92400E",
            anchor="mm",
        )
        draw.text(
            (cx, cy + 62),
            node.id,
            font=self.fonts.get(9),
            fill=ANNOTATION,
            anchor="ma",
        )

    def _draw_junction(self, draw: ImageDraw.ImageDraw, node: Node) -> None:
        cx, cy = node.position.x, node.position.y
        draw.ellipse(
            [cx - 7, cy - 7, cx + 7, cy + 7],
            fill=INK,
            outline="#F8FAFC",
            width=2,
        )
        draw.text(
            (cx + 12, cy - 16),
            node.id,
            font=self.fonts.get(12, bold=True),
            fill=INK,
            anchor="lb",
        )

    def _draw_valve(self, draw: ImageDraw.ImageDraw, node: Node) -> None:
        assert node.valve_state is not None and node.orientation is not None
        center = (node.position.x, node.position.y)
        draw_valve_symbol(draw, center, node.orientation, node.valve_state)
        if node.orientation is ValveOrientation.HORIZONTAL:
            draw.text(
                (center[0], center[1] + 27),
                node.id,
                font=self.fonts.get(11, bold=True),
                fill=INK,
                anchor="ma",
            )
        else:
            draw.text(
                (center[0] + 24, center[1]),
                node.id,
                font=self.fonts.get(11, bold=True),
                fill=INK,
                anchor="lm",
            )

    # ------------------------------------------------------------------
    def _draw_sensors(self, draw: ImageDraw.ImageDraw, world: WorldState) -> None:
        tap_cache: dict[str, Position] = {}
        for edge in world.edges:
            tap_cache[edge.id] = self._route_midpoint(edge)

        for sensor in world.sensor_nodes:
            assert sensor.attached_edge_id is not None
            edge = world.edge(sensor.attached_edge_id)
            tap = self._nearest_point(edge, sensor.position)
            bubble_center = (sensor.position.x, sensor.position.y)
            direction = (
                bubble_center[0] - tap.x,
                bubble_center[1] - tap.y,
            )
            norm = math.hypot(*direction) or 1.0
            edge_point = (
                tap.x + direction[0] / norm * 27,
                tap.y + direction[1] / norm * 27,
            )
            self._dashed_line(
                draw, edge_point, (bubble_center[0], bubble_center[1]), SENSOR_EDGE
            )
            draw.ellipse(
                [tap.x - 3.5, tap.y - 3.5, tap.x + 3.5, tap.y + 3.5],
                fill=SENSOR_EDGE,
            )
            radius = 27
            draw.ellipse(
                [
                    bubble_center[0] - radius,
                    bubble_center[1] - radius,
                    bubble_center[0] + radius,
                    bubble_center[1] + radius,
                ],
                fill="#FFFFFF",
                outline=SENSOR_EDGE,
                width=2,
            )
            draw.text(
                (bubble_center[0], bubble_center[1] - 9),
                sensor.instrument_type or "IT",
                font=self.fonts.get(9, bold=True),
                fill=SENSOR_EDGE,
                anchor="mm",
            )
            draw.line(
                [
                    (bubble_center[0] - 18, bubble_center[1] + 1),
                    (bubble_center[0] + 18, bubble_center[1] + 1),
                ],
                fill=SENSOR_EDGE,
                width=1,
            )
            draw.text(
                (bubble_center[0], bubble_center[1] + 11),
                sensor.id,
                font=self.fonts.get(9, bold=True),
                fill=INK,
                anchor="mm",
            )

    def _route_midpoint(self, edge: Edge) -> Position:
        point, _ = point_at_fraction(edge.route, 0.5)
        return point

    def _nearest_point(self, edge: Edge, bubble: Position) -> Position:
        best = edge.route[0]
        best_dist = float("inf")
        for first, second in segments(edge.route):
            dx, dy = second.x - first.x, second.y - first.y
            length_sq = dx * dx + dy * dy
            if length_sq < 1e-9:
                candidate = first
            else:
                t = (
                    (bubble.x - first.x) * dx + (bubble.y - first.y) * dy
                ) / length_sq
                t = max(0.0, min(1.0, t))
                candidate = Position(x=first.x + t * dx, y=first.y + t * dy)
            distance = math.hypot(candidate.x - bubble.x, candidate.y - bubble.y)
            if distance < best_dist:
                best, best_dist = candidate, distance
        return best

    def _dashed_line(
        self,
        draw: ImageDraw.ImageDraw,
        start: tuple[float, float],
        end: tuple[float, float],
        color: str,
        dash: float = 7.0,
        gap: float = 5.0,
    ) -> None:
        total = math.hypot(end[0] - start[0], end[1] - start[1])
        if total < 1:
            return
        ux = (end[0] - start[0]) / total
        uy = (end[1] - start[1]) / total
        walked = 0.0
        while walked < total:
            segment_end = min(walked + dash, total)
            draw.line(
                [
                    (start[0] + ux * walked, start[1] + uy * walked),
                    (start[0] + ux * segment_end, start[1] + uy * segment_end),
                ],
                fill=color,
                width=2,
            )
            walked = segment_end + gap

    # ------------------------------------------------------------------
    def _draw_legend(self, draw: ImageDraw.ImageDraw, world: WorldState) -> None:
        left, top, right, bottom = 44, 806, 656, 974
        draw.rectangle([left, top, right, bottom], fill="#FFFFFF", outline=FRAME, width=2)
        draw.text(
            (left + 12, top + 10),
            "LEGEND / VALVE STATE ENCODING",
            font=self.fonts.get(12, bold=True),
            fill=INK,
        )
        draw_valve_symbol(
            draw, (left + 34, top + 50), ValveOrientation.HORIZONTAL, ValveState.OPEN, scale=0.62
        )
        draw.text(
            (left + 70, top + 42),
            "OPEN valve - flow permitted (green bow-tie)",
            font=self.fonts.get(10),
            fill=INK,
        )
        draw.text(
            (left + 70, top + 57),
            "valve handle permits flow along the line",
            font=self.fonts.get(8),
            fill=ANNOTATION,
        )
        draw_valve_symbol(
            draw, (left + 34, top + 88), ValveOrientation.HORIZONTAL, ValveState.CLOSED, scale=0.62
        )
        draw.text(
            (left + 70, top + 80),
            "CLOSED valve - flow blocked (red bar)",
            font=self.fonts.get(10),
            fill=INK,
        )
        draw.text(
            (left + 70, top + 95),
            "perpendicular bar marks the isolating position",
            font=self.fonts.get(8),
            fill=ANNOTATION,
        )
        draw.ellipse([left + 22, top + 115, left + 46, top + 139], outline=SENSOR_EDGE, width=2)
        draw.text(
            (left + 70, top + 117),
            "Instrument bubble (S-xx) with dashed leader to pipe",
            font=self.fonts.get(9),
            fill=INK,
        )
        draw.text(
            (left + 14, top + 149),
            "Pipes that cross without a junction dot are NOT connected.",
            font=self.fonts.get(9, bold=True),
            fill=ANNOTATION,
        )

    def _draw_title_block(self, draw: ImageDraw.ImageDraw, world: WorldState) -> None:
        left, top, right, bottom = 1006, 826, 1562, 974
        draw.rectangle([left, top, right, bottom], fill="#FFFFFF", outline=FRAME, width=2)
        draw.line([(left, top + 32), (right, top + 32)], fill=FRAME)
        draw.line([(left + 300, top + 32), (left + 300, bottom)], fill=FRAME)
        draw.line([(left, top + 82), (right, top + 82)], fill=FRAME)
        draw.text(
            (left + 12, top + 9),
            "SYNTHETIC P&ID BENCHMARK",
            font=self.fonts.get(12, bold=True),
            fill=INK,
        )
        draw.text(
            (left + 12, top + 44),
            "PIPING & INSTRUMENTATION",
            font=self.fonts.get(10, bold=True),
            fill=INK,
        )
        draw.text(
            (left + 12, top + 60),
            "UNIT 2 / FLOW LOOP",
            font=self.fonts.get(10),
            fill=ANNOTATION,
        )
        draw.text(
            (left + 312, top + 44),
            f"SEED {world.seed}",
            font=self.fonts.get(10, bold=True),
            fill=INK,
        )
        draw.text(
            (left + 312, top + 60),
            f"TIER {world.difficulty.value.upper()}",
            font=self.fonts.get(10),
            fill=ANNOTATION,
        )
        draw.text(
            (left + 12, top + 90),
            "NOTES: VALVE STATE = SYMBOL COLOR + BLOCKING BAR.",
            font=self.fonts.get(8),
            fill=ANNOTATION,
        )
        draw.text(
            (left + 12, top + 104),
            f"SCALE NTS   |   REV C   |   DWG PID-{1000 + world.seed % 9000:04d}",
            font=self.fonts.get(8),
            fill=ANNOTATION,
        )

    # ------------------------------------------------------------------
    def _draw_clutter(
        self, draw: ImageDraw.ImageDraw, world: WorldState, rng: random.Random,
        density: float = 0.5, label_color: str = ANNOTATION
    ) -> None:
        prefixes = ["1\"-P", "2\"-P", "3\"-S", "4\"-W", "6\"-A"]
        suffixes = ["A1A", "B2B", "C3C", "D4D"]
        edge_count = max(1, int(len(world.edges) * density))
        for _index, edge in enumerate(rng.sample(world.edges, edge_count)):
            point, heading = point_at_fraction(edge.route, rng.uniform(0.3, 0.7))
            label = f"{rng.choice(prefixes)}-{rng.randint(1000, 9999)}-{rng.choice(suffixes)}"
            perpendicular = heading + math.pi / 2
            x = point.x + math.cos(perpendicular) * 12
            y = point.y + math.sin(perpendicular) * 12
            draw.text((x, y), label, font=self.fonts.get(8), fill=label_color, anchor="mm")

        notes = [
            "AREA 2B   |   LINE CHECK REQUIRED",
            "REF ISO-10670 / REV C / SHEET 2",
            "INSULATION: HOT SERVICE - 50mm",
            "NTS - DO NOT SCALE DRAWING",
            "TIE-IN POINT SHOWN FOR REFERENCE ONLY",
        ]
        for index, note in enumerate(notes[:max(1, int(len(notes) * density))]):
            draw.text((1050, 140 + index * 17), note, font=self.fonts.get(9), fill=label_color)
        if density > 0.3:
            draw.text((44, 100), "PRELIMINARY - FOR VISUAL QA TRAINING ONLY - NOT FOR CONSTRUCTION",
                      font=self.fonts.get(9), fill="#B45309")

    # ------------------------------------------------------------------
    def _apply_scan_effect(
        self, image: Image.Image, world: WorldState, rng: random.Random, opts: RenderOptions
    ) -> Image.Image:
        # Warm tint
        if opts.scan_tint_opacity > 0:
            tint = Image.new("RGB", image.size, opts.scan_tint_color)
            image = Image.blend(image, tint, opts.scan_tint_opacity)
        # Deterministic grain
        if opts.scan_grain_opacity > 0:
            noise = Image.frombytes("RGB", image.size, rng.randbytes(image.size[0] * image.size[1] * 3))
            image = Image.blend(image, noise, opts.scan_grain_opacity)
        # Horizontal scan lines
        if opts.scan_line_spacing > 0:
            lines = Image.new("RGBA", image.size, (0, 0, 0, 0))
            line_draw = ImageDraw.Draw(lines)
            for y in range(0, image.size[1], opts.scan_line_spacing):
                line_draw.line([(0, y), (image.size[0], y)], fill=(80, 60, 40, opts.scan_line_opacity), width=1)
            image = Image.alpha_composite(image.convert("RGBA"), lines).convert("RGB")
        # Gaussian blur
        if opts.scan_blur_radius > 0:
            image = image.filter(ImageFilter.GaussianBlur(opts.scan_blur_radius))
        # Skew rotation
        if opts.scan_rotation_deg != 0:
            angle = opts.scan_rotation_deg + (world.seed % 17) * 0.075
            fill = opts.background_color if opts.background_color != PAPER else PAPER_SCAN
            image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill)
        return image
