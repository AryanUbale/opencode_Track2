"""Renderer determinism and tier effects."""

from __future__ import annotations

import io

from PIL import Image

from pid_factory.schemas.world import DifficultyTier


def test_render_is_byte_deterministic(pipeline) -> None:
    world = pipeline.batch.worlds[0].world
    renderer = pipeline.renderer
    first = renderer.render(world)
    second = renderer.render(world)
    assert first == second
    assert first.startswith(b"\x89PNG\r\n\x1a\n")


def test_tiers_produce_distinct_pixels(pipeline) -> None:
    world = pipeline.batch.worlds[0].world
    renderer = pipeline.renderer
    outputs = {}
    for tier in DifficultyTier:
        variant = world.model_copy(update={"difficulty": tier})
        outputs[tier] = renderer.render(variant)
    assert len(set(outputs.values())) == len(DifficultyTier)
    for data in outputs.values():
        image = Image.open(io.BytesIO(data))
        image.load()
        assert image.size == (1600, 1000)
        assert image.mode == "RGB"
        assert image.getbbox() is not None


def test_schematic_contains_multiple_ink_and_annotation_colours(pipeline) -> None:
    world = pipeline.batch.worlds[0].world.model_copy(
        update={"difficulty": DifficultyTier.CLEAN}
    )
    image = Image.open(io.BytesIO(pipeline.renderer.render(world))).convert("RGB")
    colours = image.getcolors(maxcolors=10_000_000) or []
    assert len(colours) > 30
    # The page is predominantly light drafting paper, with dark pipe/ink pixels.
    light = sum(count for count, colour in colours if min(colour) > 220)
    dark = sum(count for count, colour in colours if max(colour) < 90)
    total = image.size[0] * image.size[1]
    assert light / total > 0.5
    assert dark / total > 0.002
