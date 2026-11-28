"""The positional fake slide and the catalog models' fake handles."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import numpy as np
import pytest
from ratiopath.openslide import OpenSlide

from tests.components.helpers import (
    CATALOG_MODELS,
    EMBEDDING_DIM,
    identity,
    position_of,
    positional_pixels,
    positional_slide,
)


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def slide_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return positional_slide(
        tmp_path_factory.mktemp("slide") / "slide.tiff", glass=[(0, 0, 300, 300)]
    )


def test_a_level_reads_back_exactly_its_own_positions_at_every_level(
    slide_path: Path,
) -> None:
    with OpenSlide(str(slide_path)) as slide:
        assert slide.level_dimensions == (
            (3040, 2280),
            (1600, 1200),
            (760, 570),
            (190, 142),
            (95, 71),
        )
        for level, (width, height) in enumerate(slide.level_dimensions):
            w, h = min(300, width // 2), min(200, height // 2)
            read = slide.read_tile(width - w, height - h, w, h, level)
            expected = positional_pixels(width, height)[-h:, -w:]
            np.testing.assert_array_equal(read, expected)
            np.testing.assert_array_equal(
                position_of(read[0, 0]), [width - w, height - h]
            )


def test_levels_are_not_whole_multiples_of_each_other(slide_path: Path) -> None:
    with OpenSlide(str(slide_path)) as slide:
        assert slide.level_downsamples[1] == 1.9
        assert slide.slide_resolution(1) == pytest.approx((0.475, 0.475))
        assert slide.closest_level(0.468) == 1
        assert slide.closest_level(8.0) == 4


def test_glass_is_white_on_every_level(slide_path: Path) -> None:
    with OpenSlide(str(slide_path)) as slide:
        for level in range(5):
            assert (slide.read_tile(0, 0, 8, 8, level) == 255).all()


def run(handle_name: str, tile: np.ndarray) -> np.ndarray:
    async def infer() -> np.ndarray:
        return CATALOG_MODELS[handle_name](tile)

    return asyncio.run(infer())


@pytest.mark.parametrize(
    ("model", "edge", "shape", "dtype"),
    [
        ("prostate-classifier-1", 512, (1, 1, 1), np.float32),
        ("episeg-1", 1024, (1, 1024, 1024), np.float16),
        ("virchow2", 224, (2, EMBEDDING_DIM), np.float32),
        ("prov-gigapath", 224, (EMBEDDING_DIM,), np.float32),
    ],
)
def test_a_fake_model_answers_in_the_shape_of_the_real_one(
    model: str, edge: int, shape: tuple[int, ...], dtype: type
) -> None:
    tile = positional_pixels(edge, edge).transpose(2, 0, 1).copy()

    output = run(model, tile)

    assert output.shape == shape
    assert output.dtype == dtype


def test_outputs_are_exact_functions_of_the_tile() -> None:
    tile = positional_pixels(512, 512).transpose(2, 0, 1).copy()
    red = np.arange(512) % 256

    assert CATALOG_MODELS["prostate-classifier-1"](tile)[0, 0, 0] == np.float32(
        red.mean() / 255
    )
    np.testing.assert_array_equal(
        CATALOG_MODELS["episeg-1"](positional_pixels(1024, 1024).transpose(2, 0, 1))[
            0, 3, :260
        ],
        (np.arange(260) % 256 / np.float32(255)).astype(np.float16),
    )
    assert identity(tile) is not tile
    np.testing.assert_array_equal(identity(tile), tile)
