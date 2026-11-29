"""`read_level`: the slide level closest to `mpp` as one image, placed over that level."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from components import Items, Placement, RunContext, Validity, Value, slots
from components.steps.read_level import ReadLevel
from model_service.contracts.failures import InvalidInvocation
from tests.components.helpers import positional_pixels, positional_slide


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def pyramid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return positional_slide(tmp_path_factory.mktemp("pyramid") / "slide.tiff")


def a_read_level(mpp: float) -> ReadLevel:
    built = ReadLevel.from_options({"mpp": mpp})
    assert isinstance(built, ReadLevel)
    return built


# The slide's levels: 0.25 µm/px at 3040 x 2280, then downsamples 1.9, 4, 16, 32.
@pytest.mark.parametrize(
    ("mpp", "level", "downsample", "size"),
    [
        (0.25, 0, 1.0, (3040, 2280)),
        (0.475, 1, 1.9, (1600, 1200)),
        (0.6, 1, 1.9, (1600, 1200)),
        (1.0, 2, 4.0, (760, 570)),
        (8.0, 4, 32.0, (95, 71)),
    ],
)
def test_the_image_is_the_closest_level_pixel_for_pixel(
    tmp_path: Path,
    pyramid: Path,
    mpp: float,
    level: int,
    downsample: float,
    size: tuple[int, int],
) -> None:
    with RunContext(tmp_path, {"slide": pyramid}) as run:
        item = a_read_level(mpp).map(run.slide_item(), run)

    width, height = size
    assert item.values.shape == (1, 3, height, width)
    np.testing.assert_array_equal(
        item.values[0], positional_pixels(width, height).transpose(2, 0, 1)
    )
    placement = item.placements[0]
    assert (placement.level, placement.x, placement.y) == (level, 0, 0)
    assert (placement.width, placement.height, placement.scale) == (width, height, 1.0)
    assert placement.downsample == pytest.approx(downsample, rel=2e-3)
    assert placement.level_size == (width, height)
    assert placement.level_mpp == pytest.approx((0.25 * downsample,) * 2, rel=2e-3)


def test_the_item_keeps_the_slides_key(tmp_path: Path, pyramid: Path) -> None:
    with RunContext(tmp_path, {"slide": pyramid}) as run:
        slide = run.slide_item()
        keyed = type(slide)(((3,),), slide.values, slide.placements)

        item = a_read_level(8.0).map(keyed, run)

    assert item.keys == ((3,),)


def test_the_image_keeps_the_slides_band(tmp_path: Path, pyramid: Path) -> None:
    band = Validity().narrow_raster(
        np.ones((2, 2), bool),
        Placement(0, 0, 0, 3040, 2280, 1.0, (3040, 2280), (0.25, 0.25)),
    )
    with RunContext(tmp_path, {"slide": pyramid}) as run:
        item = a_read_level(8.0).map(run.slide_item().with_validity(band), run)

    assert item.validity is band


def test_it_is_a_pipeline_step_only() -> None:
    assert ReadLevel.slots == (slots.STEPS,)


def test_the_step_takes_the_slide_and_gives_an_image_at_the_resolution_asked() -> None:
    slide = Value("slide", "object", (), "one")

    contract = a_read_level(2.0).link(slide)

    assert contract.takes == slide
    assert contract.gives == Value(
        "image", "uint8", (3, None, None), "one", resolution=2.0
    )
    assert contract.refusal is None


def test_a_slide_of_tiles_is_not_something_it_takes() -> None:
    tiles = Value("image", "uint8", (3, 64, 64))

    assert not a_read_level(2.0).link(tiles).takes.fits(tiles)


class HugeSlide:
    """A slide whose closest level is far too large to read; reading it must not be tried."""

    level_dimensions = ((80_000, 60_000),)

    def closest_level(self, mpp: float) -> int:
        return 0

    def read_tile(self, *args: object) -> np.ndarray:
        raise AssertionError("the level is too large to be read")


def test_a_level_too_large_to_hold_in_memory_is_refused(tmp_path: Path) -> None:
    placement = Placement(0, 0, 0, 80_000, 60_000, 1.0, (80_000, 60_000), (0.25, 0.25))
    huge = Items.one(HugeSlide(), placement)

    with (
        RunContext(tmp_path, {}) as run,
        pytest.raises(InvalidInvocation, match=r"80000x60000.*coarser `mpp`"),
    ):
        a_read_level(0.25).map(huge, run)
