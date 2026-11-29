"""`tiles`: the tiles of a slide.

The slide cases cut `fake_slide` and `positional_slide` and check what must hold
of any cut; the exact tiles are pinned by the golden outputs. Which tiles pass is
the validity band's call: the narrowing steps (`tissue_otsu`, `roi`) put the
band on the slide before `tiles`, and the cases here check tile sets against
the band worked out by hand from masks and polygons at known places.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from shapely import box

from components import Items, Placement, Validity
from components.splits.tiles import Tiles
from components.steps.roi import Roi
from components.steps.tissue_otsu import TissueOtsu
from components.value_types import regions
from components.value_types.regions import Region
from tests.components.helpers import (
    fake_slide,
    position_of,
    positional_slide,
)
from tests.components.helpers.splitting import run_split


if TYPE_CHECKING:
    from pathlib import Path


def write_regions(path: Path, *shapes: Any) -> Path:
    regions.write(path, tuple(Region(f"r{i}", shape) for i, shape in enumerate(shapes)))
    return path


PLAIN_MPP = (0.25, 0.25)


@pytest.fixture(scope="module")
def tissue_slide(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return fake_slide(tmp_path_factory.mktemp("tissue") / "slide.tiff")


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return positional_slide(tmp_path_factory.mktemp("plain") / "slide.tiff")


@pytest.fixture(scope="module")
def pyramid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return positional_slide(
        tmp_path_factory.mktemp("pyramid") / "slide.tiff",
        glass=[(0, 0, 900, 900), (2000, 1200, 3040, 2280)],
    )


def cut_slide(
    tmp_path: Path,
    slide: Path,
    options: dict[str, Any],
    roi: Path | None = None,
    tissue: bool = False,
) -> Any:
    """Cut a slide with `tiles` and the options, after the narrowing steps asked for."""
    inputs = {"slide": slide} | ({"region_of_interest": roi} if roi else {})
    narrowing = [TissueOtsu.from_options({})] if tissue else []
    if roi:
        narrowing.append(Roi.from_options({"required": True}))
    return run_split(
        Tiles.from_options(options),  # type: ignore[arg-type]
        inputs,
        narrowing=narrowing,  # type: ignore[arg-type]
    )


def assert_consistent(cut: Any) -> None:
    """Keys are in grid order, kept tiles are a subset of them, placements agree."""
    assert cut.keys == sorted(cut.keys)
    assert set(cut.items.keys) <= set(cut.keys)
    assert list(cut.items.keys) == sorted(cut.items.keys)
    level = cut.grid.source
    assert (level.x, level.y, level.width, level.height) == (0, 0, *level.level_size)
    for key, placement in zip(cut.items.keys, cut.items.placements, strict=True):
        assert placement == replace(
            level,
            x=key[-1],
            y=key[-2],
            width=cut.grid.tile_extent[0],
            height=cut.grid.tile_extent[1],
        )


@pytest.mark.parametrize(
    "options",
    [
        {"tile_size": 64, "mpp": 0.5},
        {"tile_size": 32, "mpp": 0.5, "stride_fraction": 0.3},
        {"tile_size": 64, "mpp": 0.5, "min_valid_fraction": 0.5},
        {"tile_size": 300, "mpp": 0.5},
    ],
    ids=str,
)
@pytest.mark.parametrize("tissue", [False, True])
def test_tiles_of_a_slide_on_a_tissue_slide_are_consistent(
    tmp_path: Path, tissue_slide: Path, options: dict[str, Any], tissue: bool
) -> None:
    cut = cut_slide(tmp_path, tissue_slide, options, tissue=tissue)

    assert_consistent(cut)
    assert len(cut.items) > 0


@pytest.mark.parametrize(
    "options",
    [
        {"tile_size": 256, "mpp": 0.25, "stride_fraction": 0.5},
        {"tile_size": 128, "mpp": 0.475, "stride_fraction": 0.4},
        {"tile_size": 128, "mpp": 1.0, "min_valid_fraction": 0.25},
        {"tile_size": 64, "mpp": 4.0, "stride_fraction": 0.7},
        {"tile_size": 3500, "mpp": 0.25},
    ],
    ids=str,
)
def test_tiles_of_a_slide_skip_the_glass_of_a_pyramid_once_tissue_is_found(
    tmp_path: Path, pyramid: Path, options: dict[str, Any]
) -> None:
    cut = cut_slide(tmp_path, pyramid, options, tissue=True)

    assert_consistent(cut)
    assert len(cut.items) > 0
    if options["tile_size"] < 1000:
        assert len(cut.items) < len(cut.keys)
        assert len(cut_slide(tmp_path, pyramid, options).items) == len(cut.keys)


@pytest.mark.parametrize(
    "roi",
    [
        [box(400, 300, 1300, 900)],
        [box(0, 0, 400, 400), box(2000, 1500, 2600, 2100)],
        [box(1000, 1000, 1000.5, 1000.5)],
        [],
    ],
    ids=["one", "two", "sliver", "empty"],
)
def test_tiles_of_a_slide_are_those_overlapping_the_region_of_interest(
    tmp_path: Path, pyramid: Path, roi: list[Any]
) -> None:
    path = write_regions(tmp_path / "roi.geojson", *roi)
    options = {"tile_size": 256, "mpp": 0.475, "stride_fraction": 0.5}

    cut = cut_slide(tmp_path, pyramid, options, roi=path)

    assert_consistent(cut)
    scale = cut.grid.source.downsample
    for key in cut.items.keys:
        tile = box(
            key[-1] * scale,
            key[-2] * scale,
            (key[-1] + 256) * scale,
            (key[-2] + 256) * scale,
        )
        assert any(tile.intersection(r).area > 0 for r in roi)
    if not roi:
        assert len(cut.items) == 0


@pytest.mark.parametrize(
    ("tile_size", "fraction", "stride"),
    [
        (64, 0.5, 32),
        (64, 0.3, 19),
        (64, 0.05, 3),
        (4, 0.05, 1),
        (10, 0.25, 2),
        (7, 0.5, 4),
    ],
)
def test_the_stride_is_a_share_of_the_tile_rounded_and_at_least_one_pixel(
    tmp_path: Path, tissue_slide: Path, tile_size: int, fraction: float, stride: int
) -> None:
    options = {
        "tile_size": tile_size,
        "mpp": 0.5,
        "stride_fraction": fraction,
    }

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})  # type: ignore[arg-type]

    assert cut.grid.stride == (stride, stride)


def test_the_grid_covers_a_tile_even_when_the_slide_is_smaller(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 400, "mpp": 0.5}

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})  # type: ignore[arg-type]

    assert cut.keys == [(0, 0)]
    assert cut.grid.extent == (256, 256)
    assert cut.grid.tile_extent == (400, 400)


def test_a_tile_reads_the_pixels_at_its_key_and_placement(
    tmp_path: Path, plain: Path
) -> None:
    options = {"tile_size": 128, "mpp": 0.25}

    cut = run_split(Tiles.from_options(options), {"slide": plain})  # type: ignore[arg-type]

    for key, tile, placement in zip(
        cut.items.keys[::17],
        cut.items.values[::17],
        cut.items.placements[::17],
        strict=True,
    ):
        assert position_of(tile[:, 0, 0]).tolist() == [key[-1], key[-2]]
        assert placement == Placement(
            0, key[-1], key[-2], 128, 128, 1.0, (3040, 2280), PLAIN_MPP
        )


def test_a_tile_of_a_coarser_level_is_placed_in_that_levels_pixels(
    tmp_path: Path, plain: Path
) -> None:
    options = {"tile_size": 128, "mpp": 0.475}

    cut = run_split(Tiles.from_options(options), {"slide": plain})  # type: ignore[arg-type]

    placement = cut.items.placements[5]
    key = cut.items.keys[5]
    assert placement == Placement(
        1, key[-1], key[-2], 128, 128, 1.9, (1600, 1200), placement.level_mpp
    )
    assert placement.level_mpp == pytest.approx((0.475, 0.475), rel=2e-3)


# Level 0 of `tissue_slide`, a 256 x 256 slide at 0.5 µm/px.
TISSUE_LEVEL = Placement(0, 0, 0, 256, 256, 1.0, (256, 256), (0.5, 0.5))


BAND = Validity().narrow_regions([box(0, 0, 10, 10)])


def test_every_tile_carries_the_band_of_the_item_it_was_cut_from(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 16, "mpp": 0.5}
    slide = Items.one(None, TISSUE_LEVEL, validity=BAND)

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide}, slide)  # type: ignore[arg-type]

    assert len(cut.items) > 0
    assert cut.items.validity is BAND


def test_a_band_narrowed_before_the_split_decides_which_tiles_are_cut(
    tmp_path: Path, plain: Path
) -> None:
    # Level 0 is 3040 x 2280; the band is valid for x below 1000 only.
    valid = np.zeros((228, 304), bool)
    valid[:, :100] = True
    level = Placement(0, 0, 0, 3040, 2280, 1.0, (3040, 2280), PLAIN_MPP)
    band = Validity().narrow_raster(valid, level)
    slide = Items.one(None, level, validity=band)
    options = {"tile_size": 256, "mpp": 0.25, "stride_fraction": 1.0}

    cut = run_split(Tiles.from_options(options), {"slide": plain}, slide)  # type: ignore[arg-type]

    assert {key[-1] for key in cut.items.keys} == {0, 256, 512, 768}
    assert len(cut.keys) == 12 * 9
    assert len(cut.items) == 4 * 9


def test_the_tiles_of_a_slide_are_keyed_by_row_then_column(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 128, "mpp": 0.5, "stride_fraction": 1.0}

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})  # type: ignore[arg-type]

    assert cut.keys == [(0, 0), (0, 128), (128, 0), (128, 128)]
    assert cut.keys == sorted(cut.keys)
