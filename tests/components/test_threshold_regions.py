"""`threshold_regions`: the polygons where a score map reaches a threshold, placed on the slide.

Maps with blocks of cells at known places give polygons whose corners are
worked out by hand; the last test cuts a slide inside such regions with `tiles`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from components import Items, Placement, Validity, Value
from components.splits.tiles import Tiles
from components.steps.threshold_regions import ThresholdRegions
from model_service.formats.regions import Region
from model_service.value_types import get
from tests.components.helpers import positional_slide
from tests.components.helpers.splitting import run_split


if TYPE_CHECKING:
    from pathlib import Path


def a_step(**options: Any) -> ThresholdRegions:
    built = ThresholdRegions.from_options(options)
    assert isinstance(built, ThresholdRegions)
    return built


def score_map(
    *blocks: tuple[slice, slice, float], shape: tuple[int, int] = (30, 40)
) -> np.ndarray:
    cells = np.zeros((1, *shape), np.float32)
    for rows, cols, score in blocks:
        cells[0, rows, cols] = score
    return cells


def regions_of(
    cells: np.ndarray,
    placement: Placement,
    scored: np.ndarray | None = None,
    **options: Any,
) -> tuple[Region, ...]:
    item = Items.one(
        cells, placement, key=(0,), meta={} if scored is None else {"scored": scored}
    )
    out = a_step(**options).map(item, None)  # type: ignore[arg-type]
    assert out.keys == ((0,),)
    assert out.placements == item.placements
    regions: tuple[Region, ...] = out.values[0]
    assert get("regions").check(regions) is None
    return regions


# Cells two pixels wide on the level: scale 0.5.
HALF = Placement(0, 0, 0, 80, 60, 1.0, 0.5)
TWO_BLOCKS = score_map(
    (slice(4, 10), slice(3, 12), 0.9), (slice(20, 25), slice(30, 38), 0.6)
)


def test_each_block_of_cells_at_the_threshold_is_a_region_in_level_zero_pixels() -> (
    None
):
    regions = regions_of(TWO_BLOCKS, HALF)

    assert [r.id for r in regions] == ["region-0", "region-1"]
    assert [r.geometry.bounds for r in regions] == [
        (6.0, 8.0, 24.0, 20.0),
        (60.0, 40.0, 76.0, 50.0),
    ]
    assert [r.geometry.area for r in regions] == [18 * 12, 16 * 10]


def test_the_regions_keep_the_maps_band() -> None:
    band = Validity().narrow_raster(np.ones((2, 2), bool), HALF)
    item = Items.one(TWO_BLOCKS, HALF, key=(0,), validity=band)

    out = a_step().map(item, None)  # type: ignore[arg-type]

    assert out.validity is band


def test_a_cell_exactly_at_the_threshold_counts_and_one_below_does_not() -> None:
    cells = score_map(
        (slice(0, 2), slice(0, 2), 0.5), (slice(5, 7), slice(5, 7), 0.4999)
    )

    regions = regions_of(cells, HALF, threshold=0.5)

    assert [r.geometry.bounds for r in regions] == [(0.0, 0.0, 4.0, 4.0)]


def test_the_placement_moves_and_scales_the_regions_onto_the_slide() -> None:
    # The map starts at level pixel (10, 20) of a level 2x coarser than level 0.
    placement = Placement(1, 10, 20, 80, 60, 2.0, 0.5)

    regions = regions_of(TWO_BLOCKS, placement)

    assert [r.geometry.bounds for r in regions] == [
        ((6 + 10) * 2.0, (8 + 20) * 2.0, (24 + 10) * 2.0, (20 + 20) * 2.0),
        ((60 + 10) * 2.0, (40 + 20) * 2.0, (76 + 10) * 2.0, (50 + 20) * 2.0),
    ]


def test_cells_no_tile_scored_never_count_even_at_threshold_zero() -> None:
    scored = np.zeros((30, 40), bool)
    scored[10:14, 6:9] = True

    regions = regions_of(np.zeros((1, 30, 40), np.float32), HALF, scored, threshold=0.0)

    assert [r.geometry.bounds for r in regions] == [(12.0, 20.0, 18.0, 28.0)]


def test_a_ring_of_cells_is_one_region_with_a_hole() -> None:
    cells = score_map((slice(4, 14), slice(4, 14), 1.0))
    cells[0, 7:11, 7:11] = 0.0

    regions = regions_of(cells, HALF)

    assert len(regions) == 1
    assert regions[0].geometry.area == 2 * 2 * (100 - 16)
    assert len(regions[0].geometry.interiors) == 1


def test_cells_that_only_touch_at_a_corner_are_two_regions() -> None:
    cells = score_map((slice(0, 2), slice(0, 2), 1.0), (slice(2, 4), slice(2, 4), 1.0))

    assert len(regions_of(cells, HALF)) == 2


def test_a_map_below_the_threshold_gives_no_regions() -> None:
    assert regions_of(np.zeros((1, 30, 40), np.float32), HALF) == ()


def test_calling_the_step_gives_regions_in_the_cells_of_each_map() -> None:
    maps = np.stack([TWO_BLOCKS, score_map((slice(1, 3), slice(1, 3), 1.0))])

    out = a_step()(maps)

    assert out.shape == (2,)
    assert [r.geometry.bounds for r in out[0]] == [
        (3.0, 4.0, 12.0, 10.0),
        (30.0, 20.0, 38.0, 25.0),
    ]
    assert [r.geometry.bounds for r in out[1]] == [(1.0, 1.0, 3.0, 3.0)]


def test_the_step_takes_one_single_channel_map_and_gives_regions() -> None:
    taken = Value("scores", "float32", (1, 30, 40), "one", resolution=0.5)

    contract = a_step().link(taken)

    assert contract.takes.fits(taken)
    assert contract.gives.given(contract.takes, taken) == Value(
        "regions", "object", (), "one", resolution=0.5
    )
    assert contract.refusal is None


def test_a_map_of_several_channels_does_not_fit() -> None:
    taken = Value("scores", "float32", (2, 30, 40), "one")

    assert not a_step().link(taken).takes.fits(taken)


def test_many_maps_are_refused_for_there_is_one_scored_mask() -> None:
    contract = a_step().link(Value("scores", "float32", (1, 30, 40)))

    assert contract.refusal is not None
    assert "one" in contract.refusal


def test_tiles_cut_inside_the_regions_are_those_that_overlap_a_block(
    tmp_path: Path,
) -> None:
    slide = positional_slide(tmp_path / "slide.tiff")
    # Cells of 8 level-0 pixels: rows 40..80 are y 320..640, columns 50..100 are x 400..800.
    cells = np.zeros((1, 285, 380), np.float32)
    cells[0, 40:80, 50:100] = 1.0
    placement = Placement(0, 0, 0, 3040, 2280, 1.0, 1 / 8)
    regions = regions_of(cells, placement)
    item = Items.one(regions, placement)
    options = {
        "tile_size": 256,
        "mpp": 0.25,
        "stride_fraction": 1.0,
        "skip_background": False,
    }

    cut = run_split(
        Tiles.from_options(options),  # type: ignore[arg-type]
        {"slide": slide},
        tmp_path,
        item,
        Value("regions", "object", (), "one"),
    )

    assert [(k[-1], k[-2]) for k in cut.items.keys] == [
        (x, y) for y in (256, 512) for x in (256, 512, 768)
    ]
