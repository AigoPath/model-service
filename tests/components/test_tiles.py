"""`tiles`: the tiles of a slide, of regions and of maps.

The slide cases cut `fake_slide` and `positional_slide` and check what must hold
of any cut; the exact tiles are pinned by the golden outputs. The other two modes
are checked against tile sets worked out by hand from polygons and masks at
known places.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from shapely import box

from components import Items, Placement, Validity, Value
from components.splits.tiles import Tiles
from model_service.formats import regions
from model_service.formats.regions import Region
from tests.components.helpers import (
    fake_slide,
    position_of,
    positional_pixels,
    positional_slide,
)
from tests.components.helpers.splitting import run_split


if TYPE_CHECKING:
    from pathlib import Path


def write_regions(path: Path, *shapes: Any) -> Path:
    regions.write(path, tuple(Region(f"r{i}", shape) for i, shape in enumerate(shapes)))
    return path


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
    tmp_path: Path, slide: Path, options: dict[str, Any], roi: Path | None = None
) -> Any:
    """Cut a slide with `tiles` and the options."""
    inputs = {"slide": slide} | ({"region_of_interest": roi} if roi else {})
    return run_split(Tiles.from_options(options), inputs, tmp_path)  # type: ignore[arg-type]


def assert_consistent(cut: Any) -> None:
    """Keys are in grid order, kept tiles are a subset of them, placements agree."""
    assert cut.keys == sorted(cut.keys)
    assert set(cut.items.keys) <= set(cut.keys)
    assert list(cut.items.keys) == sorted(cut.items.keys)
    grid = cut.grid
    for key, placement in zip(cut.items.keys, cut.items.placements, strict=True):
        assert placement == Placement(
            grid.level,
            key[-1],
            key[-2],
            grid.tile_extent[0],
            grid.tile_extent[1],
            grid.downsample,
        )


@pytest.mark.parametrize(
    "options",
    [
        {"tile_size": 64, "mpp": 0.5},
        {"tile_size": 64, "mpp": 0.5, "skip_background": False},
        {"tile_size": 32, "mpp": 0.5, "stride_fraction": 0.3},
        {"tile_size": 64, "mpp": 0.5, "min_tissue_fraction": 0.5},
        {"tile_size": 300, "mpp": 0.5},
    ],
    ids=str,
)
def test_tiles_of_a_slide_on_a_tissue_slide_are_consistent(
    tmp_path: Path, tissue_slide: Path, options: dict[str, Any]
) -> None:
    cut = cut_slide(tmp_path, tissue_slide, options)

    assert_consistent(cut)
    assert len(cut.items) > 0


@pytest.mark.parametrize(
    "options",
    [
        {"tile_size": 256, "mpp": 0.25, "stride_fraction": 0.5},
        {"tile_size": 128, "mpp": 0.475, "stride_fraction": 0.4},
        {"tile_size": 128, "mpp": 1.0, "min_tissue_fraction": 0.25},
        {"tile_size": 64, "mpp": 4.0, "stride_fraction": 0.7},
        {"tile_size": 3500, "mpp": 0.25, "skip_background": False},
    ],
    ids=str,
)
def test_tiles_of_a_slide_skip_the_glass_of_a_pyramid(
    tmp_path: Path, pyramid: Path, options: dict[str, Any]
) -> None:
    cut = cut_slide(tmp_path, pyramid, options)

    assert_consistent(cut)
    assert len(cut.items) > 0
    if options["tile_size"] < 1000:
        assert len(cut.items) < len(cut.keys)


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
    scale = cut.grid.downsample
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
        "skip_background": False,
    }

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide}, tmp_path)  # type: ignore[arg-type]

    assert cut.grid.stride == (stride, stride)


def test_the_grid_covers_a_tile_even_when_the_slide_is_smaller(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 400, "mpp": 0.5, "skip_background": False}

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide}, tmp_path)  # type: ignore[arg-type]

    assert cut.keys == [(0, 0)]
    assert cut.grid.extent == (256, 256)
    assert cut.grid.tile_extent == (400, 400)


def test_a_tile_reads_the_pixels_at_its_key_and_placement(
    tmp_path: Path, plain: Path
) -> None:
    options = {"tile_size": 128, "mpp": 0.25, "skip_background": False}

    cut = run_split(Tiles.from_options(options), {"slide": plain}, tmp_path)  # type: ignore[arg-type]

    for key, tile, placement in zip(
        cut.items.keys[::17],
        cut.items.values[::17],
        cut.items.placements[::17],
        strict=True,
    ):
        assert position_of(tile[:, 0, 0]).tolist() == [key[-1], key[-2]]
        assert placement == Placement(0, key[-1], key[-2], 128, 128, 1.0)


def test_a_tile_of_a_coarser_level_is_placed_in_that_levels_pixels(
    tmp_path: Path, plain: Path
) -> None:
    options = {"tile_size": 128, "mpp": 0.475, "skip_background": False}

    cut = run_split(Tiles.from_options(options), {"slide": plain}, tmp_path)  # type: ignore[arg-type]

    placement = cut.items.placements[5]
    key = cut.items.keys[5]
    assert placement == Placement(1, key[-1], key[-2], 128, 128, 1.9)
    assert placement.origin_level0 == pytest.approx((key[-1] * 1.9, key[-2] * 1.9))


# Level-0 tiles of 256 px with no overlap: corners at multiples of 256, 12 columns, 9 rows.
FLAT = {"tile_size": 256, "mpp": 0.25, "stride_fraction": 1.0, "skip_background": False}


def regions_item(*shapes: Any) -> Items:
    return Items.one(
        tuple(Region(f"r{i}", shape) for i, shape in enumerate(shapes)),
        Placement(0, 0, 0, 3040, 2280, 1.0),
    )


def corners(cut: Any) -> list[tuple[int, int]]:
    return [(k[-1], k[-2]) for k in cut.items.keys]


REGIONS = Value("regions", "object", (), "one")


def test_tiles_of_regions_are_those_that_overlap_a_region_by_some_area(
    tmp_path: Path, pyramid: Path
) -> None:
    cut = run_split(
        Tiles.from_options(FLAT),  # type: ignore[arg-type]
        {"slide": pyramid},
        tmp_path,
        regions_item(box(300, 300, 700, 500), box(1024, 1024, 1280, 1280)),
        REGIONS,
    )

    assert corners(cut) == [(256, 256), (512, 256), (1024, 1024)]
    assert len(cut.keys) == 12 * 9


def test_a_tile_that_only_touches_a_region_is_not_in_it(
    tmp_path: Path, pyramid: Path
) -> None:
    cut = run_split(
        Tiles.from_options(FLAT),  # type: ignore[arg-type]
        {"slide": pyramid},
        tmp_path,
        regions_item(box(512, 0, 768, 256)),
        REGIONS,
    )

    assert corners(cut) == [(512, 0)]


def test_tiles_of_regions_inside_a_region_of_interest_are_in_both(
    tmp_path: Path, pyramid: Path
) -> None:
    roi = write_regions(tmp_path / "roi.geojson", box(500, 500, 3000, 2200))
    cut = run_split(
        Tiles.from_options(FLAT),  # type: ignore[arg-type]
        {"slide": pyramid, "region_of_interest": roi},
        tmp_path,
        regions_item(box(0, 0, 1000, 1000)),
        REGIONS,
    )

    assert corners(cut) == [(x, y) for y in (256, 512, 768) for x in (256, 512, 768)]


def test_a_tile_touching_a_region_and_the_region_of_interest_apart_is_out(
    tmp_path: Path, pyramid: Path
) -> None:
    roi = write_regions(tmp_path / "roi.geojson", box(150, 150, 200, 200))
    cut = run_split(
        Tiles.from_options(FLAT),  # type: ignore[arg-type]
        {"slide": pyramid, "region_of_interest": roi},
        tmp_path,
        regions_item(box(0, 0, 100, 100)),
        REGIONS,
    )

    assert corners(cut) == []


def test_tiles_of_regions_skip_background_like_tiles_of_a_slide(
    tmp_path: Path, pyramid: Path
) -> None:
    options = FLAT | {"skip_background": True}
    item = regions_item(box(0, 0, 1280, 1280))

    cut = run_split(
        Tiles.from_options(options),  # type: ignore[arg-type]
        {"slide": pyramid},
        tmp_path,
        item,
        REGIONS,
    )

    # The first 900 px of the slide are glass: tiles inside it have no tissue.
    assert (0, 0) not in corners(cut)
    assert (1024, 1024) in corners(cut)


MAP_CELLS = 0.5


def image_map(width: int, height: int) -> Items:
    """A map of positional cells, each cell two level pixels wide."""
    cells = positional_pixels(width, height).transpose(2, 0, 1)
    placement = Placement(0, 0, 0, 2 * width, 2 * height, 1.0, MAP_CELLS)
    return Items.one(cells, placement)


MAP_OPTIONS = {
    "tile_size": 16,
    "mpp": 0.5,
    "stride_fraction": 1.0,
    "skip_background": False,
}


def test_tiles_of_an_image_map_are_its_windows_placed_in_slide_coordinates(
    tmp_path: Path, tissue_slide: Path
) -> None:
    cut = run_split(
        Tiles.from_options(MAP_OPTIONS),  # type: ignore[arg-type]
        {"slide": tissue_slide},
        tmp_path,
        image_map(40, 30),
        Value("image", "uint8", (3, 30, 40), "one", resolution=0.5),
    )

    assert cut.keys == [(0, 0), (0, 16), (0, 32), (16, 0), (16, 16), (16, 32)]
    assert cut.grid.extent == (40, 30)
    assert cut.grid.scale == MAP_CELLS
    assert cut.items.values.shape == (6, 3, 16, 16)
    for key, tile, placement in zip(
        cut.items.keys, cut.items.values, cut.items.placements, strict=True
    ):
        assert placement == Placement(
            0, 2 * key[-1], 2 * key[-2], 32, 32, 1.0, MAP_CELLS
        )
        inside = tile[:, : min(16, 30 - key[-2]), : min(16, 40 - key[-1])]
        np.testing.assert_array_equal(position_of(inside[:, 0, 0]), [key[-1], key[-2]])
    # Past the map's edge a tile is white, as a slide read there is.
    assert (cut.items.values[2][:, :, 8:] == 255).all()
    assert (cut.items.values[3][:, 14:, :] == 255).all()


def test_tiles_of_a_scores_map_skip_those_with_no_scored_cell(
    tmp_path: Path, tissue_slide: Path
) -> None:
    scored = np.zeros((30, 40), bool)
    scored[3, 20] = scored[29, 39] = True
    scores = np.full((2, 30, 40), 0.25, np.float32)
    item = Items.one(
        scores,
        Placement(0, 0, 0, 80, 60, 1.0, MAP_CELLS),
        meta={"scored": scored},
    )

    cut = run_split(
        Tiles.from_options(MAP_OPTIONS),  # type: ignore[arg-type]
        {"slide": tissue_slide},
        tmp_path,
        item,
        Value("scores", "float32", (2, 30, 40), "one", resolution=0.5),
    )

    assert len(cut.keys) == 6
    assert [(k[-2], k[-1]) for k in cut.items.keys] == [(0, 16), (16, 32)]
    assert cut.items.values.shape == (2, 2, 16, 16)
    assert cut.items.values.dtype == np.float32
    assert cut.items.values[1][:, :14, :8].min() == 0.25
    assert cut.items.values[1][:, 14:, :].max() == 0.0


def test_tiles_of_a_map_key_after_the_maps_own_key(
    tmp_path: Path, tissue_slide: Path
) -> None:
    mapped = image_map(40, 30)
    item = Items(((7,),), mapped.values, mapped.placements)

    cut = run_split(
        Tiles.from_options(MAP_OPTIONS),  # type: ignore[arg-type]
        {"slide": tissue_slide},
        tmp_path,
        item,
        Value("image", "uint8", (3, 30, 40), "one", resolution=0.5),
    )

    assert cut.keys[0] == (7, 0, 0)
    assert cut.grid.parent == (7,)


BAND = Validity().narrow_regions([box(0, 0, 10, 10)])


def test_every_tile_carries_the_band_of_the_item_it_was_cut_from(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 16, "mpp": 0.5, "skip_background": False}
    slide = Items.one(None, Placement(0, 0, 0, 256, 256, 1.0), validity=BAND)
    mapped = image_map(40, 30)
    on_map = Items(mapped.keys, mapped.values, mapped.placements, validity=BAND)
    over_regions = Items.one(
        np.array([(Region("r", box(0, 0, 50, 50)),)], dtype=object)[0],
        Placement(0, 0, 0, 256, 256, 1.0),
        validity=BAND,
    )
    cuts = [
        run_split(
            Tiles.from_options(options), {"slide": tissue_slide}, tmp_path, slide
        ),  # type: ignore[arg-type]
        run_split(
            Tiles.from_options({**MAP_OPTIONS}),  # type: ignore[arg-type]
            {"slide": tissue_slide},
            tmp_path,
            on_map,
            Value("image", "uint8", (3, 30, 40), "one", resolution=0.5),
        ),
        run_split(
            Tiles.from_options(options),  # type: ignore[arg-type]
            {"slide": tissue_slide},
            tmp_path,
            over_regions,
            REGIONS,
        ),
    ]

    for cut in cuts:
        assert len(cut.items) > 0
        assert cut.items.validity is BAND


def test_a_band_narrowed_before_the_split_decides_which_tiles_are_cut(
    tmp_path: Path, plain: Path
) -> None:
    # Level 0 is 3040 x 2280; the band is valid for x below 1000 only.
    valid = np.zeros((228, 304), bool)
    valid[:, :100] = True
    band = Validity().narrow_raster(valid, Placement(0, 0, 0, 3040, 2280, 1.0))
    slide = Items.one(None, Placement(0, 0, 0, 3040, 2280, 1.0), validity=band)
    options = {
        "tile_size": 256,
        "mpp": 0.25,
        "stride_fraction": 1.0,
        "skip_background": False,
    }

    cut = run_split(Tiles.from_options(options), {"slide": plain}, tmp_path, slide)  # type: ignore[arg-type]

    assert {key[-1] for key in cut.items.keys} == {0, 256, 512, 768}
    assert len(cut.keys) == 12 * 9
    assert len(cut.items) == 4 * 9


def test_the_tiles_of_a_slide_are_keyed_by_row_then_column(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {
        "tile_size": 128,
        "mpp": 0.5,
        "stride_fraction": 1.0,
        "skip_background": False,
    }

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide}, tmp_path)  # type: ignore[arg-type]

    assert cut.keys == [(0, 0), (0, 128), (128, 0), (128, 128)]
    assert cut.keys == sorted(cut.keys)
