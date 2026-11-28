"""The stage engine puts tiles back where they came from.

`positional_slide` pixels spell their own position at every level, so a map
stitched from identity-scored tiles must equal the level it was cut from, and
a stitched map cut and stitched again must equal itself. Regions found in one
stage decide which tiles the next stage reads, exactly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from ratiopath.openslide import OpenSlide
from ratiopath.tiling import grid_tiles

from components.gathers.stack import Stack
from components.gathers.stitch import Stitch
from components.outputs.write import Write
from components.splits.tiles import Tiles
from components.steps.threshold_regions import ThresholdRegions
from model_service.formats import embedding_table, score_grid
from tests.components.helpers import position_of, positional_slide
from tests.support.pipeline_catalog import model_file
from tests.support.plans import build, handle, load_models, run


if TYPE_CHECKING:
    from pathlib import Path

    from model_service.catalog.models import Model

GLASS = [(0, 0, 900, 900), (2000, 1200, 3040, 2280)]


@pytest.fixture(scope="module")
def pyramid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return positional_slide(
        tmp_path_factory.mktemp("pyramid") / "slide.tiff", glass=GLASS
    )


def identity_scores(tile: np.ndarray) -> np.ndarray:
    return tile.astype(np.float32)


def scores_model(root: Path, tile_size: int, mpp: float, channels: int = 3) -> Model:
    output = f"type: scores, shape: [{channels}, {tile_size}, {tile_size}]"
    return load_models(root, {"identity": model_file(tile_size, mpp, output=output)})[
        "identity"
    ]


def level_pixels(slide: Path, mpp: float) -> tuple[int, np.ndarray]:
    """The level closest to `mpp` and its pixels, channels first, as float32."""
    with OpenSlide(slide) as opened:
        level = opened.closest_level(mpp)
        width, height = opened.level_dimensions[level]
        rgb = opened.read_tile(0, 0, width, height, level)
    return level, rgb.transpose(2, 0, 1).astype(np.float32)


def assert_is_the_level(
    stitched: score_grid.ScoreGrid, level: int, pixels: np.ndarray
) -> None:
    _, height, width = pixels.shape
    assert stitched.level == level
    assert stitched.level_size == (width, height)
    assert stitched.cell_size == 1.0
    scored = stitched.scored[:height, :width]
    np.testing.assert_array_equal(
        stitched.values[:, :height, :width][:, scored], pixels[:, scored]
    )


@pytest.mark.parametrize(
    ("tile_size", "mpp", "stride_fraction", "skip_background"),
    [
        (256, 0.25, 0.5, False),
        (200, 0.475, 0.5, False),
        (200, 0.475, 1.0, True),
        (256, 0.25, 0.5, True),
        (64, 1.0, 0.7, False),
    ],
    ids=str,
)
# At a non-integer downsample OpenSlide resamples each read, so a tile
# is the level's pixels only where its origin is whole in level-0 pixels:
# multiples of 10 at 1.9. These tiles and strides stay on them.
def test_tiles_through_identity_into_stitch_reproduce_the_level(
    tmp_path: Path,
    pyramid: Path,
    tile_size: int,
    mpp: float,
    stride_fraction: float,
    skip_background: bool,
) -> None:
    model = scores_model(tmp_path / "catalog", tile_size, mpp)
    plan = build(
        [
            Tiles.from_options(
                {
                    "tile_size": tile_size,
                    "mpp": mpp,
                    "stride_fraction": stride_fraction,
                    "skip_background": skip_background,
                }
            ),
            model,
            Stitch.from_options({}),
        ],
        {"map": Write.from_options({})},
        {"identity": handle(identity_scores)},
    )

    written = run(plan, pyramid, tmp_path)

    level, pixels = level_pixels(pyramid, mpp)
    stitched = score_grid.read(written["map"])
    assert_is_the_level(stitched, level, pixels)
    if skip_background:
        assert not stitched.scored.all()
        # Tissue far from any glass edge is scored.
        ds = 3040 / pixels.shape[2]
        assert stitched.scored[
            int(300 / ds) : int(500 / ds), int(1000 / ds) : int(1400 / ds)
        ].all()
    else:
        assert stitched.scored[: pixels.shape[1], : pixels.shape[2]].all()


@pytest.mark.parametrize("skip_background", [False, True])
def test_a_stitched_map_cut_and_stitched_again_is_itself(
    tmp_path: Path, pyramid: Path, skip_background: bool
) -> None:
    models = load_models(
        tmp_path / "catalog",
        {
            "first": model_file(
                200, 0.475, output="type: scores, shape: [3, 200, 200]"
            ),
            "second": model_file(
                input="type: scores, shape: [3, 96, 96], mpp: 0.475",
                output="type: scores, shape: [3, 96, 96]",
            ),
        },
    )
    plan = build(
        [
            Tiles.from_options(
                {
                    "tile_size": 200,
                    "mpp": 0.475,
                    "stride_fraction": 0.5,
                    "skip_background": skip_background,
                }
            ),
            models["first"],
            Stitch.from_options({}),
            Tiles.from_options(
                {
                    "tile_size": 96,
                    "mpp": 0.475,
                    "stride_fraction": 0.4,
                    "skip_background": False,
                }
            ),
            models["second"],
            Stitch.from_options({}),
        ],
        {"map": Write.from_options({})},
        {
            "first": handle(identity_scores),
            "second": handle(identity_scores),
        },
    )

    written = run(plan, pyramid, tmp_path)

    level, pixels = level_pixels(pyramid, 0.475)
    again = score_grid.read(written["map"])
    if not skip_background:
        assert_is_the_level(again, level, pixels)
        return
    # Tiles of the map cover cells the first stage never scored, which hold 0.
    _, height, width = pixels.shape
    holds_data = (again.values[:, :height, :width] != 0).any(axis=0)
    np.testing.assert_array_equal(
        again.values[:, :height, :width][:, holds_data], pixels[:, holds_data]
    )
    assert holds_data.sum() > 0
    # Tiles with no scored cell were skipped.
    assert not again.scored.all()


def test_regions_found_by_one_model_decide_the_tiles_of_the_next(
    tmp_path: Path,
) -> None:
    slide = positional_slide(
        tmp_path / "slide.tiff", size=(2048, 1536), downsamples=(1, 4), mpp=0.25
    )
    models = load_models(
        tmp_path / "catalog",
        {
            "segmenter": model_file(
                256, 0.25, output="type: scores, shape: [1, 256, 256]"
            ),
            "grader": model_file(
                128,
                0.25,
                output="type: embedding, summaries: [corner], shape: [2]",
            ),
        },
    )

    def right_half_of_each_256_columns(tile: np.ndarray) -> np.ndarray:
        # The red channel is x % 256.
        return (tile[:1] >= 128).astype(np.float32)

    def corner(tile: np.ndarray) -> np.ndarray:
        return position_of(tile[:, 0, 0].T).astype(np.float32)

    tiling = {
        "tile_size": 128,
        "mpp": 0.25,
        "stride_fraction": 1.0,
        "skip_background": False,
        "region_of_interest": "ignored",
    }
    plan = build(
        [
            Tiles.from_options(
                {
                    "tile_size": 256,
                    "mpp": 0.25,
                    "stride_fraction": 1.0,
                    "skip_background": False,
                }
            ),
            models["segmenter"],
            Stitch.from_options({}),
            ThresholdRegions.from_options({"threshold": 0.5}),
            Tiles.from_options(tiling),
            models["grader"],
        ],
        {"corners": Stack.from_options({})},
        {
            "segmenter": handle(right_half_of_each_256_columns),
            "grader": handle(corner),
        },
    )

    written = run(plan, slide, tmp_path)

    table = embedding_table.read(written["corners"])
    # Tiles overlapping the stripes x in [128, 256) mod 256, row by row.
    wanted = [
        (int(x), int(y))
        for x, y in grid_tiles(
            slide_extent=(2048, 1536), tile_extent=(128, 128), stride=(128, 128)
        )
        if x % 256 == 128
    ]
    wanted.sort(key=lambda corner: (corner[1], corner[0]))
    assert [tuple(c) for c in table.coordinates] == wanted
    np.testing.assert_array_equal(
        table.features.reshape(len(wanted), 2), np.array(wanted, np.float32)
    )
    assert table.header.model_id == "grader"
    assert table.header.tile_size == 128
