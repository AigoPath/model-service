"""The stage engine puts tiles back where they came from.

`positional_slide` pixels spell their own position at every level, so a map
stitched from identity-scored tiles must equal the level it was cut from, and
a stitched map cut and stitched again must equal itself. A score map
thresholded in one stage decides which tiles the next stage reads, exactly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from ratiopath.openslide import OpenSlide
from ratiopath.tiling import grid_tiles

from components.gathers.stack import Stack
from components.gathers.stitch import Stitch
from components.splits.tiles import Tiles
from components.steps.score_threshold import ScoreThreshold
from components.steps.tissue_otsu import TissueOtsu
from model_service.formats import embedding_table, score_grid
from model_service.slides.tissue import find_tissue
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
    ("tile_size", "mpp", "stride_fraction", "tissue"),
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
    tissue: bool,
) -> None:
    model = scores_model(tmp_path / "catalog", tile_size, mpp)
    plan = build(
        [
            *([TissueOtsu.from_options({})] if tissue else []),
            Tiles.from_options(
                {
                    "tile_size": tile_size,
                    "mpp": mpp,
                    "stride_fraction": stride_fraction,
                }
            ),
            model,
            Stitch.from_options({}),
        ],
        {"identity": handle(identity_scores)},
    )

    written = run(plan, pyramid, tmp_path)

    level, pixels = level_pixels(pyramid, mpp)
    stitched = score_grid.read(written)
    assert_is_the_level(stitched, level, pixels)
    if tissue:
        assert not stitched.scored.all()
        # Tissue far from any glass edge is scored.
        ds = 3040 / pixels.shape[2]
        assert stitched.scored[
            int(300 / ds) : int(500 / ds), int(1000 / ds) : int(1400 / ds)
        ].all()
    else:
        assert stitched.scored[: pixels.shape[1], : pixels.shape[2]].all()


@pytest.mark.parametrize("tissue", [False, True])
def test_a_stitched_map_cut_and_stitched_again_is_itself(
    tmp_path: Path, pyramid: Path, tissue: bool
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
            *([TissueOtsu.from_options({})] if tissue else []),
            Tiles.from_options(
                {"tile_size": 200, "mpp": 0.475, "stride_fraction": 0.5}
            ),
            models["first"],
            Stitch.from_options({}),
            Tiles.from_options(
                {
                    "tile_size": 96,
                    "mpp": 0.475,
                    "stride_fraction": 0.4,
                }
            ),
            models["second"],
            Stitch.from_options({}),
        ],
        {
            "first": handle(identity_scores),
            "second": handle(identity_scores),
        },
    )

    written = run(plan, pyramid, tmp_path)

    level, pixels = level_pixels(pyramid, 0.475)
    again = score_grid.read(written)
    if not tissue:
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


def test_a_map_thresholded_after_one_model_decides_the_tiles_of_the_next(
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

    tiling = {"tile_size": 128, "mpp": 0.25, "stride_fraction": 1.0}
    plan = build(
        [
            Tiles.from_options(
                {
                    "tile_size": 256,
                    "mpp": 0.25,
                    "stride_fraction": 1.0,
                }
            ),
            models["segmenter"],
            Stitch.from_options({}),
            ScoreThreshold.from_options({"threshold": 0.5}),
            Tiles.from_options(tiling),
            models["grader"],
            Stack.from_options({}),
        ],
        {
            "segmenter": handle(right_half_of_each_256_columns),
            "grader": handle(corner),
        },
    )

    written = run(plan, slide, tmp_path)

    table = embedding_table.read(written)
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


def test_tissue_found_before_the_segmenter_still_limits_the_tiles_after_the_threshold(
    tmp_path: Path, pyramid: Path
) -> None:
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

    def stripes_off_the_glass(tile: np.ndarray) -> np.ndarray:
        # The red channel is x % 256; glass is white in every channel.
        glass = (tile == 255).all(axis=0, keepdims=True)
        return ((tile[:1] >= 128) & ~glass).astype(np.float32)

    def corner(tile: np.ndarray) -> np.ndarray:
        return position_of(tile[:, 0, 0].T).astype(np.float32)

    plan = build(
        [
            TissueOtsu.from_options({}),
            Tiles.from_options({"tile_size": 256, "mpp": 0.25, "stride_fraction": 1.0}),
            models["segmenter"],
            Stitch.from_options({}),
            ScoreThreshold.from_options({"threshold": 0.5}),
            Tiles.from_options({"tile_size": 128, "mpp": 0.25, "stride_fraction": 1.0}),
            models["grader"],
            Stack.from_options({}),
        ],
        {
            "segmenter": handle(stripes_off_the_glass),
            "grader": handle(corner),
        },
    )

    written = run(plan, pyramid, tmp_path)

    with OpenSlide(pyramid) as opened:
        tissue = find_tissue(opened).pixels
    off_the_glass = np.ones((2280, 3040), bool)
    for x0, y0, x1, y1 in GLASS:
        off_the_glass[y0:y1, x0:x1] = False
    grid = [
        (int(x), int(y))
        for x, y in grid_tiles(
            slide_extent=(3040, 2280), tile_extent=(128, 128), stride=(128, 128)
        )
    ]
    # A 128 px tile must have tissue under it (the mask is 95 x 71, 32
    # level-0 pixels a pixel, so the tile is 4 pixels square) and a stripe
    # pixel the segmenter scored off the glass. Each layer is asked on its own.
    wanted = sorted(
        (x, y)
        for x, y in grid
        if x % 256 == 128
        and tissue[y // 32 : y // 32 + 4, x // 32 : x // 32 + 4].any()
        and off_the_glass[y : y + 128, x : x + 128].any()
    )
    table = embedding_table.read(written)
    assert sorted(tuple(c) for c in table.coordinates) == wanted
    # The tissue step left tiles of the stripe out, and kept the rest.
    assert 0 < len(wanted) < len([1 for x, _ in grid if x % 256 == 128])


# A level whose size is no whole number of tiles: the grids and maps over it
# reach past its edge, and what is written must still name the level's size.
UNEVEN = (1000, 700)


def downsampled_stripes(tile: np.ndarray) -> np.ndarray:
    # One cell per 4 x 4 pixels, positive where x % 256 (the red channel) >= 128;
    # past the level's edge a tile reads white, which is no stripe.
    off_the_level = (tile == 255).all(axis=0, keepdims=True)
    stripes = (tile[:1] >= 128) & ~off_the_level
    return stripes[:, ::4, ::4].astype(np.float32)


def test_a_downsampled_map_thresholded_on_an_uneven_level_picks_the_exact_tiles(
    tmp_path: Path,
) -> None:
    slide = positional_slide(
        tmp_path / "slide.tiff", size=UNEVEN, downsamples=(1, 4), mpp=0.25
    )
    models = load_models(
        tmp_path / "catalog",
        {
            "segmenter": model_file(
                256, 0.25, output="type: scores, shape: [1, 64, 64]"
            ),
            "grader": model_file(128, 0.25, output="type: scores, shape: [1, 32, 32]"),
        },
    )
    plan = build(
        [
            Tiles.from_options({"tile_size": 256, "mpp": 0.25, "stride_fraction": 1.0}),
            models["segmenter"],
            Stitch.from_options({}),
            ScoreThreshold.from_options({"threshold": 0.5}),
            Tiles.from_options({"tile_size": 128, "mpp": 0.25, "stride_fraction": 1.0}),
            models["grader"],
            Stitch.from_options({}),
        ],
        {
            "segmenter": handle(downsampled_stripes),
            "grader": handle(lambda tile: np.ones((1, 32, 32), np.float32)),
        },
    )

    graded = score_grid.read(run(plan, slide, tmp_path))

    # The grid of 128 px tiles over 1000 x 700 covers 1024 x 768: 256 x 192
    # cells of 4 px. A tile is graded when it holds a stripe x % 256 >= 128.
    wanted = np.zeros((192, 256), bool)
    for x, y in grid_tiles(
        slide_extent=UNEVEN, tile_extent=(128, 128), stride=(128, 128)
    ):
        if x % 256 == 128:
            wanted[y // 4 : y // 4 + 32, x // 4 : x // 4 + 32] = True
    np.testing.assert_array_equal(graded.scored, wanted)
    assert (graded.level, graded.level_size, graded.cell_size) == (0, UNEVEN, 4.0)


def test_a_map_cut_and_stitched_again_names_the_uneven_level_not_its_padded_span(
    tmp_path: Path,
) -> None:
    slide = positional_slide(
        tmp_path / "slide.tiff", size=UNEVEN, downsamples=(1, 4), mpp=0.25
    )
    models = load_models(
        tmp_path / "catalog",
        {
            "segmenter": model_file(
                256, 0.25, output="type: scores, shape: [1, 64, 64]"
            ),
            "refiner": model_file(
                input="type: scores, shape: [1, 32, 32], mpp: 1.0",
                output="type: scores, shape: [1, 32, 32]",
            ),
        },
    )
    first = [
        Tiles.from_options({"tile_size": 256, "mpp": 0.25, "stride_fraction": 1.0}),
        models["segmenter"],
        Stitch.from_options({}),
    ]
    handles = {
        "segmenter": handle(downsampled_stripes),
        "refiner": handle(lambda cells: cells),
    }
    once = score_grid.read(run(build(first, handles), slide, tmp_path / "once"))

    again = score_grid.read(
        run(
            build(
                [
                    *first,
                    Tiles.from_options(
                        {"tile_size": 32, "mpp": 1.0, "stride_fraction": 1.0}
                    ),
                    models["refiner"],
                    Stitch.from_options({}),
                ],
                handles,
            ),
            slide,
            tmp_path / "again",
        )
    )

    assert once.level_size == again.level_size == UNEVEN
    assert again.cell_size == once.cell_size == 4.0
    np.testing.assert_array_equal(again.values, once.values)
