"""`stitch`: the same score grid as `score_grid`, from a split's grid, and its placement.

Both components get identical tiles and scores, with overlaps, partial edge
tiles, skipped glass and a non-integer downsample; the files they write are
read back through the `score_grid` reader and compared exactly. The map-mode
cases cut a stitched map again and put it back.
"""

from __future__ import annotations

import tempfile
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from components import Batch, Items, Placement, RunContext, Value
from components.gathers.stitch import Stitch
from components.sinks.score_grid import ScoreGridSink
from components.sources.slide_tiles import SlideTiles
from components.splits.tiles import Tiles
from model_service.formats import score_grid
from model_service.value_types import get
from tests.components.helpers import (
    fake_slide,
    positional_slide,
    run_component,
)
from tests.components.helpers.splitting import run_split


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(scope="module")
def tissue_slide(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return fake_slide(tmp_path_factory.mktemp("tissue") / "slide.tiff")


@pytest.fixture(scope="module")
def pyramid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return positional_slide(
        tmp_path_factory.mktemp("pyramid") / "slide.tiff",
        glass=[(0, 0, 900, 900), (2000, 1200, 3040, 2280)],
    )


@pytest.fixture
def own_temp_folder(tmp_path: Path) -> Iterator[Path]:
    """Point the system temp folder at an empty one, so leftovers show."""
    folder = tmp_path / "temp"
    folder.mkdir()
    before = tempfile.tempdir
    tempfile.tempdir = str(folder)
    try:
        yield folder
    finally:
        tempfile.tempdir = before


def a_stitch(**options: Any) -> Stitch:
    built = Stitch.from_options(options)
    assert isinstance(built, Stitch)
    return built


def scores_for(
    count: int, shape: tuple[int, ...], dtype: Any = np.float32, seed: int = 0
) -> Any:
    """Random scores as a model gives them, cast to float32 as the runner does."""
    rng = np.random.default_rng(seed)
    return rng.random((count, *shape)).astype(dtype).astype(np.float32)


def stitched(
    tmp_path: Path,
    grid: Any,
    keys: Any,
    placements: Any,
    scores: np.ndarray,
    options: dict[str, Any] | None = None,
    chunk: int = 5,
    value: Value | None = None,
) -> tuple[Items, score_grid.ScoreGrid]:
    """Run `stitch` over the scores in chunks and read back what it writes."""
    stitch = a_stitch(**(options or {}))
    taken = value or Value("scores", "float32", scores.shape[1:])
    path = tmp_path / "heatmap.npz"
    with RunContext(tmp_path, {}) as run:
        stitch.open(grid, taken, run)
        for i in range(0, len(scores), chunk):
            stitch.add(
                Items(
                    tuple(keys[i : i + chunk]),
                    scores[i : i + chunk],
                    tuple(placements[i : i + chunk]),
                )
            )
        result = stitch.close()
        try:
            get("scores").write(path, result)
            return result, score_grid.read(path)
        finally:
            stitch.release()


def both(
    tmp_path: Path,
    slide: Path,
    tile_options: dict[str, Any],
    shape: tuple[int, int, int],
    dtype: Any = np.float32,
    chunk: int = 5,
) -> tuple[score_grid.ScoreGrid, score_grid.ScoreGrid, Items]:
    inputs = {"slide": slide}
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    old_tiles = run_component(
        SlideTiles, inputs, options=tile_options, work_dir=old_dir
    )
    cut = run_split(Tiles.from_options(tile_options), inputs, new_dir)  # type: ignore[arg-type]
    scores = scores_for(len(cut.items), shape, dtype)
    context = old_tiles.batch.context
    batches = [
        Batch(
            scores[i : i + chunk],
            {k: v[i : i + chunk] for k, v in context.items()},
        )
        for i in range(0, len(scores), chunk)
    ]
    old_path = run_component(
        ScoreGridSink,
        batches,
        options={"output": "heatmap"},
        work_dir=old_dir,
        frame=old_tiles.frame,
    )
    result, new = stitched(
        new_dir, cut.grid, cut.items.keys, cut.items.placements, scores, chunk=chunk
    )
    return score_grid.read(old_path), new, result


def assert_same_grid(old: score_grid.ScoreGrid, new: score_grid.ScoreGrid) -> None:
    np.testing.assert_array_equal(new.values, old.values)
    np.testing.assert_array_equal(new.scored, old.scored)
    assert (new.level, new.level_size, new.cell_size, new.mpp) == (
        old.level,
        old.level_size,
        old.cell_size,
        old.mpp,
    )


@pytest.mark.parametrize(
    ("tile_options", "shape", "dtype"),
    [
        (
            {"tile_size": 64, "mpp": 0.5, "skip_background": False},
            (1, 8, 8),
            np.float32,
        ),
        (
            {"tile_size": 64, "mpp": 0.5, "skip_background": False},
            (2, 64, 64),
            np.float16,
        ),
        ({"tile_size": 64, "mpp": 0.5}, (1, 1, 1), np.float32),
        (
            {
                "tile_size": 64,
                "mpp": 0.5,
                "stride_fraction": 0.3,
                "skip_background": False,
            },
            (3, 16, 16),
            np.float32,
        ),
        ({"tile_size": 64, "mpp": 0.5, "stride_fraction": 1.0}, (1, 4, 4), np.float32),
        (
            {"tile_size": 300, "mpp": 0.5, "skip_background": False},
            (1, 5, 5),
            np.float32,
        ),
    ],
    ids=str,
)
def test_stitch_writes_the_same_grid_as_score_grid_on_a_slide(
    tmp_path: Path,
    tissue_slide: Path,
    tile_options: dict[str, Any],
    shape: Any,
    dtype: Any,
) -> None:
    old, new, _ = both(tmp_path, tissue_slide, tile_options, shape, dtype)

    assert_same_grid(old, new)
    assert new.scored.any()


@pytest.mark.parametrize(
    ("tile_options", "shape", "dtype"),
    [
        (
            {"tile_size": 256, "mpp": 0.25, "stride_fraction": 0.5},
            (1, 16, 16),
            np.float32,
        ),
        (
            {"tile_size": 256, "mpp": 0.475, "stride_fraction": 0.5},
            (2, 32, 32),
            np.float16,
        ),
        (
            {"tile_size": 128, "mpp": 0.475, "stride_fraction": 0.4},
            (1, 1, 1),
            np.float32,
        ),
        ({"tile_size": 64, "mpp": 4.0, "stride_fraction": 0.7}, (1, 4, 4), np.float32),
        (
            {"tile_size": 3500, "mpp": 0.25, "skip_background": False},
            (1, 7, 7),
            np.float32,
        ),
    ],
    ids=str,
)
def test_stitch_writes_the_same_grid_as_score_grid_on_a_pyramid_with_glass(
    tmp_path: Path, pyramid: Path, tile_options: dict[str, Any], shape: Any, dtype: Any
) -> None:
    old, new, result = both(tmp_path, pyramid, tile_options, shape, dtype)

    assert_same_grid(old, new)
    # Glass tiles were skipped, so not every cell was scored (the one huge tile aside).
    if tile_options["tile_size"] < 1000:
        assert not new.scored.all()
    assert result.placements[0].level == new.level


def test_the_batch_size_does_not_change_the_grid(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 64, "mpp": 0.5, "skip_background": False}
    one = tmp_path / "one"
    many = tmp_path / "many"
    one.mkdir()
    many.mkdir()

    _, by_one, _ = both(one, tissue_slide, options, (1, 8, 8), chunk=1)
    _, by_many, _ = both(many, tissue_slide, options, (1, 8, 8), chunk=100)

    assert_same_grid(by_one, by_many)


def test_the_result_is_one_item_placed_over_the_level_with_the_cells_scale(
    tmp_path: Path, pyramid: Path
) -> None:
    options = {"tile_size": 128, "mpp": 0.475, "stride_fraction": 0.5}

    _, new, result = both(tmp_path, pyramid, options, (1, 32, 32))

    assert len(result) == 1
    assert result.keys == ((),)
    assert result.placements[0] == Placement(
        1, 0, 0, 1600, 1200, 1.9, 1 / new.cell_size
    )
    assert new.cell_size == 4.0
    assert result.meta["level_mpp"] == new.mpp
    np.testing.assert_array_equal(result.meta["scored"], new.scored)
    assert result.values.shape == (1, 1, *new.values.shape[1:])


def test_the_result_is_a_memory_map_that_release_removes(
    tmp_path: Path, tissue_slide: Path, own_temp_folder: Path
) -> None:
    cut = run_split(
        Tiles.from_options({"tile_size": 64, "mpp": 0.5, "skip_background": False}),  # type: ignore[arg-type]
        {"slide": tissue_slide},
        tmp_path,
    )
    stitch = a_stitch()
    scores = scores_for(len(cut.items), (1, 8, 8))

    with RunContext(tmp_path, {}) as run:
        stitch.open(cut.grid, Value("scores", "float32", (1, 8, 8)), run)
        stitch.add(Items(cut.items.keys, scores, cut.items.placements))
        result = stitch.close()
        assert list(own_temp_folder.iterdir()) != []
        assert isinstance(result.values[0], np.memmap)
        stitch.release()

    assert list(own_temp_folder.iterdir()) == []


def test_an_aborted_stitch_leaves_no_file(
    tmp_path: Path, tissue_slide: Path, own_temp_folder: Path
) -> None:
    cut = run_split(
        Tiles.from_options({"tile_size": 64, "mpp": 0.5, "skip_background": False}),  # type: ignore[arg-type]
        {"slide": tissue_slide},
        tmp_path,
    )
    stitch = a_stitch()

    with RunContext(tmp_path, {}) as run:
        stitch.open(cut.grid, Value("scores", "float32", (1, 8, 8)), run)
        stitch.add(
            Items(
                cut.items.keys,
                scores_for(len(cut.items), (1, 8, 8)),
                cut.items.placements,
            )
        )
        stitch.abort()

    assert list(own_temp_folder.iterdir()) == []


def test_a_stitch_with_no_tiles_gives_an_unscored_map(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 64, "mpp": 0.5, "skip_background": False}
    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide}, tmp_path)  # type: ignore[arg-type]

    _, grid = stitched(tmp_path, cut.grid, [], [], np.zeros((0, 1, 8, 8), np.float32))

    assert grid.values.shape == (1, 32, 32)
    assert not grid.scored.any()
    assert grid.values.max() == 0.0


# A map of 30 x 40 cells, each two pixels of the level, is cut and put back.
MAP_SCALE = 0.5
MAP_OPTIONS = {
    "tile_size": 16,
    "mpp": 0.5,
    "stride_fraction": 0.5,
    "skip_background": False,
}


def a_map(scored: np.ndarray | None = None) -> Items:
    rng = np.random.default_rng(4)
    cells = rng.random((2, 30, 40)).astype(np.float32)
    meta = {} if scored is None else {"scored": scored}
    return Items.one(cells, Placement(0, 0, 0, 80, 60, 1.0, MAP_SCALE), meta=meta)


def test_a_stitch_over_the_tiles_of_a_map_puts_the_map_back_at_its_scale(
    tmp_path: Path, tissue_slide: Path
) -> None:
    original = a_map()
    taken = Value("scores", "float32", (2, 30, 40), "one", resolution=0.5)
    cut = run_split(
        Tiles.from_options(MAP_OPTIONS),  # type: ignore[arg-type]
        {"slide": tissue_slide},
        tmp_path,
        original,
        taken,
    )

    result, grid = stitched(
        tmp_path,
        cut.grid,
        cut.items.keys,
        cut.items.placements,
        cut.items.values,
        value=Value("scores", "float32", (2, 16, 16), resolution=0.5),
    )

    # The grid covers whole tiles, so past the map's edge the tiles' padding is averaged in.
    np.testing.assert_array_equal(grid.values[:, :30, :40], original.values[0])
    assert result.placements[0] == Placement(0, 0, 0, 80, 60, 1.0, MAP_SCALE)
    assert grid.cell_size == 1 / MAP_SCALE
    assert grid.level_size == (80, 60)


def test_a_stitch_over_a_map_marks_only_the_cells_of_the_tiles_it_got(
    tmp_path: Path, tissue_slide: Path
) -> None:
    scored = np.zeros((30, 40), bool)
    scored[2:5, 18:22] = True
    original = a_map(scored)
    cut = run_split(
        Tiles.from_options(MAP_OPTIONS),  # type: ignore[arg-type]
        {"slide": tissue_slide},
        tmp_path,
        original,
        Value("scores", "float32", (2, 30, 40), "one", resolution=0.5),
    )

    _, grid = stitched(
        tmp_path,
        cut.grid,
        cut.items.keys,
        cut.items.placements,
        cut.items.values,
        value=Value("scores", "float32", (2, 16, 16), resolution=0.5),
    )

    assert {(k[-2], k[-1]) for k in cut.items.keys} == {(0, 8), (0, 16)}
    assert grid.scored[0:16, 8:32].all()
    assert grid.scored.sum() == 16 * 24


def test_a_map_resolution_halves_the_cells_by_averaging_each_tiles_blocks(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {
        "tile_size": 64,
        "mpp": 0.5,
        "stride_fraction": 0.5,
        "skip_background": False,
    }
    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide}, tmp_path)  # type: ignore[arg-type]
    scores = scores_for(len(cut.items), (2, 16, 16))
    taken = Value("scores", "float32", (2, 16, 16), resolution=2.0)
    full_dir, pooled_dir = tmp_path / "full", tmp_path / "pooled"
    full_dir.mkdir()
    pooled_dir.mkdir()

    _, full = stitched(
        full_dir, cut.grid, cut.items.keys, cut.items.placements, scores, value=taken
    )
    result, pooled = stitched(
        pooled_dir,
        cut.grid,
        cut.items.keys,
        cut.items.placements,
        scores,
        options={"mpp": 4.0},
        value=taken,
    )

    blocks = full.values.reshape(2, 32, 2, 32, 2).mean(axis=(2, 4))
    np.testing.assert_allclose(pooled.values, blocks, rtol=1e-6)
    assert pooled.values.shape == (2, 32, 32)
    assert pooled.cell_size == 2 * full.cell_size
    assert result.placements[0].scale == 1 / pooled.cell_size
    assert pooled.level_size == full.level_size


def test_stitch_gives_the_resolution_it_takes_or_the_one_asked() -> None:
    taken = Value("scores", "float32", (1, 8, 8), resolution=2.0)

    kept = a_stitch().link(taken)
    asked = a_stitch(mpp=8.0).link(taken)

    assert kept.takes.fits(taken)
    assert kept.gives.given(kept.takes, taken) == Value(
        "scores", "float32", (1, None, None), "one", resolution=2.0
    )
    assert asked.refusal is None
    assert asked.gives.given(asked.takes, taken).resolution == 8.0


@pytest.mark.parametrize(
    ("taken", "words"),
    [
        (Value("scores", "float32", (1, 8, 8), resolution=2.0), "finer"),
        (Value("scores", "float32", (1, 8, 8), resolution=0.7), "whole number"),
        (Value("scores", "float32", (1, 9, 8), resolution=0.5), "divide"),
        (Value("scores", "float32", (1, 8, 8)), "resolution"),
    ],
    ids=["finer", "not a multiple", "size", "unknown"],
)
def test_a_map_resolution_that_cannot_be_made_by_pooling_is_refused(
    taken: Value, words: str
) -> None:
    contract = a_stitch(mpp=1.0).link(taken)

    assert contract.refusal is not None
    assert words in contract.refusal
