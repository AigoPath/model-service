"""`stack`: the same embedding table as `embedding_table`, built from a split's grid and item metadata.

Both components get identical tiles and features; the files they write are
read back through the `embedding_table` reader and compared exactly.
"""

from __future__ import annotations

import tempfile
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from components import Batch, Items, Placement, RunContext, Value
from components.gathers.stack import Stack
from components.sinks.embedding_table import EmbeddingTableSink
from components.sources.slide_tiles import SlideTiles
from components.splits.tiles import Tiles
from model_service.contracts.failures import FailureCode, RunFailure
from model_service.formats import embedding_table
from model_service.value_types import get
from tests.components.helpers import (
    fake_model,
    fake_slide,
    positional_slide,
    run_component,
)
from tests.components.helpers.splitting import run_split


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from components import Grid, Key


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


def features_for(count: int, row: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((count, *row)).astype(np.float32)


def a_stack() -> Stack:
    built = Stack.from_options({})
    assert isinstance(built, Stack)
    return built


def stacked(
    tmp_path: Path,
    grid: Grid,
    keys: Sequence[Key],
    placements: Sequence[Placement],
    features: np.ndarray,
    summaries: tuple[str, ...],
    chunk: int = 5,
) -> embedding_table.EmbeddingTable:
    """Run `stack` over the features in chunks and read back what it writes."""
    stack = a_stack()
    meta = {"model_id": "fake-model", "summary_names": summaries}
    path = tmp_path / "embeddings.h5"
    with RunContext(tmp_path, {}) as run:
        stack.open(grid, Value("embedding", "float32", features.shape[1:]), run)
        if len(features) == 0:
            stack.add(Items((), features, (), meta))
        for i in range(0, len(features), chunk):
            stack.add(
                Items(
                    tuple(keys[i : i + chunk]),
                    features[i : i + chunk],
                    tuple(placements[i : i + chunk]),
                    meta,
                )
            )
        result = stack.close()
        try:
            get("table").write(path, result)
        finally:
            stack.release()
    return embedding_table.read(path)


def both(
    tmp_path: Path,
    slide: Path,
    tile_options: dict[str, Any],
    summaries: tuple[str, ...],
    chunk: int = 5,
) -> tuple[embedding_table.EmbeddingTable, embedding_table.EmbeddingTable]:
    inputs = {"slide": slide}
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    old_tiles = run_component(
        SlideTiles, inputs, options=tile_options, work_dir=old_dir
    )
    cut = run_split(Tiles.from_options(tile_options), inputs, new_dir)  # type: ignore[arg-type]
    row = (5,) if len(summaries) == 1 else (len(summaries), 5)
    features = features_for(len(cut.items), row)
    context = old_tiles.batch.context
    batches = [
        Batch(
            features[i : i + chunk], {k: v[i : i + chunk] for k, v in context.items()}
        )
        for i in range(0, len(features), chunk)
    ]
    old_path = run_component(
        EmbeddingTableSink,
        batches,
        options={"output": "embeddings"},
        model=fake_model({"type": "embedding", "summaries": summaries}),
        work_dir=old_dir,
        frame=old_tiles.frame,
    )
    new = stacked(
        new_dir,
        cut.grid,
        cut.items.keys,
        cut.items.placements,
        features,
        summaries,
        chunk,
    )
    return embedding_table.read(old_path), new


def assert_same_table(
    old: embedding_table.EmbeddingTable, new: embedding_table.EmbeddingTable
) -> None:
    assert new.header == old.header
    np.testing.assert_array_equal(new.coordinates, old.coordinates)
    np.testing.assert_array_equal(new.features, old.features)
    assert new.features.dtype == old.features.dtype


@pytest.mark.parametrize("summaries", [("tile",), ("global", "local_mean")])
@pytest.mark.parametrize(
    "tile_options",
    [
        {"tile_size": 64, "mpp": 0.5, "skip_background": False},
        {"tile_size": 64, "mpp": 0.5},
        {"tile_size": 32, "mpp": 0.5, "stride_fraction": 0.3},
        {"tile_size": 300, "mpp": 0.5, "skip_background": False},
    ],
    ids=str,
)
def test_stack_writes_the_same_table_as_embedding_table_on_a_slide(
    tmp_path: Path,
    tissue_slide: Path,
    tile_options: dict[str, Any],
    summaries: tuple[str, ...],
) -> None:
    old, new = both(tmp_path, tissue_slide, tile_options, summaries)

    assert_same_table(old, new)
    assert len(new.coordinates) > 0


@pytest.mark.parametrize(
    "tile_options",
    [
        {"tile_size": 256, "mpp": 0.25, "stride_fraction": 0.5},
        {"tile_size": 128, "mpp": 0.475, "stride_fraction": 0.4},
        {"tile_size": 64, "mpp": 4.0, "stride_fraction": 0.7},
    ],
    ids=str,
)
def test_stack_writes_the_same_table_on_a_pyramid_with_glass_in_grid_order(
    tmp_path: Path, pyramid: Path, tile_options: dict[str, Any]
) -> None:
    old, new = both(tmp_path, pyramid, tile_options, ("global", "local_mean"))

    assert_same_table(old, new)
    # Grid order is row by row: y, then x.
    rows = [tuple(c[::-1]) for c in new.coordinates.tolist()]
    assert rows == sorted(rows)


def test_the_batch_size_does_not_change_the_table(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 64, "mpp": 0.5, "skip_background": False}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()

    _, by_one = both(tmp_path / "a", tissue_slide, options, ("t",), chunk=1)
    _, by_many = both(tmp_path / "b", tissue_slide, options, ("t",), chunk=100)

    assert_same_table(by_one, by_many)


def test_a_slide_of_glass_gives_an_empty_table_with_its_header(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 64, "mpp": 0.5, "skip_background": False}
    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide}, tmp_path)  # type: ignore[arg-type]
    table = stacked(
        tmp_path, cut.grid, [], [], np.zeros((0, 2, 5), np.float32), ("a", "b")
    )

    assert len(table.coordinates) == 0
    assert table.features.shape == (0, 2, 0)
    assert table.header.model_id == "fake-model"
    assert table.header.summary_names == ("a", "b")
    assert table.header.tile_size == 64


def test_the_result_is_one_table_item_placed_over_the_level_with_the_rows_coordinates(
    tmp_path: Path, pyramid: Path
) -> None:
    options = {"tile_size": 256, "mpp": 0.475, "stride_fraction": 0.5}
    cut = run_split(Tiles.from_options(options), {"slide": pyramid}, tmp_path)  # type: ignore[arg-type]
    stack = a_stack()
    features = features_for(len(cut.items), (4,))

    with RunContext(tmp_path, {}) as run:
        stack.open(cut.grid, Value("embedding", "float32", (4,)), run)
        stack.add(
            Items(
                cut.items.keys,
                features,
                cut.items.placements,
                {"model_id": "m", "summary_names": ("s",)},
            )
        )
        result = stack.close()
        try:
            assert len(result) == 1
            assert result.keys == ((),)
            assert result.placements[0] == Placement(1, 0, 0, 1600, 1200, 1.9)
            np.testing.assert_array_equal(result.values[0], features)
            assert result.meta["grid"] == cut.grid
            assert result.meta["coordinates"].tolist() == [
                [k[-1], k[-2]] for k in cut.items.keys
            ]
            assert (result.meta["model_id"], result.meta["summary_names"]) == (
                "m",
                ("s",),
            )
        finally:
            stack.release()


def test_the_table_is_a_memory_map_that_release_removes(
    tmp_path: Path, tissue_slide: Path, own_temp_folder: Path
) -> None:
    options = {"tile_size": 64, "mpp": 0.5, "skip_background": False}
    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide}, tmp_path)  # type: ignore[arg-type]
    stack = a_stack()

    with RunContext(tmp_path, {}) as run:
        stack.open(cut.grid, Value("embedding", "float32", (4,)), run)
        stack.add(
            Items(
                cut.items.keys,
                features_for(len(cut.items), (4,)),
                cut.items.placements,
                {"model_id": "m", "summary_names": ("s",)},
            )
        )
        result = stack.close()
        assert isinstance(result.values[0], np.memmap)
        stack.release()

    assert list(own_temp_folder.iterdir()) == []


def test_an_aborted_stack_leaves_no_file(
    tmp_path: Path, tissue_slide: Path, own_temp_folder: Path
) -> None:
    options = {"tile_size": 64, "mpp": 0.5, "skip_background": False}
    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide}, tmp_path)  # type: ignore[arg-type]
    stack = a_stack()

    with RunContext(tmp_path, {}) as run:
        stack.open(cut.grid, Value("embedding", "float32", (4,)), run)
        stack.add(
            Items(
                cut.items.keys,
                features_for(len(cut.items), (4,)),
                cut.items.placements,
                {"model_id": "m", "summary_names": ("s",)},
            )
        )
        stack.abort()

    assert list(own_temp_folder.iterdir()) == []


def an_open_stack(tmp_path: Path, tissue_slide: Path) -> tuple[Stack, Grid, Items]:
    options = {"tile_size": 64, "mpp": 0.5, "skip_background": False}
    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide}, tmp_path)  # type: ignore[arg-type]
    stack = a_stack()
    stack.open(
        cut.grid,
        Value("embedding", "float32", (4,)),
        RunContext(tmp_path, {}),
    )
    return stack, cut.grid, cut.items


def test_tiles_must_arrive_in_key_order(tmp_path: Path, tissue_slide: Path) -> None:
    stack, _, items = an_open_stack(tmp_path, tissue_slide)
    meta = {"model_id": "m", "summary_names": ("s",)}
    first = Items(items.keys[3:6], features_for(3, (4,)), items.placements[3:6], meta)
    earlier = Items(items.keys[0:3], features_for(3, (4,)), items.placements[0:3], meta)
    stack.add(first)

    with pytest.raises(ValueError, match="key order"):
        stack.add(earlier)
    stack.abort()


def test_features_that_change_shape_between_tiles_fail_the_run(
    tmp_path: Path, tissue_slide: Path
) -> None:
    stack, _, items = an_open_stack(tmp_path, tissue_slide)
    meta = {"model_id": "m", "summary_names": ("s",)}
    stack.add(Items(items.keys[:2], features_for(2, (4,)), items.placements[:2], meta))

    with pytest.raises(RunFailure) as failure:
        stack.add(
            Items(items.keys[2:4], features_for(2, (6,)), items.placements[2:4], meta)
        )
    stack.abort()

    assert failure.value.code == FailureCode.INVALID_MODEL_OUTPUT
    assert not failure.value.retryable


def test_features_that_are_not_one_vector_per_summary_fail_the_run(
    tmp_path: Path, tissue_slide: Path
) -> None:
    stack, _, items = an_open_stack(tmp_path, tissue_slide)
    meta = {"model_id": "m", "summary_names": ("a", "b")}

    with pytest.raises(RunFailure) as failure:
        stack.add(
            Items(items.keys[:2], features_for(2, (4,)), items.placements[:2], meta)
        )
    stack.abort()

    assert failure.value.code == FailureCode.INVALID_MODEL_OUTPUT


def test_a_stack_that_never_heard_of_its_model_cannot_write_the_header(
    tmp_path: Path, tissue_slide: Path
) -> None:
    stack, _, _ = an_open_stack(tmp_path, tissue_slide)

    with pytest.raises(ValueError, match="model_id"):
        stack.close()
    stack.abort()


def test_a_stack_over_the_tiles_of_a_map_names_the_table_in_level_pixels(
    tmp_path: Path, tissue_slide: Path
) -> None:
    cells = np.zeros((1, 30, 40), np.float32)
    item = Items.one(cells, Placement(0, 0, 0, 80, 60, 1.0, 0.5))
    options = {
        "tile_size": 16,
        "mpp": 0.5,
        "stride_fraction": 1.0,
        "skip_background": False,
    }
    cut = run_split(
        Tiles.from_options(options),  # type: ignore[arg-type]
        {"slide": tissue_slide},
        tmp_path,
        item,
        Value("scores", "float32", (1, 30, 40), "one", resolution=0.5),
    )

    table = stacked(
        tmp_path,
        cut.grid,
        cut.items.keys,
        cut.items.placements,
        features_for(len(cut.items), (4,)),
        ("s",),
    )

    header = table.header
    assert (header.slide_width, header.slide_height) == (80, 60)
    assert (header.tile_size, header.stride) == (32, 32)
    assert table.coordinates.tolist() == [[x, y] for y in (0, 32) for x in (0, 32, 64)]


def test_stack_gives_a_table_with_a_row_axis_and_keeps_the_resolution() -> None:
    taken = Value("embedding", "float32", (2, 8), resolution=0.5)

    contract = a_stack().link(taken)

    assert contract.takes.fits(taken)
    assert contract.gives.given(contract.takes, taken) == Value(
        "table", "float32", (None, 2, 8), "one", resolution=0.5
    )
