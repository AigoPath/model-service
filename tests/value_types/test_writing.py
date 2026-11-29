"""Value types write an item in their data format; a reader of that format reads it back.

The scores and table writers need what a gather leaves on its result (a map's
`scored` mask, a table's producer and rows), so those items are built here as
`stitch` and `stack` make them.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from components import Grid, Items, Placement, Producer, Rows
from model_service.formats import embedding_table, score_grid, value
from model_service.value_types import ValueTypeError, get


if TYPE_CHECKING:
    from pathlib import Path


LEVEL_1 = Placement(1, 0, 0, 300, 200, 2.0, (300, 200), (0.52, 0.51))
GRID = Grid(
    source=LEVEL_1,
    extent=(300, 200),
    tile_extent=(64, 64),
    stride=(32, 32),
    mpp=0.5,
)


def test_scores_are_written_as_a_score_grid(tmp_path: Path) -> None:
    values = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4) / 24
    scored = np.array([[1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 0]], bool)
    item = Items.one(values, replace(LEVEL_1, scale=1 / 80), scored=scored)
    path = tmp_path / "map.npz"

    get("scores").write(path, item)

    grid = score_grid.read(path)
    np.testing.assert_array_equal(grid.values, values)
    np.testing.assert_array_equal(grid.scored, scored)
    assert (grid.level, grid.level_size, grid.cell_size, grid.mpp) == (
        1,
        (300, 200),
        80.0,
        (0.52, 0.51),
    )


def test_scores_without_a_scored_mask_count_every_cell_and_take_the_cell_size_from_the_scale(
    tmp_path: Path,
) -> None:
    item = Items.one(
        np.zeros((1, 2, 2), np.float32),
        Placement(0, 0, 0, 16, 16, 1.0, (16, 16), (0.5, 0.5), 0.125),
    )

    get("scores").write(tmp_path / "map.npz", item)

    grid = score_grid.read(tmp_path / "map.npz")
    assert grid.scored.all()
    assert grid.cell_size == 8.0


def test_a_score_map_names_the_whole_level_it_lies_on(tmp_path: Path) -> None:
    # A map over the top-left 160 x 96 px of a 300 x 200 level.
    corner = replace(LEVEL_1, width=160, height=96, scale=1 / 32)
    item = Items.one(np.zeros((1, 3, 5), np.float32), corner)

    get("scores").write(tmp_path / "map.npz", item)

    assert score_grid.read(tmp_path / "map.npz").level_size == (300, 200)


def table_item(rows: int, summaries: tuple[str, ...]) -> Items:
    shape = (rows, 3) if len(summaries) == 1 else (rows, len(summaries), 3)
    features = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    coordinates = np.stack([np.arange(rows) * 32, np.arange(rows) * 16], axis=1).astype(
        np.int64
    )
    return Items.one(
        features,
        LEVEL_1,
        producer=Producer("virchow2", summaries),
        rows=Rows(GRID, coordinates),
    )


@pytest.mark.parametrize("summaries", [("global",), ("global", "local_mean")])
def test_a_table_is_written_as_an_embedding_table_with_a_header_from_the_grid(
    tmp_path: Path, summaries: tuple[str, ...]
) -> None:
    item = table_item(5, summaries)

    get("table").write(tmp_path / "table.h5", item)

    table = embedding_table.read(tmp_path / "table.h5")
    assert table.header == embedding_table.Header(
        model_id="virchow2",
        summary_names=summaries,
        slide_level=1,
        level_downsample=2.0,
        slide_width=300,
        slide_height=200,
        mpp_x=0.52,
        mpp_y=0.51,
        model_mpp=0.5,
        tile_size=64,
        stride=32,
    )
    np.testing.assert_array_equal(table.features, item.values[0])
    assert item.rows is not None
    np.testing.assert_array_equal(table.coordinates, item.rows.coordinates)


def test_an_empty_table_has_the_formats_empty_shape(tmp_path: Path) -> None:
    item = table_item(0, ("a", "b"))

    get("table").write(tmp_path / "table.h5", item)

    table = embedding_table.read(tmp_path / "table.h5")
    assert table.features.shape == (0, 2, 0)
    assert len(table.coordinates) == 0


def test_a_table_over_a_map_names_its_tile_in_level_pixels(tmp_path: Path) -> None:
    cells = Placement(0, 0, 0, 80, 60, 1.0, (256, 256), (0.5, 0.5), 0.5)
    grid = Grid(cells, (40, 30), (16, 16), (8, 8), 0.5)
    item = table_item(1, ("a",))
    assert item.rows is not None
    item = replace(item, rows=Rows(grid, item.rows.coordinates))

    get("table").write(tmp_path / "table.h5", item)

    header = embedding_table.read(tmp_path / "table.h5").header
    assert (header.slide_width, header.slide_height) == (80, 60)
    assert (header.tile_size, header.stride) == (32, 16)


def test_a_table_without_its_producer_cannot_be_written(tmp_path: Path) -> None:
    item = replace(table_item(1, ("a",)), producer=None)

    with pytest.raises(ValueError, match="producing model"):
        get("table").write(tmp_path / "table.h5", item)


def test_a_value_is_written_in_its_format(tmp_path: Path) -> None:
    place = replace(LEVEL_1, width=10, height=10)

    get("value").write(tmp_path / "v.json", Items.one(np.float64(0.25), place))

    assert value.read(tmp_path / "v.json") == 0.25


@pytest.mark.parametrize("name", ["slide", "image", "embedding"])
def test_a_type_without_a_file_format_cannot_be_written(
    tmp_path: Path, name: str
) -> None:
    item = Items.one(np.zeros((3, 2, 2), np.uint8), replace(LEVEL_1, width=2, height=2))

    with pytest.raises(ValueTypeError, match=f"`{name}`.*no file format"):
        get(name).write(tmp_path / "x", item)
