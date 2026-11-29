"""Value types write an item in their data format; a reader of that format reads it back.

Items are built here as `stitch` and `stack` leave them: a map with its
`scored` mask, a table as its finished file.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from components import Items, Placement
from components.value_types import scores as score_grid
from components.value_types import table as embedding_table
from components.value_types import value


if TYPE_CHECKING:
    from pathlib import Path


LEVEL_1 = Placement(1, 0, 0, 300, 200, 2.0, (300, 200), (0.52, 0.51))


def test_scores_are_written_as_a_score_grid(tmp_path: Path) -> None:
    values = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4) / 24
    scored = np.array([[1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 0]], bool)
    item = Items.one(values, replace(LEVEL_1, scale=1 / 80), scored=scored)
    path = tmp_path / "map.npz"

    score_grid.write_item(path, item)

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

    score_grid.write_item(tmp_path / "map.npz", item)

    grid = score_grid.read(tmp_path / "map.npz")
    assert grid.scored.all()
    assert grid.cell_size == 8.0


def test_a_score_map_names_the_whole_level_it_lies_on(tmp_path: Path) -> None:
    # A map over the top-left 160 x 96 px of a 300 x 200 level.
    corner = replace(LEVEL_1, width=160, height=96, scale=1 / 32)
    item = Items.one(np.zeros((1, 3, 5), np.float32), corner)

    score_grid.write_item(tmp_path / "map.npz", item)

    assert score_grid.read(tmp_path / "map.npz").level_size == (300, 200)


def test_a_finished_table_file_is_moved_into_place(tmp_path: Path) -> None:
    made = tmp_path / "made.h5"
    made.write_bytes(b"table")

    embedding_table.write_item(
        tmp_path / "table.h5", Items.one(embedding_table.TableFile(made), LEVEL_1)
    )

    assert (tmp_path / "table.h5").read_bytes() == b"table"
    assert not made.exists()


def test_a_value_is_written_in_its_format(tmp_path: Path) -> None:
    place = replace(LEVEL_1, width=10, height=10)

    value.write_item(tmp_path / "v.json", Items.one(np.float64(0.25), place))

    assert value.read(tmp_path / "v.json") == 0.25
