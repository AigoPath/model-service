"""`write`: a one-item final value, written in its value type's format through the type's writer.

The values written are what `stitch` and `stack` give, and the files are read
back through the format readers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from shapely import box

from components import Destination, Items, Placement, RunContext, Value
from components.gathers.stack import Stack
from components.gathers.stitch import Stitch
from components.outputs.write import Write
from components.splits.tiles import Tiles
from model_service.formats import embedding_table, regions, score_grid, value
from model_service.formats.regions import Region
from tests.components.helpers import fake_slide
from tests.components.helpers.splitting import run_split


if TYPE_CHECKING:
    from pathlib import Path


def a_write() -> Write:
    built = Write.from_options({})
    assert isinstance(built, Write)
    return built


def written(directory: Path, item: Items, taken: Value, name: str = "out") -> Path:
    output = a_write()
    with RunContext(directory, {}) as run:
        output.open(Destination(name, directory), taken, run, None)
        output.add(item)
        return output.close()


def test_a_stitched_map_is_written_as_a_score_grid(tmp_path: Path) -> None:
    slide = fake_slide(tmp_path / "slide.tiff")
    cut = run_split(
        Tiles.from_options({"tile_size": 64, "mpp": 0.5, "skip_background": False}),  # type: ignore[arg-type]
        {"slide": slide},
        tmp_path,
    )
    scores = (
        np.random.default_rng(1).random((len(cut.items), 1, 8, 8)).astype(np.float32)
    )
    stitch = Stitch.from_options({})
    assert isinstance(stitch, Stitch)
    with RunContext(tmp_path, {}) as run:
        stitch.open(cut.grid, Value("scores", "float32", (1, 8, 8)), run)
        stitch.add(Items(cut.items.keys, scores, cut.items.placements))
        result = stitch.close()
        try:
            path = written(
                tmp_path,
                result,
                Value("scores", "float32", (1, 32, 32), "one"),
                "heatmap",
            )
        finally:
            stitch.release()

    assert path == tmp_path / "heatmap.npz"
    grid = score_grid.read(path)
    assert grid.values.shape == (1, 32, 32)
    assert grid.scored.all()
    assert grid.level_size == (256, 256)


def test_a_stacked_table_is_written_as_an_embedding_table(tmp_path: Path) -> None:
    slide = fake_slide(tmp_path / "slide.tiff")
    cut = run_split(
        Tiles.from_options({"tile_size": 128, "mpp": 0.5, "skip_background": False}),  # type: ignore[arg-type]
        {"slide": slide},
        tmp_path,
    )
    features = np.arange(len(cut.items) * 3, dtype=np.float32).reshape(-1, 3)
    stack = Stack.from_options({})
    assert isinstance(stack, Stack)
    with RunContext(tmp_path, {}) as run:
        stack.open(cut.grid, Value("embedding", "float32", (3,)), run)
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
            path = written(
                tmp_path,
                result,
                Value("table", "float32", (None, 3), "one"),
                "embeddings",
            )
        finally:
            stack.release()

    assert path == tmp_path / "embeddings.h5"
    table = embedding_table.read(path)
    np.testing.assert_array_equal(table.features, features)
    assert table.header.model_id == "m"


def test_scalars_and_regions_are_written_in_their_formats(tmp_path: Path) -> None:
    place = Placement(0, 0, 0, 10, 10, 1.0)

    scalar = written(
        tmp_path,
        Items.one(np.float64(0.75), place),
        Value("value", "float64", (), "one"),
    )
    area = written(
        tmp_path,
        Items.one((Region("a", box(0, 0, 4, 4)),), place),
        Value("regions", "object", (), "one"),
        "areas",
    )

    assert value.read(scalar) == 0.75
    assert [r.id for r in regions.read(area)] == ["a"]
    assert area.suffix == ".geojson"


def test_write_takes_the_one_item_value_before_it_and_gives_the_same() -> None:
    taken = Value("scores", "float32", (2, 30, 40), "one", resolution=0.5)

    contract = a_write().link(taken)

    assert contract.takes == taken
    assert contract.gives == taken
    assert contract.refusal is None


def test_write_does_not_take_many_items() -> None:
    tiles = Value("scores", "float32", (1, 8, 8), resolution=0.5)

    contract = a_write().link(tiles)

    assert not contract.takes.fits(tiles)
    assert contract.takes.count == "one"


@pytest.mark.parametrize("type_name", ["image", "slide", "embedding"])
def test_write_refuses_a_value_type_with_no_file_format(type_name: str) -> None:
    contract = a_write().link(Value(type_name, "uint8", (3, 4, 4), "one"))

    assert contract.refusal is not None
    assert f"`{type_name}`" in contract.refusal
    assert "region_values" in contract.refusal


def test_a_second_item_is_refused(tmp_path: Path) -> None:
    item = Items.one(np.float64(1.0), Placement(0, 0, 0, 1, 1, 1.0))
    output = a_write()
    with RunContext(tmp_path, {}) as run:
        output.open(
            Destination("out", tmp_path),
            Value("value", "float64", (), "one"),
            run,
            None,
        )
        output.add(item)

        with pytest.raises(ValueError, match="one item"):
            output.add(item)
