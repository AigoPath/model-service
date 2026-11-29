"""A model step keeps what its items carried and names itself as their producer."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from components import Items, Placement, Producer, RunContext
from model_service.pipeline_runner.mappers import ModelMapper
from tests.support.pipeline_catalog import model_file
from tests.support.plans import handle, load_models


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


# A map of 4 x 6 cells over a 24 x 16 px level, 4 px a cell.
MAP = Placement(0, 0, 0, 24, 16, 1.0, (24, 16), (0.5, 0.5), 0.25)


def mapped(
    tmp_path: Path,
    model_text: str,
    items: Items,
    compute: Callable[[np.ndarray], np.ndarray],
) -> Items:
    model = load_models(tmp_path / "catalog", {"m": model_text})["m"]
    mapper = ModelMapper(model, handle(compute))
    with RunContext(tmp_path, {}) as run, ThreadPoolExecutor(1) as pool:
        return asyncio.run(mapper.apply(items, run, pool))


def test_a_model_on_a_stitched_map_keeps_its_scored_mask(tmp_path: Path) -> None:
    scored = np.zeros((4, 6), bool)
    scored[1:3, 2:5] = True
    item = Items.one(np.zeros((1, 4, 6), np.float32), MAP, key=(), scored=scored)
    text = model_file(
        input="type: scores, shape: [1, 4, 6], mpp: 2.0",
        output="type: scores, shape: [1, 4, 6]",
    )

    out = mapped(tmp_path, text, item, lambda cells: 1 - cells)

    np.testing.assert_array_equal(out.values, np.ones((1, 1, 4, 6), np.float32))
    assert out.scored is scored
    assert out.placements == (MAP,)
    assert out.producer == Producer("m", ())


def test_a_model_that_changes_the_maps_cells_drops_the_mask_that_no_longer_fits(
    tmp_path: Path,
) -> None:
    scored = np.ones((4, 6), bool)
    item = Items.one(np.zeros((1, 4, 6), np.float32), MAP, scored=scored)
    text = model_file(
        input="type: scores, shape: [1, 4, 6], mpp: 2.0",
        output="type: scores, shape: [1, 1, 1]",
    )

    out = mapped(tmp_path, text, item, lambda cells: cells.mean(keepdims=True))

    assert out.values.shape == (1, 1, 1, 1)
    assert out.scored is None
