"""Mask steps through a whole run, from a temporary catalog with fake models.

The pipelines are YAML files in a temporary catalog, loaded and run the way a
deployment runs them, over `positional_slide`. Fake models make every output an
exact function of where a tile sits, so the tiles that were cut are read off
the outputs and compared with the ones the masks leave by hand.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from model_service.catalog import load_catalog
from model_service.contracts.failures import InvalidInvocation
from model_service.formats import embedding_table
from model_service.pipeline_runner import run_pipeline
from tests.components.helpers import mask_file, position_of, positional_slide
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from pathlib import Path

    from model_service.catalog.pipelines import Pipeline


class Fake:
    """A model handle whose answer is a function of the tile."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        return np.asarray(self.answer(tile))


def stripes(tile: np.ndarray) -> np.ndarray:
    """1 where the red channel (x % 256) is 128 or more, 0 elsewhere."""
    return (tile[:1] >= 128).astype(np.float32)


def corner(tile: np.ndarray) -> np.ndarray:
    return position_of(tile[:, 0, 0].T).astype(np.float32)


MODELS = {
    "segmenter": model_file(256, 0.25, output="type: scores, shape: [1, 256, 256]"),
    "grader": model_file(
        128, 0.25, output="type: embedding, summaries: [corner], shape: [2]"
    ),
}
HANDLES = {"segmenter": Fake(stripes), "grader": Fake(corner)}
# Mask pixels 20..50 across and 10..30 down, 32 level-0 pixels each.
BLOCK = np.zeros((71, 95), bool)
BLOCK[10:30, 20:50] = True


def catalog(root: Path, steps: str) -> Pipeline:
    for name, text in MODELS.items():
        write(root, f"models/{name}.yaml", text)
    write(
        root,
        "pipelines/a1.yaml",
        f"""
        steps: [{steps}]
        outputs: {{corners: {{use: stack}}}}
        """,
    )
    return load_catalog(root, registry=REGISTRY).pipelines["a1"]


def run(pipeline: Pipeline, inputs: dict[str, Path], out: Path) -> Any:
    asyncio.run(run_pipeline(pipeline, inputs, {"corners": out}, HANDLES))
    return embedding_table.read(out)


@pytest.fixture(scope="module")
def slide(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return positional_slide(tmp_path_factory.mktemp("slide") / "slide.tiff")


MASK_THEN_TILE = (
    "{use: mask_input}, {use: tiles, tile_size: 256, mpp: 0.25, stride_fraction: 1.0},"
    " {model: segmenter}, {use: stitch}, {use: score_threshold},"
    " {use: tiles, tile_size: 128, mpp: 0.25, stride_fraction: 1.0}, {model: grader}"
)


def test_a_mask_input_then_a_thresholded_segmentation_limit_the_second_models_tiles(
    tmp_path: Path, slide: Path
) -> None:
    pipeline = catalog(tmp_path / "catalog", MASK_THEN_TILE)
    mask = mask_file(tmp_path / "mask.tiff", BLOCK)

    table = run(pipeline, {"slide": slide, "tissue_mask": mask}, tmp_path / "out")

    # Tiles of 128 px in the stripes (x % 256 = 128) over the block. Columns are
    # 32 level-0 pixels wide, so a tile at x spans columns x / 32 .. + 4, which
    # reach the block's columns 20..50 for x from 640 to 1408. Rows are
    # 2280 / 71 = 32.11 pixels tall: a tile at y spans rows int(y / 32.11) ..
    # + 3, which reach the block's rows 10..30 for y from 384 to 896 (the tile
    # at 256 ends at row 9).
    wanted = [(x, y) for y in range(384, 960, 128) for x in (640, 896, 1152, 1408)]
    assert [tuple(c) for c in table.coordinates] == wanted
    np.testing.assert_array_equal(
        table.features.reshape(len(wanted), 2), np.array(wanted, np.float32)
    )
    assert table.header.model_id == "grader"


def test_the_pipeline_asks_for_the_mask_and_a_run_without_it_is_refused(
    tmp_path: Path, slide: Path
) -> None:
    pipeline = catalog(tmp_path / "catalog", MASK_THEN_TILE)

    assert pipeline.inputs == {"slide": True, "tissue_mask": True}
    with pytest.raises(InvalidInvocation, match=r"missing required \['tissue_mask'\]"):
        run(pipeline, {"slide": slide}, tmp_path / "out")


def test_a_pipeline_without_a_mask_step_filters_nothing(
    tmp_path: Path, slide: Path
) -> None:
    pipeline = catalog(
        tmp_path / "catalog",
        "{use: tiles, tile_size: 128, mpp: 0.25, stride_fraction: 1.0}, {model: grader}",
    )

    table = run(pipeline, {"slide": slide}, tmp_path / "out")

    assert len(table.coordinates) == 24 * 18
