"""The validity band rides along: split, map, model and gather keep it.

Plans run over `positional_slide` with fake models. A narrowing step puts a
band on the slide, and probes after the model and after the gather note the
band each batch carries; they must see the very band the step gave.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from ratiopath.tiling import grid_tiles

from components import Placement
from components.gathers.stitch import Stitch
from components.outputs.write import Write
from components.splits.tiles import Tiles
from tests.components.helpers import positional_slide
from tests.support.pipeline_catalog import model_file
from tests.support.plans import Narrow, Probe, build, handle, load_models, run


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def slide(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return positional_slide(tmp_path_factory.mktemp("slide") / "slide.tiff")


TILING = {"tile_size": 200, "mpp": 0.475, "stride_fraction": 0.5}
ON_MAP = {"tile_size": 96, "mpp": 0.475, "stride_fraction": 0.5}
LEVEL_1 = Placement(1, 0, 0, 1600, 1200, 1.9)
GRID = list(
    grid_tiles(slide_extent=(1600, 1200), tile_extent=(200, 200), stride=(100, 100))
)


def left_half() -> Narrow:
    """Narrows the slide to the left half of level 1, 10 px a raster pixel."""
    valid = np.zeros((120, 160), bool)
    valid[:, :80] = True
    return Narrow.by(valid, LEVEL_1)


def tilewise(tile: np.ndarray) -> np.ndarray:
    return tile.astype(np.float32)


def models(root: Path) -> dict[str, object]:
    return dict(
        load_models(
            root,
            {
                "a": model_file(
                    200, 0.475, output="type: scores, shape: [3, 200, 200]"
                ),
                "b": model_file(
                    input="type: scores, shape: [3, 96, 96], mpp: 0.475",
                    output="type: scores, shape: [3, 96, 96]",
                ),
            },
        )
    )


def test_a_band_reaches_the_model_output_and_the_gathers_item(
    tmp_path: Path, slide: Path
) -> None:
    loaded = models(tmp_path / "catalog")
    narrow, per_tile, per_map = left_half(), Probe.new(), Probe.new()
    plan = build(
        [
            narrow,
            Tiles.from_options({**TILING, "skip_background": False}),
            loaded["a"],
            per_tile,
            Stitch.from_options({}),
            per_map,
        ],
        {"map": Write.from_options({})},
        {"a": handle(tilewise)},
    )

    run(plan, slide, tmp_path / "out")

    assert len(narrow.given.layers) == 1
    assert per_tile.seen
    assert all(band is narrow.given for band in per_tile.seen)
    assert len(per_map.seen) == 1
    assert per_map.seen[0] is narrow.given


def test_a_run_with_no_narrowing_step_has_everything_valid(
    tmp_path: Path, slide: Path
) -> None:
    loaded = models(tmp_path / "catalog")
    per_tile, per_map = Probe.new(), Probe.new()
    plan = build(
        [
            Tiles.from_options({**TILING, "skip_background": False}),
            loaded["a"],
            per_tile,
            Stitch.from_options({}),
            per_map,
        ],
        {"map": Write.from_options({})},
        {"a": handle(tilewise)},
    )

    run(plan, slide, tmp_path / "out")

    for band in [*per_tile.seen, *per_map.seen]:
        assert band.layers == ()
        assert band.regions is None


def test_a_band_survives_a_second_split_model_and_gather(
    tmp_path: Path, slide: Path
) -> None:
    loaded = models(tmp_path / "catalog")
    narrow = left_half()
    per_first, per_second, at_end = Probe.new(), Probe.new(), Probe.new()
    plan = build(
        [
            narrow,
            Tiles.from_options({**TILING, "skip_background": False}),
            loaded["a"],
            per_first,
            Stitch.from_options({}),
            Tiles.from_options({**ON_MAP, "skip_background": False}),
            loaded["b"],
            per_second,
            Stitch.from_options({}),
            at_end,
        ],
        {"map": Write.from_options({})},
        {"a": handle(tilewise), "b": handle(tilewise)},
    )

    run(plan, slide, tmp_path / "out")

    for probe in (per_first, per_second, at_end):
        assert probe.seen
        assert all(band is narrow.given for band in probe.seen)


def test_steps_narrow_the_band_they_were_given(tmp_path: Path, slide: Path) -> None:
    loaded = models(tmp_path / "catalog")
    first, second = left_half(), left_half()
    at_end = Probe.new()
    plan = build(
        [
            first,
            second,
            Tiles.from_options({**TILING, "skip_background": False}),
            loaded["a"],
            Stitch.from_options({}),
            at_end,
        ],
        {"map": Write.from_options({})},
        {"a": handle(tilewise)},
    )

    run(plan, slide, tmp_path / "out")

    assert len(at_end.seen[0].layers) == 2
    assert at_end.seen[0] is second.given
    assert at_end.seen[0].layers[0] is first.given.layers[0]


def test_tiles_are_cut_only_where_the_band_lets_them_through(
    tmp_path: Path, slide: Path
) -> None:
    loaded = models(tmp_path / "catalog")
    per_tile = Probe.new()
    plan = build(
        [
            left_half(),
            Tiles.from_options({**TILING, "skip_background": False}),
            loaded["a"],
            per_tile,
            Stitch.from_options({}),
        ],
        {"map": Write.from_options({})},
        {"a": handle(tilewise)},
    )

    run(plan, slide, tmp_path / "out")

    # A raster pixel is 10 level-1 pixels, valid below column 80, which is x < 800.
    expected = sorted((y, x) for x, y in GRID if x < 800)
    assert sorted(key[-2:] for key in per_tile.keys) == expected
