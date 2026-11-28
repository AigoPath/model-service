"""The stage engine: gathers feeding models, progress, temporary files, outputs, cancellation.

Plans are built from component instances and fake models over `positional_slide`
(or a small slide); what the tests check is what a run writes, reports and
leaves behind.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import zlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from ratiopath.openslide import OpenSlide
from ratiopath.tiling import grid_tiles

from components.gathers.stack import Stack
from components.gathers.stitch import Stitch
from components.outputs.write import Write
from components.splits.tiles import Tiles
from components.steps.read_level import ReadLevel
from components.steps.threshold_regions import ThresholdRegions
from model_service.contracts.failures import FailureCode, RunFailure
from model_service.formats import embedding_table
from model_service.pipeline_runner.engine import run_plan
from model_service.pipeline_runner.streaming import Concurrency
from tests.components.helpers import FakeHandle, position_of, positional_slide
from tests.support.pipeline_catalog import model_file
from tests.support.plans import (
    Capture,
    Failing,
    build,
    handle,
    load_models,
    run,
)


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path



@pytest.fixture(scope="module")
def slide(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return positional_slide(
        tmp_path_factory.mktemp("slide") / "slide.tiff",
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


TILING = {"tile_size": 200, "mpp": 0.475, "stride_fraction": 0.5}
SCORES_200 = "type: scores, shape: [3, 200, 200]"
SCORES_96 = "type: scores, shape: [3, 96, 96]"
ON_MAP = {"tile_size": 96, "mpp": 0.475, "stride_fraction": 0.5}
GRID = list(
    grid_tiles(slide_extent=(1600, 1200), tile_extent=(200, 200), stride=(100, 100))
)


def identity_scores(tile: np.ndarray) -> np.ndarray:
    return tile.astype(np.float32)


def tile_at(slide: Path, x: int, y: int) -> np.ndarray:
    """The 200 px tile of level 1 at (x, y), as a run reads it."""
    with OpenSlide(slide) as opened:
        return np.ascontiguousarray(
            opened.read_tile(x, y, 200, 200, 1).transpose(2, 0, 1)
        )


def corner(tile: np.ndarray) -> np.ndarray:
    """The tile's top-left position as a vector of 8: x then y, four times each."""
    x, y = position_of(tile[:, 0, 0].T)
    return np.array([x] * 4 + [y] * 4, np.float32)


class Stalling:
    """A handle that answers like identity until a call number, then never."""

    def __init__(self, stall_at: int) -> None:
        self.calls = 0
        self.stall_at = stall_at
        self.stalled = asyncio.Event()

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.calls == self.stall_at:
            self.stalled.set()
            await asyncio.Event().wait()
        return tile.astype(np.float32)


class Jittering(FakeHandle):
    """A handle whose answers come back in a scrambled order."""

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        await asyncio.sleep(zlib.crc32(tile.tobytes()) % 5 / 1000)
        return await super().infer(tile)


def cascade_plan(
    root: Path, handles: dict[str, Any], models: tuple[str, ...] = ("a", "b")
) -> Any:
    """Tiles of the slide, a model, a map, tiles of the map, a model, a map; one model per tiling."""
    files = {models[0]: model_file(200, 0.475, output=SCORES_200)}
    files.update(
        {
            m: model_file(
                input="type: scores, shape: [3, 96, 96], mpp: 0.475",
                output=SCORES_96,
            )
            for m in models[1:]
        }
    )
    loaded = load_models(root, files)
    steps: list[Any] = [
        Tiles.from_options({**TILING, "skip_background": False}),
        loaded[models[0]],
        Stitch.from_options({}),
    ]
    for m in models[1:]:
        steps += [
            Tiles.from_options({**ON_MAP, "skip_background": False}),
            loaded[m],
            Stitch.from_options({}),
        ]
    return build(steps, {"map": Write.from_options({})}, handles)


def test_stacked_embeddings_come_out_as_a_table_in_key_order_with_the_producers_header(
    tmp_path: Path, slide: Path
) -> None:
    models = load_models(
        tmp_path / "catalog",
        {
            "encoder": model_file(
                200,
                0.475,
                output="type: embedding, summaries: [global, local], shape: [2, 8]",
            )
        },
    )

    def two_summaries(tile: np.ndarray) -> np.ndarray:
        return np.stack([corner(tile), corner(tile) + 1])

    plan = build(
        [Tiles.from_options({**TILING, "skip_background": True}), models["encoder"]],
        {"table": Stack.from_options({})},
        {"encoder": Jittering(two_summaries, "digest")},
    )

    table = embedding_table.read(
        run(plan, slide, tmp_path, concurrency=Concurrency(2, 16))["table"]
    )

    rows = [(int(c[0]), int(c[1])) for c in table.coordinates]
    assert rows == sorted(rows, key=lambda xy: (xy[1], xy[0]))
    assert 0 < len(rows) < len(GRID)
    # Each row is the model's answer to the tile at its own coordinates.
    np.testing.assert_array_equal(
        table.features[:, 0], [corner(tile_at(slide, x, y)) for x, y in rows]
    )
    np.testing.assert_array_equal(table.features[:, 1], table.features[:, 0] + 1)
    header = table.header
    assert (header.model_id, header.summary_names) == ("encoder", ("global", "local"))
    assert (header.slide_level, header.slide_width, header.slide_height) == (
        1,
        1600,
        1200,
    )
    assert (header.model_mpp, header.tile_size, header.stride) == (0.475, 200, 100)
    assert header.level_downsample == 1.9


def test_a_stacked_table_goes_to_a_model_that_takes_the_whole_slide(
    tmp_path: Path, slide: Path
) -> None:
    models = load_models(
        tmp_path / "catalog",
        {
            "encoder": model_file(
                200, 0.475, output="type: embedding, summaries: [tile], shape: [8]"
            ),
            "aggregator": model_file(
                input="type: table, shape: [null, 8], max_shape: [100, null]",
                output="type: scores, shape: [1, 1, 1]",
            ),
        },
    )
    seen: list[np.ndarray] = []

    def aggregate(table: np.ndarray) -> np.ndarray:
        seen.append(np.array(table))
        return np.full((1, 1, 1), table.sum(dtype=np.float64) / 1e6, np.float32)

    capture = Capture.from_options({})
    plan = build(
        [
            Tiles.from_options(
                {**TILING, "stride_fraction": 1.0, "skip_background": False}
            ),
            models["encoder"],
            Stack.from_options({}),
            models["aggregator"],
        ],
        {"score": capture},
        {"encoder": handle(corner), "aggregator": handle(aggregate)},
    )

    written = run(plan, slide, tmp_path)

    corners = [(int(x), int(y)) for x, y in GRID if x % 200 == 0 and y % 200 == 0]
    table = np.array([corner(tile_at(slide, x, y)) for x, y in corners], np.float32)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], table)
    expected = np.float32(table.sum(dtype=np.float64) / 1e6)
    assert np.load(written["score"]).item() == expected
    assert capture.item is not None
    assert capture.item.meta["model_id"] == "aggregator"
    assert capture.item.meta["summary_names"] == ()


def test_a_read_level_goes_to_a_model_that_takes_the_whole_level(
    tmp_path: Path, slide: Path
) -> None:
    models = load_models(
        tmp_path / "catalog",
        {
            "whole": model_file(
                input=(
                    "type: image, shape: [3, null, null], "
                    "max_shape: [null, 600, 800], mpp: 1.0"
                ),
                output="type: scores, shape: [1, 1, 1]",
            )
        },
    )
    shapes: list[tuple[int, ...]] = []

    def red(image: np.ndarray) -> np.ndarray:
        shapes.append(image.shape)
        score = image[0].sum(dtype=np.int64) / (255 * image[0].size)
        return np.full((1, 1, 1), score, np.float32)

    capture = Capture.from_options({})
    plan = build(
        [ReadLevel.from_options({"mpp": 1.0}), models["whole"]],
        {"score": capture},
        {"whole": handle(red)},
    )

    written = run(plan, slide, tmp_path)

    with OpenSlide(slide) as opened:
        assert opened.closest_level(1.0) == 2
        width, height = opened.level_dimensions[2]
        seen = opened.read_tile(0, 0, width, height, 2).transpose(2, 0, 1)
    assert shapes == [(3, height, width)]
    expected = np.float32(seen[0].sum(dtype=np.int64) / (255 * seen[0].size))
    assert np.load(written["score"]).item() == expected
    assert capture.item is not None
    assert capture.item.placements[0].scale == 1 / width
    assert capture.item.placements[0].level == 2


def test_a_plan_of_one_stage_reports_its_keys_share_skipped_keys_included(
    tmp_path: Path, slide: Path
) -> None:
    models = load_models(
        tmp_path / "catalog", {"id": model_file(200, 0.475, output=SCORES_200)}
    )
    plan = build(
        [Tiles.from_options({**TILING, "skip_background": True}), models["id"]],
        {"map": Stitch.from_options({})},
        {"id": handle(identity_scores)},
    )
    reports: list[float] = []

    run(plan, slide, tmp_path, report_progress=reports.append)

    keys = len(GRID)
    assert reports == [i / keys for i in range(1, keys + 1)]
    assert reports[-1] == 1.0


def test_progress_across_stages_is_completed_stages_plus_the_current_share(
    tmp_path: Path, slide: Path
) -> None:
    reports: list[float] = []
    at_second_stage: list[float] = []

    def second(tile: np.ndarray) -> np.ndarray:
        at_second_stage.append(reports[-1])
        return tile.astype(np.float32)

    plan = cascade_plan(
        tmp_path / "catalog", {"a": handle(identity_scores), "b": handle(second)}
    )

    run(plan, slide, tmp_path, report_progress=reports.append)

    assert reports == sorted(reports)
    assert reports[-1] == 1.0
    # The first of two stages ended at exactly half; the second started from it.
    assert reports.count(0.5) == 1
    assert at_second_stage[0] == 0.5
    assert all(r > 0.5 for r in reports[reports.index(0.5) + 1 :])


def test_progress_counts_every_key_of_a_stage_whose_tiles_are_all_dropped(
    tmp_path: Path,
) -> None:
    small = positional_slide(
        tmp_path / "small.tiff", size=(2048, 1536), downsamples=(1, 4), mpp=0.25
    )
    models = load_models(
        tmp_path / "catalog",
        {
            "segmenter": model_file(
                256, 0.25, output="type: scores, shape: [1, 256, 256]"
            ),
            "grader": model_file(
                128, 0.25, output="type: embedding, summaries: [corner], shape: [8]"
            ),
        },
    )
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
            Tiles.from_options(
                {
                    "tile_size": 128,
                    "mpp": 0.25,
                    "stride_fraction": 1.0,
                    "skip_background": False,
                    "region_of_interest": "ignored",
                }
            ),
            models["grader"],
        ],
        {"table": Stack.from_options({})},
        {
            "segmenter": handle(lambda tile: np.zeros((1, 256, 256), np.float32)),
            "grader": handle(corner),
        },
    )
    reports: list[float] = []

    written = run(plan, small, tmp_path, report_progress=reports.append)

    # Nothing was found, so no tile was read; the header still names the producer.
    table = embedding_table.read(written["table"])
    assert len(table.coordinates) == 0
    assert table.header.model_id == "grader"
    first_stage, second_stage = 8 * 6, 16 * 12
    assert len(reports) == first_stage + second_stage
    assert reports[-1] == 1.0


def test_temporary_maps_go_once_the_next_stage_is_done_and_when_the_run_ends(
    tmp_path: Path, slide: Path, own_temp_folder: Path
) -> None:
    during: dict[str, set[str]] = {}

    def watching(name: str) -> Any:
        def compute(tile: np.ndarray) -> np.ndarray:
            during.setdefault(
                name, {f.name for f in own_temp_folder.iterdir() if f.is_file()}
            )
            return tile.astype(np.float32)

        return handle(compute)

    plan = cascade_plan(
        tmp_path / "catalog",
        {"a": watching("a"), "b": watching("b"), "c": watching("c")},
        ("a", "b", "c"),
    )

    run(plan, slide, tmp_path)

    # The first map was a file while the second stage ran, and gone by the third.
    assert during["a"] != set()
    assert during["a"] & during["b"] != set()
    assert during["a"].isdisjoint(during["c"])
    assert during["b"] & during["c"] != set()
    assert os.listdir(own_temp_folder) == []


def test_a_failing_stage_leaves_no_temporary_map_and_no_output(
    tmp_path: Path, slide: Path, own_temp_folder: Path
) -> None:
    class Failing_(FakeHandle):
        async def infer(self, tile: np.ndarray) -> np.ndarray:
            raise ConnectionError("replica died")

    plan = cascade_plan(
        tmp_path / "catalog",
        {"a": handle(identity_scores), "b": Failing_(identity_scores, "digest")},
    )

    with pytest.raises(RunFailure) as failure:
        run(plan, slide, tmp_path)

    assert failure.value.code == FailureCode.MODEL_FAILED
    assert os.listdir(own_temp_folder) == []
    assert not (tmp_path / "map").exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_cancelling_a_run_in_its_second_stage_leaves_nothing(
    tmp_path: Path, slide: Path, own_temp_folder: Path
) -> None:
    stalling = Stalling(stall_at=5)
    plan = cascade_plan(
        tmp_path / "catalog", {"a": handle(identity_scores), "b": stalling}
    )

    async def cancelled() -> None:
        task = asyncio.create_task(
            run_plan(
                plan,
                {"slide": slide},
                {"map": tmp_path / "map"},
                concurrency=Concurrency(2, 4),
            )
        )
        await stalling.stalled.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancelled())

    assert os.listdir(own_temp_folder) == []
    assert not (tmp_path / "map").exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_outputs_are_written_all_or_none(tmp_path: Path, slide: Path) -> None:
    models = load_models(
        tmp_path / "catalog", {"id": model_file(200, 0.475, output=SCORES_200)}
    )
    (tmp_path / "map").write_bytes(b"the previous run's map")

    plan = build(
        [
            Tiles.from_options({**TILING, "skip_background": False}),
            models["id"],
            Stitch.from_options({}),
        ],
        {"map": Write.from_options({}), "bad": Failing.from_options({})},
        {"id": handle(identity_scores)},
    )

    with pytest.raises(RuntimeError, match="second output"):
        run(plan, slide, tmp_path)

    assert (tmp_path / "map").read_bytes() == b"the previous run's map"
    assert not (tmp_path / "bad").exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_a_run_keeps_a_full_model_batch_in_flight(tmp_path: Path, slide: Path) -> None:
    models = load_models(
        tmp_path / "catalog", {"id": model_file(200, 0.475, output=SCORES_200)}
    )
    active = 0
    most = 0

    class Counting(FakeHandle):
        async def infer(self, tile: np.ndarray) -> np.ndarray:
            nonlocal active, most
            active += 1
            most = max(most, active)
            await asyncio.sleep(0.005)
            active -= 1
            return tile.astype(np.float32)

    plan = build(
        [Tiles.from_options({**TILING, "skip_background": False}), models["id"]],
        {"map": Stitch.from_options({})},
        {"id": Counting(identity_scores, "digest")},
    )

    run(plan, slide, tmp_path, concurrency=Concurrency(in_flight=1))

    # `model_file`'s batch is 8, so the run raised its single key in flight to 8.
    assert most == 8


def test_a_model_without_a_handle_is_refused_when_the_plan_is_built(
    tmp_path: Path,
) -> None:
    models = load_models(
        tmp_path / "catalog", {"id": model_file(200, 0.475, output=SCORES_200)}
    )

    with pytest.raises(ValueError, match="no handle for the model 'id'"):
        build(
            [Tiles.from_options(TILING), models["id"]], {"map": Stitch.from_options({})}
        )


def test_a_step_that_does_not_take_the_value_before_it_names_both_ends(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=r"`stitch` takes .* slide"):
        build([Stitch.from_options({})], {"map": Write.from_options({})})


def test_an_output_that_cannot_take_the_final_value_is_refused(tmp_path: Path) -> None:
    models = load_models(
        tmp_path / "catalog", {"id": model_file(200, 0.475, output=SCORES_200)}
    )

    with pytest.raises(ValueError, match="output 'map' takes"):
        build(
            [Tiles.from_options(TILING), models["id"]],
            {"map": Write.from_options({})},
            {"id": handle(identity_scores)},
        )


def test_two_outputs_of_one_name_are_refused(tmp_path: Path) -> None:
    from model_service.pipeline_runner.plan import PlanBuilder

    models = load_models(
        tmp_path / "catalog",
        {
            "e": model_file(
                200, 0.475, output="type: embedding, summaries: [s], shape: [8]"
            )
        },
    )
    builder = PlanBuilder({"e": handle(corner)})
    builder.add(Tiles.from_options(TILING)).add_model(models["e"])
    builder.output("x", Stack.from_options({}))
    with pytest.raises(ValueError, match="two outputs are named 'x'"):
        builder.output("x", Stack.from_options({}))


def test_a_run_needs_its_outputs_named_and_placed_like_the_plans(
    tmp_path: Path, slide: Path
) -> None:
    from model_service.contracts.failures import InvalidInvocation

    models = load_models(
        tmp_path / "catalog", {"id": model_file(200, 0.475, output=SCORES_200)}
    )
    plan = build(
        [Tiles.from_options(TILING), models["id"]],
        {"map": Stitch.from_options({})},
        {"id": handle(identity_scores)},
    )

    with pytest.raises(InvalidInvocation, match="missing"):
        asyncio.run(run_plan(plan, {"slide": slide}, {"other": tmp_path / "o"}))
