"""The new pipeline shapes, end to end: a catalog folder in, output files out.

Each test writes models and a pipeline into a temporary catalog, resolves it as
the control plane does, and runs it through the replica core over
`positional_slide` with fake models whose answers are exact functions of the
tile. What is checked is what a caller sees: the files written, the result, and
what a failed or cancelled run leaves behind.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from ratiopath.openslide import OpenSlide
from shapely.geometry import box

from components import InvalidInvocation
from components.value_types import regions
from components.value_types import scores as score_grid
from model_service.catalog import load_catalog
from model_service.catalog.pipelines import resolve_run
from model_service.contracts.failures import FailureCode, RunFailure
from model_service.contracts.invocation import (
    InputAccessContext,
    Invocation,
    SharedPathInput,
)
from model_service.contracts.pipeline_http import PipelineRunRequest
from model_service.pipeline_runner.replica import PipelineReplica
from model_service.pipeline_runner.settings import ReplicaSettings
from model_service.providers.input_access import InputAccess, InputAccessFactory
from model_service.providers.standalone.shared_storage import SharedStorageAccessFactory
from tests.components.helpers import (
    FakeHandle,
    handles_for,
    mask_file,
    position_of,
    positional_slide,
)
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path

    from model_service.catalog.pipelines import ResolvedPipeline
    from model_service.contracts.invocation import ExecutionContext
    from model_service.contracts.result import RunResult


@pytest.fixture
def storage(tmp_path: Path) -> Path:
    root = tmp_path / "shared"
    root.mkdir()
    return root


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


class Progress(InputAccess):
    """Shared-storage access that keeps the progress sent to it."""

    def __init__(self, shared: InputAccess, sent: list[float]) -> None:
        self._shared = shared
        self.sent = sent

    def input_path(self, name: str) -> Path:
        return self._shared.input_path(name)

    def output_path(self, relative_path: str) -> Path:
        return self._shared.output_path(relative_path)

    async def report_progress(self, fraction: float) -> None:
        self.sent.append(fraction)

    async def aclose(self) -> None:
        await self._shared.aclose()


class ProgressAccess(InputAccessFactory):
    def __init__(self, root: Path, sent: list[float]) -> None:
        self._root = root
        self._sent = sent

    async def create(
        self, invocation: Invocation, execution_context: ExecutionContext
    ) -> InputAccess:
        shared = await SharedStorageAccessFactory([self._root]).create(
            invocation, execution_context
        )
        return Progress(shared, self._sent)


def resolve(
    root: Path, models: Mapping[str, str], steps: str, output: str
) -> ResolvedPipeline:
    """Write the models and one pipeline, `p1`, into a catalog and resolve it."""
    for name, text in models.items():
        write(root, f"models/{name}.yaml", text)
    write(
        root,
        "pipelines/p1.yaml",
        f"steps: [{steps}]\noutput: {output}\n",
    )
    return resolve_run(load_catalog(root, registry=REGISTRY), "p1")


def run(
    resolved: ResolvedPipeline,
    storage: Path,
    functions: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    *,
    inputs: Mapping[str, str] | None = None,
    handles: Mapping[str, Any] | None = None,
    progress: list[float] | None = None,
    **replica_options: Any,
) -> RunResult:
    """Run `resolved` on `storage/slide.tiff` through the replica core.

    The output goes to `storage/<output>.<extension>`.
    """
    given = {**handles_for(resolved, functions), **(handles or {})}
    replica = PipelineReplica(
        ReplicaSettings(shared_storage_roots=(storage,)),
        models=given.__getitem__,
        access=(
            None
            if progress is None
            else {"shared_storage": ProgressAccess(storage, progress)}
        ),
        **replica_options,
    )
    return asyncio.run(replica.run(request(resolved, storage, inputs)))


def request(
    resolved: ResolvedPipeline, storage: Path, inputs: Mapping[str, str] | None = None
) -> PipelineRunRequest:
    return PipelineRunRequest(
        invocation=Invocation(
            inputs={
                name: SharedPathInput(path)
                for name, path in {"slide": "slide.tiff", **(inputs or {})}.items()
            },
            configuration=None,
            input_access=InputAccessContext("shared_storage", {"root": str(storage)}),
            deadline_at=datetime.now(UTC) + timedelta(minutes=5),
            output_path=None,
        ),
        pipeline=resolved.document,
    )


def level_pixels(slide: Path, mpp: float) -> np.ndarray:
    """The pixels of the level closest to `mpp`, channels first."""
    with OpenSlide(slide) as opened:
        level = opened.closest_level(mpp)
        width, height = opened.level_dimensions[level]
        rgb = opened.read_tile(0, 0, width, height, level)
    return rgb.transpose(2, 0, 1)


def leftovers(*folders: Path) -> list[str]:
    """Files other than the run's inputs and finished outputs: staging files, maps."""
    return sorted(
        str(p)
        for folder in folders
        for p in folder.rglob("*")
        if p.is_file() and p.name not in KEPT
    )


KEPT = {"slide.tiff", "regions.geojson", "mask.tiff"}

# ---- two stages: a map limits where the slide is tiled again --------------

CASCADE_STEPS = (
    "{use: tiles, tile_size: 200, mpp: 0.475, stride_fraction: 0.5}, {model: first},"
    " {use: stitch}, {use: score_threshold},"
    " {use: tiles, tile_size: 96, mpp: 0.475, stride_fraction: 0.5}, {model: second}"
)
CASCADE_MODELS = {
    "first": model_file(200, 0.475, output="type: scores, shape: [1, 200, 200]"),
    "second": model_file(96, 0.475, output="type: scores, shape: [3, 96, 96]"),
}


def halve(tile: np.ndarray) -> np.ndarray:
    """One channel of 0.5 or more wherever there is a tile, so every cell passes."""
    return tile[:1].astype(np.float32) / 510 + np.float32(0.5)


def as_scores(tile: np.ndarray) -> np.ndarray:
    return tile.astype(np.float32)


@pytest.fixture(scope="module")
def pyramid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return positional_slide(tmp_path_factory.mktemp("pyramid") / "slide.tiff")


# ---- stack, then a model over the whole table -----------------------------


def corner(tile: np.ndarray) -> np.ndarray:
    """The tile's top-left position as a vector of 8: x four times, y four times."""
    x, y = position_of(tile[:, 0, 0].T)
    return np.array([x] * 4 + [y] * 4, np.float32)


def test_a_stack_then_a_slide_model_sees_every_tile_in_row_order(
    tmp_path: Path, storage: Path, pyramid: Path
) -> None:
    shutil.copy(pyramid, storage / "slide.tiff")
    resolved = resolve(
        tmp_path / "catalog",
        {
            "encoder": model_file(
                200, 0.475, output="type: embedding, summaries: [tile], shape: [8]"
            ),
            "aggregator": model_file(
                input="type: table, shape: [48, 8]",
                output="type: scores, shape: [1, 1, 1]",
            ),
        },
        "{use: tiles, tile_size: 200, mpp: 0.475, stride_fraction: 1.0},"
        " {model: encoder}, {use: stack}, {model: aggregator}",
        "score",
    )
    seen: list[np.ndarray] = []

    def aggregate(table: np.ndarray) -> np.ndarray:
        seen.append(np.array(table))
        return np.full((1, 1, 1), table.sum(dtype=np.float64) / 1e6, np.float32)

    run(resolved, storage, {"encoder": corner, "aggregator": aggregate})

    # Level 1 is 1600 x 1200: 8 x 6 tiles of 200, row by row.
    rows = [(x, y) for y in range(0, 1200, 200) for x in range(0, 1600, 200)]
    table = np.array([[x] * 4 + [y] * 4 for x, y in rows], np.float32)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], table)
    score = score_grid.read(storage / "score.npz")
    assert score.values.shape == (1, 1, 1)
    assert score.values[0, 0, 0] == np.float32(table.sum(dtype=np.float64) / 1e6)


# ---- an encoder, a head on its embeddings, then stitch ---------------------


def test_a_head_after_an_encoder_scores_each_tile_like_a_scorer_on_pixels(
    tmp_path: Path, storage: Path, pyramid: Path
) -> None:
    """An embedding has no pixel resolution, so the head's map is placed per tile."""
    shutil.copy(pyramid, storage / "slide.tiff")
    tiling = "{use: tiles, tile_size: 200, mpp: 0.475, stride_fraction: 0.5}"
    encoded = resolve(
        tmp_path / "encoded",
        {
            "encoder": model_file(
                200, 0.475, output="type: embedding, summaries: [tile], shape: [8]"
            ),
            "head": model_file(
                input="type: embedding, shape: [8]",
                output="type: scores, shape: [1, 1, 1]",
            ),
        },
        f"{tiling}, {{model: encoder}}, {{model: head}}, {{use: stitch}}",
        "heatmap",
    )
    direct = resolve(
        tmp_path / "direct",
        {"scorer": model_file(200, 0.475, output="type: scores, shape: [1, 1, 1]")},
        f"{tiling}, {{model: scorer}}, {{use: stitch}}",
        "heatmap",
    )

    def x_of(features: np.ndarray) -> np.ndarray:
        return np.full((1, 1, 1), features[0] / 1600, np.float32)

    def x_of_tile(tile: np.ndarray) -> np.ndarray:
        return x_of(corner(tile))

    assert encoded.pipeline.output.value.resolution is None
    run(encoded, storage, {"encoder": corner, "head": x_of})
    heads = score_grid.read(storage / "heatmap.npz")
    run(direct, storage, {"scorer": x_of_tile})
    pixels = score_grid.read(storage / "heatmap.npz")

    # Level 1 is 1600 x 1200; tiles of 200 every 100 pixels.
    assert (heads.level, heads.level_size) == (1, (1600, 1200))
    assert heads.cell_size == pixels.cell_size == 100
    np.testing.assert_array_equal(heads.values, pixels.values)
    np.testing.assert_array_equal(heads.scored, pixels.scored)


# ---- a whole level, then a model over the whole slide ---------------------


def test_a_read_level_then_a_whole_slide_model_gets_the_level_in_one_piece(
    tmp_path: Path, storage: Path, pyramid: Path
) -> None:
    shutil.copy(pyramid, storage / "slide.tiff")
    resolved = resolve(
        tmp_path / "catalog",
        {
            "whole": model_file(
                input="type: image, shape: [3, 570, 760], mpp: 1.0",
                output="type: scores, shape: [1, 1, 1]",
            )
        },
        "{use: read_level, mpp: 1.0}, {model: whole}",
        "score",
    )
    seen: list[np.ndarray] = []

    def red_share(image: np.ndarray) -> np.ndarray:
        seen.append(np.array(image))
        return np.full((1, 1, 1), image[0].mean(dtype=np.float64) / 255, np.float32)

    run(resolved, storage, {"whole": red_share})

    level = level_pixels(pyramid, 1.0)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], level)
    score = score_grid.read(storage / "score.npz")
    assert score.values[0, 0, 0] == np.float32(level[0].mean(dtype=np.float64) / 255)


# ---- a mask and drawn regions against an analytic fixture ------------------

# 3040 x 2272 is 95 x 71 blocks of 32 pixels, so a mask picture lines up exactly.
SIZE = (3040, 2272)
BLOCKS = np.zeros((71, 95), bool)
BLOCKS[10:40, 20:70] = True  # x 640..2240, y 320..1280
REGIONS = (
    regions.Region("inside", box(800, 400, 2000, 1000)),
    regions.Region("off the mask", box(100, 100, 500, 300)),
    regions.Region("half on it", box(1500, 800, 2600, 1500)),
)
SEGMENTER = {
    "segmenter": model_file(256, 0.25, output="type: scores, shape: [1, 256, 256]")
}
MASKED_STEPS = (
    "{use: mask_input}, {use: roi, required: true},"
    " {use: tiles, tile_size: 256, mpp: 0.25, stride_fraction: 1.0},"
    " {model: segmenter}, {use: stitch}"
)


def stripes(tile: np.ndarray) -> np.ndarray:
    """1 where the red channel, x % 256, is 128 or more."""
    return (tile[:1] >= 128).astype(np.float32)


def pixels_in(region: regions.Region) -> np.ndarray:
    """A level-0 boolean picture of the region's pixels, whose corners are whole."""
    x0, y0, x1, y1 = (int(c) for c in region.geometry.bounds)
    picture = np.zeros(SIZE[::-1], bool)
    picture[y0:y1, x0:x1] = True
    return picture


def test_the_map_is_scored_exactly_where_the_mask_and_a_region_both_reach(
    tmp_path: Path, storage: Path
) -> None:
    positional_slide(storage / "slide.tiff", size=SIZE, downsamples=(1, 4))
    mask_file(storage / "mask.tiff", BLOCKS)
    regions.write(storage / "regions.geojson", REGIONS)
    resolved = resolve(tmp_path / "catalog", SEGMENTER, MASKED_STEPS, "heatmap")

    result = run(
        resolved,
        storage,
        {"segmenter": stripes},
        inputs={"tissue_mask": "mask.tiff", "region_of_interest": "regions.geojson"},
    )

    assert set(result.outputs) == {"heatmap"}
    tissue = np.kron(BLOCKS, np.ones((32, 32), bool))
    stripe = (np.arange(SIZE[0]) % 256 >= 128)[None, :]
    # The map is scored exactly in the 256 px tiles that both the mask and some
    # region reach, each asked on its own.
    asked = np.zeros(SIZE[::-1], bool)
    for region in REGIONS:
        asked |= pixels_in(region)
    scored = np.zeros(SIZE[::-1], bool)
    for y in range(0, SIZE[1], 256):
        for x in range(0, SIZE[0], 256):
            window = (slice(y, y + 256), slice(x, x + 256))
            if tissue[window].any() and asked[window].any():
                scored[window] = True
    grid = score_grid.read(storage / "heatmap.npz")
    width, height = SIZE
    np.testing.assert_array_equal(grid.scored[:height, :width], scored)
    np.testing.assert_array_equal(
        grid.values[0, :height, :width][scored],
        np.broadcast_to(stripe, SIZE[::-1])[scored].astype(np.float32),
    )
    assert not grid.scored.all()


# ---- failure, cancellation, progress, temporary files ----------------------

SEGMENT = (
    "{use: tiles, tile_size: 256, mpp: 0.25, stride_fraction: 1.0},"
    " {model: segmenter}, {use: stitch}"
)


def test_when_the_run_fails_the_file_it_would_have_replaced_stays(
    tmp_path: Path, storage: Path, own_temp_folder: Path
) -> None:
    positional_slide(storage / "slide.tiff", size=(2048, 1536), downsamples=(1, 4))
    (storage / "regions.geojson").write_text("this is not GeoJSON")
    (storage / "heatmap.npz").write_bytes(b"the previous heatmap")
    resolved = resolve(
        tmp_path / "catalog", SEGMENTER, f"{{use: roi}}, {SEGMENT}", "heatmap"
    )

    with pytest.raises(InvalidInvocation):
        run(
            resolved,
            storage,
            {"segmenter": stripes},
            inputs={"region_of_interest": "regions.geojson"},
        )

    assert (storage / "heatmap.npz").read_bytes() == b"the previous heatmap"
    assert leftovers(storage, own_temp_folder) == [str(storage / "heatmap.npz")]


class Raising(FakeHandle):
    """A handle that fails from a call number on."""

    def __init__(self, digest: str, fail_from: int) -> None:
        super().__init__(as_scores, digest)
        self.fail_from = fail_from

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        if self.calls + 1 >= self.fail_from:
            raise ConnectionError("replica died")
        return await super().infer(tile)


def test_a_model_failing_in_the_second_stage_leaves_no_output_and_no_temporary_file(
    tmp_path: Path, storage: Path, pyramid: Path, own_temp_folder: Path
) -> None:
    shutil.copy(pyramid, storage / "slide.tiff")
    (storage / "map.npz").write_bytes(b"the previous map")
    resolved = resolve(
        tmp_path / "catalog",
        CASCADE_MODELS,
        f"{CASCADE_STEPS}, {{use: stitch}}",
        "map",
    )
    failing = Raising(resolved.model_digests["second"], fail_from=3)

    with pytest.raises(RunFailure) as raised:
        run(
            resolved,
            storage,
            {"first": halve, "second": as_scores},
            handles={"second": failing},
        )

    assert raised.value.code == FailureCode.MODEL_FAILED
    assert failing.calls == 2
    assert (storage / "map.npz").read_bytes() == b"the previous map"
    assert leftovers(storage, own_temp_folder) == [str(storage / "map.npz")]


def test_cancelling_a_run_in_its_second_stage_leaves_no_output_and_no_temporary_file(
    tmp_path: Path, storage: Path, pyramid: Path, own_temp_folder: Path
) -> None:
    shutil.copy(pyramid, storage / "slide.tiff")
    resolved = resolve(
        tmp_path / "catalog",
        CASCADE_MODELS,
        f"{CASCADE_STEPS}, {{use: stitch}}",
        "map",
    )
    stalled = asyncio.Event()

    class Stalling(FakeHandle):
        async def infer(self, tile: np.ndarray) -> np.ndarray:
            if self.calls == 2:
                stalled.set()
                await asyncio.Event().wait()
            return await super().infer(tile)

    second = Stalling(as_scores, resolved.model_digests["second"])
    first = handles_for(resolved, {"first": halve, "second": as_scores})["first"]
    replica = PipelineReplica(
        ReplicaSettings(shared_storage_roots=(storage,)),
        models={"first": first, "second": second}.__getitem__,
    )

    async def cancelled() -> None:
        task = asyncio.create_task(replica.run(request(resolved, storage)))
        await asyncio.wait_for(stalled.wait(), 30)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancelled())

    assert first.calls > 0
    assert leftovers(storage, own_temp_folder) == []


def test_progress_across_both_stages_reaches_the_provider_in_order_and_ends_at_one(
    tmp_path: Path, storage: Path, pyramid: Path, own_temp_folder: Path
) -> None:
    shutil.copy(pyramid, storage / "slide.tiff")
    resolved = resolve(
        tmp_path / "catalog",
        CASCADE_MODELS,
        f"{CASCADE_STEPS}, {{use: stitch}}",
        "map",
    )
    sent: list[float] = []

    class Slow(FakeHandle):
        """Keeps the second stage going long enough for the provider to hear of it."""

        async def infer(self, tile: np.ndarray) -> np.ndarray:
            await asyncio.sleep(0.002)
            return await super().infer(tile)

    run(
        resolved,
        storage,
        {"first": halve, "second": as_scores},
        handles={"second": Slow(as_scores, resolved.model_digests["second"])},
        progress=sent,
        progress_interval_seconds=0.001,
    )

    assert sent == sorted(sent)
    # Full once, at the end; a share of half belongs to each stage before it.
    assert sent.count(1.0) == 1
    assert any(f < 0.5 for f in sent)
    assert any(0.5 < f < 1 for f in sent)
    assert leftovers(storage, own_temp_folder) == [str(storage / "map.npz")]
