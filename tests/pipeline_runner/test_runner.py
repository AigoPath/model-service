"""The pipeline runner core: progress, failures, cancellation, the output file.

Each test loads a small pipeline over `fake_slide()` (256 x 256 px at 0.5
µm/px, a pink disc on glass) read as 64 px tiles with stride 32: a 7 x 7 grid.
"""

from __future__ import annotations

import asyncio
import logging
import zlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from components import InvalidInvocation
from components.value_types import scores as score_grid
from model_service.catalog import load_catalog
from model_service.contracts.failures import RunFailure
from model_service.pipeline_runner import Concurrency, run_pipeline
from tests.components.helpers import fake_model, fake_slide
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from pathlib import Path

    from model_service.catalog.pipelines import Pipeline


KEYS = 49
ALL_TILES = "{use: tiles}"


def pipeline(
    tmp_path: Path,
    *,
    tiles: str = "{use: tiles}",
    steps: str = "{model: m1}",
    gather: str = "{use: stitch}",
    output: str = "heatmap",
    model_output: str = "type: scores, shape: [1, 1, 1]",
) -> Pipeline:
    root = tmp_path / "catalog"
    write(root, "models/m1.yaml", model_file(output=model_output))
    write(
        root,
        "pipelines/a1.yaml",
        f"""
        steps: [{tiles}, {steps}, {gather}]
        output: {output}
        """,
    )
    return load_catalog(root, registry=REGISTRY).pipelines["a1"]


class FakeModel:
    """The fake model, counting calls; it can fail, stall or answer late."""

    def __init__(
        self,
        *,
        fail_at: int = 0,
        stall_at: int = 0,
        output: Any = None,
        jitter: bool = False,
    ) -> None:
        self.model = fake_model(tile_size=64, mpp=0.5)
        self.calls = 0
        self.fail_at, self.stall_at, self.output, self.jitter = (
            fail_at,
            stall_at,
            output,
            jitter,
        )
        self.stalled = asyncio.Event()

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.calls == self.fail_at:
            raise ConnectionError("replica died")
        if self.calls == self.stall_at:
            self.stalled.set()
            await asyncio.Event().wait()
        if self.jitter:
            await asyncio.sleep(zlib.crc32(tile.tobytes()) % 5 / 1000)
        return self.output if self.output is not None else await self.model.infer(tile)


@pytest.fixture
def slide(tmp_path: Path) -> Path:
    return fake_slide(tmp_path / "slide.tiff")


@pytest.fixture
def out(tmp_path: Path) -> Path:
    directory = tmp_path / "out"
    directory.mkdir()
    return directory


def run(
    resolved: Pipeline,
    slide: Path,
    output: Path,
    model: FakeModel | None = None,
    **options: Any,
) -> Path:
    models = {"m1": model or FakeModel()} if resolved.models else {}
    return asyncio.run(
        run_pipeline(resolved, {"slide": slide}, output, models, **options)
    )


def test_progress_is_the_share_of_keys_done_skipped_tiles_included(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    model = FakeModel()
    progress: list[float] = []

    run(
        pipeline(tmp_path, tiles="{use: tissue_otsu}, {use: tiles}"),
        slide,
        out / "heatmap.npz",
        model,
        concurrency=Concurrency(in_flight=1),
        report_progress=progress.append,
    )

    assert 0 < model.calls < KEYS
    assert progress == [i / KEYS for i in range(1, KEYS + 1)]


class PeakModel(FakeModel):
    """The fake model, recording the most calls it held at once."""

    def __init__(self) -> None:
        super().__init__()
        self.open = self.peak = 0

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        self.open += 1
        self.peak = max(self.peak, self.open)
        await asyncio.sleep(0.001)
        self.open -= 1
        return await super().infer(tile)


def test_a_run_keeps_a_full_model_batch_in_flight(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    model = PeakModel()
    resolved = pipeline(tmp_path, tiles=ALL_TILES)

    run(
        resolved,
        slide,
        out / "heatmap.npz",
        model,
        concurrency=Concurrency(in_flight=1),
    )

    assert model.peak == resolved.models["m1"].batching.max_size


def test_a_model_free_pipeline_runs_without_handles(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = pipeline(
        tmp_path,
        tiles="{use: tiles, tile_size: 64, mpp: 0.5}",
        steps="{use: mean_intensity}",
    )

    written = run(resolved, slide, out / "heatmap.npz")

    grid = score_grid.read(written)
    assert grid.values.shape == (1, 8, 8)
    assert grid.scored.all()


@pytest.mark.parametrize(
    ("model", "code", "retryable"),
    [
        (FakeModel(fail_at=5), "model_failed", True),
        (
            FakeModel(output=np.full((1, 1, 1), np.nan, np.float32)),
            "invalid_model_output",
            False,
        ),
        (
            FakeModel(output=np.zeros((2, 1, 1), np.float32)),
            "invalid_model_output",
            False,
        ),
    ],
    ids=["call fails", "not finite", "wrong shape"],
)
def test_a_failing_model_fails_the_run_with_its_code_and_writes_nothing(
    tmp_path: Path, slide: Path, out: Path, model: FakeModel, code: str, retryable: bool
) -> None:
    with pytest.raises(RunFailure) as raised:
        run(pipeline(tmp_path), slide, out / "heatmap.npz", model)

    assert (raised.value.code, raised.value.retryable) == (code, retryable)
    assert list(out.iterdir()) == []


def test_features_that_change_shape_between_tiles_fail_the_embedding_table(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = pipeline(
        tmp_path,
        tiles=ALL_TILES,
        gather="{use: stack}",
        output="embeddings",
        model_output="type: embedding, summaries: [tile]",
    )

    class Growing(FakeModel):
        async def infer(self, tile: np.ndarray) -> np.ndarray:
            self.calls += 1
            return np.ones(4 if self.calls < 5 else 5, np.float32)

    with pytest.raises(RunFailure) as raised:
        run(resolved, slide, out / "embeddings.h5", Growing())

    assert (raised.value.code, raised.value.retryable) == (
        "invalid_model_output",
        False,
    )
    assert list(out.iterdir()) == []


def test_cancelling_a_run_leaves_no_output(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = pipeline(tmp_path)
    model = FakeModel(stall_at=3)

    async def cancel_when_stalled() -> None:
        task = asyncio.create_task(
            run_pipeline(resolved, {"slide": slide}, out / "h.npz", {"m1": model})
        )
        await model.stalled.wait()
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(cancel_when_stalled())
    assert list(out.iterdir()) == []


def test_cancelling_a_run_twice_still_waits_for_running_reads_before_closing_the_split(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = pipeline(
        tmp_path,
        tiles="{use: slow_tiles, load_s: 0.5}",
        steps="{use: mean_intensity}",
    )

    async def cancel_while_reading() -> None:
        task = asyncio.create_task(
            run_pipeline(resolved, {"slide": slide}, out / "t.npz", {})
        )
        await asyncio.sleep(0.1)
        task.cancel()
        await asyncio.sleep(0.05)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(cancel_while_reading())
    assert list(out.iterdir()) == []


def test_a_failed_run_leaves_the_file_it_would_have_replaced(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    destination = out / "heatmap.npz"
    run(pipeline(tmp_path), slide, destination)
    before = destination.read_bytes()

    # The failing run scores differently, so a heatmap it replaced would show.
    other_scores = FakeModel(output=np.full((1, 1, 1), 0.25, np.float32), fail_at=5)
    with pytest.raises(RunFailure):
        run(pipeline(tmp_path), slide, destination, other_scores)

    assert destination.read_bytes() == before
    assert [p.name for p in out.iterdir()] == ["heatmap.npz"]


def test_the_run_logs_the_time_each_step_takes(
    tmp_path: Path, slide: Path, out: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="model_service.pipeline_runner"):
        run(pipeline(tmp_path), slide, out / "heatmap.npz")

    summary = caplog.records[-1].getMessage()
    assert "1 stages" in summary
    for stage in ("tiles", "model m1", "stitch", "output"):
        assert f"{stage} " in summary and " ms" in summary


@pytest.mark.parametrize(
    ("inputs", "output", "message"),
    [
        ({}, "h.npz", "missing required ['slide']"),
        (
            {"slide": "slide.tiff", "mask": "slide.tiff"},
            "h.npz",
            "unknown ['mask']",
        ),
        ({"slide": "slide.tiff"}, "slide.tiff", "must not replace an input"),
        ({"slide": "slide.tiff"}, "out", "is a directory"),
        ({"slide": "slide.tiff"}, "slide.tiff/h.npz", "not a directory"),
        ({"slide": "slide.tiff"}, "x" * 250 + ".npz", "name is too long"),
    ],
)
def test_inputs_and_an_output_that_do_not_fit_are_refused(
    tmp_path: Path,
    slide: Path,
    out: Path,
    inputs: dict[str, str],
    output: str,
    message: str,
) -> None:
    resolved = pipeline(tmp_path)

    with pytest.raises(InvalidInvocation) as raised:
        asyncio.run(
            run_pipeline(
                resolved,
                {k: tmp_path / v for k, v in inputs.items()},
                tmp_path / output,
                {"m1": FakeModel()},
            )
        )

    assert message in str(raised.value)


def test_a_directory_given_as_an_output_is_refused_and_left_intact(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    (out / "keep.txt").write_text("results")

    with pytest.raises(InvalidInvocation, match="is a directory"):
        run(pipeline(tmp_path), slide, out)

    assert (out / "keep.txt").read_text() == "results"


class Encoder:
    """An encoder's handle: two summaries per tile, each its mean brightness."""

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        return np.full((2, 4), tile.mean() / 255, np.float32)


class Head:
    """A head's handle: one score per tile, the mean of the value it takes."""

    def __init__(self) -> None:
        self.taken: set[tuple[str, tuple[int, ...]]] = set()

    async def infer(self, value: np.ndarray) -> np.ndarray:
        self.taken.add((str(value.dtype), value.shape))
        return np.full((1, 1, 1), value.mean(), np.float32)


def test_a_head_takes_the_value_the_model_before_it_gives(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    root = tmp_path / "catalog"
    write(
        root,
        "models/encoder.yaml",
        model_file(output="type: embedding, summaries: [a, b], shape: [2, 4]"),
    )
    write(
        root,
        "models/head.yaml",
        model_file(input="type: embedding, shape: [2, 4]"),
    )
    write(
        root,
        "pipelines/a1.yaml",
        f"""
        steps: [{ALL_TILES}, {{model: encoder}}, {{model: head}}, {{use: stitch}}]
        output: heatmap
        """,
    )
    resolved = load_catalog(root, registry=REGISTRY).pipelines["a1"]
    head = Head()

    written = asyncio.run(
        run_pipeline(
            resolved,
            {"slide": slide},
            out / "heatmap.npz",
            {"encoder": Encoder(), "head": head},
        )
    )

    grid = score_grid.read(written, score_grid.FORMAT.media_type)
    assert head.taken == {("float32", (2, 4))}
    assert grid.scored.all()
    assert 0 < grid.values.min() <= grid.values.max() <= 1


def test_a_pipeline_runs_again_with_components_of_its_own(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = pipeline(tmp_path)

    first = run(resolved, slide, out / "a.npz")
    second = run(resolved, slide, out / "b.npz")

    a, b = score_grid.read(first), score_grid.read(second)
    # Tiles arrive in any order, so the averages agree to float precision.
    np.testing.assert_allclose(a.values, b.values, atol=1e-6)
    np.testing.assert_array_equal(a.scored, b.scored)


def test_a_model_step_without_a_handle_is_a_programming_error(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    with pytest.raises(ValueError, match="no handle for the models"):
        asyncio.run(
            run_pipeline(pipeline(tmp_path), {"slide": slide}, out / "h.npz", {})
        )
