"""Inputs of a declared variable shape: one at a time, in a thread, capped, sent with a shape header."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import TYPE_CHECKING, Any, ClassVar

import lz4.frame
import numpy as np
import pytest

from components import Runtime, Step, Value
from model_service.catalog.models import resolve_model
from model_service.model_host.guards import ModelInputError
from model_service.model_host.host import ModelHost
from model_service.registry import Registry, default_registry


if TYPE_CHECKING:
    from collections.abc import Coroutine
    from pathlib import Path

    from components import BatchFunction, RuntimeContext


class Probe:
    """What one test's runtime saw: batch sizes, threads and how many calls overlapped."""

    def __init__(self) -> None:
        self.batches: list[int] = []
        self.threads: list[int] = []
        self.active = 0
        self.peak = 0
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self._lock = threading.Lock()

    def enter(self, rows: int) -> None:
        with self._lock:
            self.batches.append(rows)
            self.threads.append(threading.get_ident())
            self.active += 1
            self.peak = max(self.peak, self.active)
        self.started.set()

    def leave(self) -> None:
        with self._lock:
            self.active -= 1


def rows_runtime(probe: Probe) -> type[Runtime]:
    """A runtime scoring an input by its mean (pixels over 255), reporting to `probe`."""

    class Rows(Runtime):
        name = "rows"

        @property
        def variable_shapes(self) -> bool:
            return True

        def load(self, path: Path, context: RuntimeContext) -> BatchFunction:
            def run(batch: np.ndarray) -> np.ndarray:
                probe.enter(len(batch))
                try:
                    assert probe.release.wait(2), "the test never released the runtime"
                    scale = 255 if batch.dtype == np.uint8 else 1
                    return (
                        batch.reshape(len(batch), -1).mean(axis=1, dtype=np.float32)
                        / scale
                    )
                finally:
                    probe.leave()

            return run

    return Rows


class Echo(Runtime):
    """Gives back what it gets, so a post step sees the input."""

    name = "echo"

    def load(self, path: Path, context: RuntimeContext) -> BatchFunction:
        return lambda batch: batch


class DropFirst(Step):
    """Test step: keeps the first of the runtime's rows; unreduced leaves it out."""

    name = "drop_first"
    takes: ClassVar[Value] = Value(None, "float32", ("rows", 3))
    gives: ClassVar[Value] = Value("embedding", "float32", (3,))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values[:, 0]

    def unreduced(self, output: np.ndarray) -> np.ndarray:
        return output[1:]


MOST = 6
TIMEOUT = 10


@pytest.fixture
def probe() -> Probe:
    return Probe()


def run[T](scenario: Coroutine[Any, Any, T]) -> T:
    """Run a scenario on a fresh loop; a hang fails the test instead of stalling it."""
    return asyncio.run(asyncio.wait_for(scenario, TIMEOUT))


def declaration(**blocks: Any) -> dict[str, Any]:
    return {
        "loader": {"use": "local", "path": "unused"},
        "runtime": {"use": "rows"},
        "input": {"type": "table", "shape": [None, 3], "max_shape": [MOST, None]},
        "output": {"type": "scores", "shape": [1, 1, 1], "range": [0, 1]},
        "batching": {"max_size": 4, "wait_s": 0.05},
        "resources": {"memory_gib": 1},
    } | blocks


def host(tmp_path: Path, probe: Probe, **blocks: Any) -> ModelHost:
    registry = Registry(
        {
            (c.kind, c.name): c
            for c in [*default_registry(), rows_runtime(probe), Echo, DropFirst]
        }
    )
    model = resolve_model("rows", declaration(**blocks), registry)
    return ModelHost(model, cache_root=tmp_path)


def table(rows: int) -> np.ndarray:
    return np.linspace(0, 1, rows * 3, dtype=np.float32).reshape(rows, 3)


def test_variable_inputs_run_one_at_a_time_in_a_thread(
    tmp_path: Path, probe: Probe
) -> None:
    sizes = [2, 5, 3, 6]

    async def scenario() -> tuple[list[np.ndarray], int]:
        served = host(tmp_path, probe)
        scores = await asyncio.gather(*(served.infer(table(n)) for n in sizes))
        return scores, threading.get_ident()

    scores, loop_thread = run(scenario())

    assert probe.batches == [1, 1, 1, 1]
    assert probe.peak == 1
    assert loop_thread not in probe.threads
    np.testing.assert_allclose(
        [s.item() for s in scores], [table(n).mean() for n in sizes], rtol=1e-6
    )


def test_the_event_loop_and_describe_stay_free_while_the_runtime_runs(
    tmp_path: Path, probe: Probe
) -> None:
    probe.release.clear()

    async def scenario() -> dict[str, Any]:
        served = host(tmp_path, probe)
        pending = asyncio.create_task(served.infer(table(4)))
        while not probe.started.is_set():
            await asyncio.sleep(0.005)
        described = served.describe()
        await asyncio.sleep(0.01)
        assert not pending.done()
        probe.release.set()
        await pending
        return described

    described = run(scenario())

    assert described["id"] == "rows"
    assert probe.batches == [1]


def test_cancelling_a_request_keeps_the_next_one_waiting_for_the_runtime(
    tmp_path: Path, probe: Probe
) -> None:
    probe.release.clear()

    async def scenario() -> tuple[list[int], BaseException | np.ndarray]:
        served = host(tmp_path, probe)
        first = asyncio.create_task(served.infer(table(2)))
        while not probe.started.is_set():
            await asyncio.sleep(0.005)
        first.cancel()
        second = asyncio.create_task(served.infer(table(3)))
        await asyncio.sleep(0.05)
        started_meanwhile = list(probe.batches)
        probe.release.set()
        scores = await second
        with pytest.raises(asyncio.CancelledError):
            await first
        return started_meanwhile, scores

    started_meanwhile, scores = run(scenario())

    assert started_meanwhile == [1]
    assert probe.batches == [1, 1]
    assert probe.peak == 1
    assert scores.item() == pytest.approx(table(3).mean())


def test_an_input_larger_than_the_declared_maximum_fails_the_request(
    tmp_path: Path, probe: Probe
) -> None:
    async def scenario() -> np.ndarray:
        served = host(tmp_path, probe)
        await served.infer(table(MOST))
        return await served.infer(table(MOST + 1))

    with pytest.raises(
        ModelInputError, match=r"^rows takes at most 6 along axis 0, got 7"
    ):
        run(scenario())

    assert probe.batches == [1]


def body(values: np.ndarray) -> bytes:
    return lz4.frame.compress(values.tobytes())


async def raw(served: ModelHost, values: np.ndarray, **headers: str) -> Any:
    return await served.raw(body(values), headers)


def test_a_raw_request_sends_its_shape_in_a_header(
    tmp_path: Path, probe: Probe
) -> None:
    async def scenario() -> list[Any]:
        served = host(tmp_path, probe)
        return [
            await raw(served, table(n), **{"x-input-shape": f"({n}, 3)"})
            for n in (2, 5)
        ]

    replies = run(scenario())

    assert [json.loads(r.content) for r in replies] == pytest.approx(
        [table(2).mean(), table(5).mean()]
    )


def test_a_raw_request_with_one_size_varying_needs_no_header(
    tmp_path: Path, probe: Probe
) -> None:
    reply = run(raw(host(tmp_path, probe), table(4)))

    assert json.loads(reply.content) == pytest.approx(table(4).mean())


@pytest.mark.parametrize(
    ("rows", "shape", "message"),
    [
        (2, "(2, 4)", r"axis 1 is fixed at 3"),
        (2, "(2, 3, 1)", r"rank 3"),
        (7, "(7, 3)", r"more than 72 bytes"),
        (2, "two by three", r"x-input-shape"),
        (2, "(4, 3)", r"holds 24 bytes.*\(4, 3\)"),
        (2, "(0, 3)", r"positive.*\(0, 3\)"),
        (2, "(-1, 3)", r"positive.*\(-1, 3\)"),
    ],
)
def test_a_raw_shape_header_that_breaks_the_declaration_fails_the_request(
    tmp_path: Path, probe: Probe, rows: int, shape: str, message: str
) -> None:
    with pytest.raises(ModelInputError, match=message):
        run(raw(host(tmp_path, probe), table(rows), **{"x-input-shape": shape}))

    assert probe.batches == []


IMAGE = {
    "type": "image",
    "shape": [3, None, None],
    "max_shape": [None, 8, 8],
    "mpp": 0.5,
}


def test_an_image_input_keeps_its_channels_last_body(
    tmp_path: Path, probe: Probe
) -> None:
    pixels = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    served = host(tmp_path, probe, input=IMAGE)

    reply = run(raw(served, pixels, **{"x-input-shape": "(3, 4, 5)"}))

    assert json.loads(reply.content) == pytest.approx(pixels.mean() / 255)


def test_a_raw_shape_header_past_one_axis_maximum_fails_the_request(
    tmp_path: Path, probe: Probe
) -> None:
    served = host(tmp_path, probe, input=IMAGE)

    with pytest.raises(ModelInputError, match=r"at most 8 along axis 2, got 9"):
        run(
            raw(served, np.zeros((2, 9, 3), np.uint8), **{"x-input-shape": "(3, 2, 9)"})
        )

    assert probe.batches == []


def test_two_varying_sizes_need_the_header(tmp_path: Path, probe: Probe) -> None:
    served = host(tmp_path, probe, input=IMAGE)

    with pytest.raises(ModelInputError, match=r"x-input-shape"):
        run(raw(served, np.zeros((4, 5, 3), np.uint8)))


def test_a_body_that_decompresses_past_the_declared_maximum_is_refused(
    tmp_path: Path, probe: Probe
) -> None:
    served = host(tmp_path, probe)
    largest = MOST * 3 * 4
    bomb = lz4.frame.compress(bytes(64 * 1024 * 1024))

    assert len(bomb) < 1024 * 1024
    with pytest.raises(ModelInputError, match=rf"more than {largest} bytes"):
        run(served.raw(bomb, {}))

    assert probe.batches == []


def test_a_body_of_exactly_the_declared_maximum_is_read(
    tmp_path: Path, probe: Probe
) -> None:
    reply = run(raw(host(tmp_path, probe), table(MOST)))

    assert json.loads(reply.content) == pytest.approx(table(MOST).mean())


def test_a_fixed_input_bounds_its_body_by_its_shape(
    tmp_path: Path, probe: Probe
) -> None:
    served = host(
        tmp_path,
        probe,
        runtime={"use": "echo"},
        input={"type": "table", "shape": [4, 3]},
        post=[{"use": "drop_first"}],
        output={"type": "embedding", "summaries": ["global"]},
    )

    with pytest.raises(ModelInputError, match=r"more than 48 bytes"):
        run(raw(served, table(5)))


@pytest.mark.parametrize("frame", [b"not lz4 at all", b"", body(table(2))[:-8]])
def test_a_body_that_is_not_a_whole_lz4_frame_is_refused(
    tmp_path: Path, probe: Probe, frame: bytes
) -> None:
    with pytest.raises(ModelInputError, match=r"LZ4"):
        run(host(tmp_path, probe).raw(frame, {}))


def test_an_unpooled_reply_applies_what_each_post_step_says_it_leaves_out(
    tmp_path: Path, probe: Probe
) -> None:
    served = host(
        tmp_path,
        probe,
        runtime={"use": "echo"},
        input={"type": "table", "shape": [4, 3]},
        post=[{"use": "drop_first"}],
        output={"type": "embedding", "summaries": ["global"]},
    )
    rows = table(4)

    pooled, unpooled = run(_both(served, rows))

    assert pooled.headers == {"x-output-shape": "(3,)"}
    np.testing.assert_array_equal(_features(pooled), rows[0])
    assert unpooled.headers == {"x-output-shape": "(3, 3)"}
    np.testing.assert_array_equal(_features(unpooled).reshape(3, 3), rows[1:])


async def _both(served: ModelHost, rows: np.ndarray) -> tuple[Any, Any]:
    return (
        await raw(served, rows),
        await raw(served, rows, **{"x-pool-tokens": "false"}),
    )


def _features(reply: Any) -> np.ndarray:
    return np.frombuffer(lz4.frame.decompress(reply.content), np.float32)
