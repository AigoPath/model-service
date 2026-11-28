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
    from pathlib import Path

    from components import BatchFunction, RuntimeContext


class Rows(Runtime):
    """Scores an input by its mean (pixels over 255); records batch sizes and threads."""

    name = "rows"
    batches: ClassVar[list[int]] = []
    threads: ClassVar[list[int]] = []
    started: ClassVar[threading.Event] = threading.Event()
    release: ClassVar[threading.Event] = threading.Event()

    @property
    def variable_shapes(self) -> bool:
        return True

    def load(self, path: Path, context: RuntimeContext) -> BatchFunction:
        def run(batch: np.ndarray) -> np.ndarray:
            Rows.batches.append(len(batch))
            Rows.threads.append(threading.get_ident())
            Rows.started.set()
            assert Rows.release.wait(5), "the test never released the runtime"
            scale = 255 if batch.dtype == np.uint8 else 1
            return batch.reshape(len(batch), -1).mean(axis=1, dtype=np.float32) / scale

        return run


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


REGISTRY = Registry(
    {(c.kind, c.name): c for c in [*default_registry(), Rows, Echo, DropFirst]}
)

MOST = 6


@pytest.fixture(autouse=True)
def fresh_runtime() -> None:
    Rows.batches.clear()
    Rows.threads.clear()
    Rows.started.clear()
    Rows.release.set()


def declaration(**blocks: Any) -> dict[str, Any]:
    return {
        "loader": {"use": "local", "path": "unused"},
        "runtime": {"use": "rows"},
        "input": {"type": "table", "shape": [None, 3], "max_shape": [MOST, None]},
        "output": {"type": "scores", "shape": [1, 1, 1], "range": [0, 1]},
        "batching": {"max_size": 4, "wait_s": 0.05},
        "resources": {"memory_gib": 1},
    } | blocks


def host(tmp_path: Path, **blocks: Any) -> ModelHost:
    model = resolve_model("rows", declaration(**blocks), REGISTRY)
    return ModelHost(model, cache_root=tmp_path)


def table(rows: int) -> np.ndarray:
    return np.linspace(0, 1, rows * 3, dtype=np.float32).reshape(rows, 3)


def test_variable_inputs_run_one_at_a_time_in_a_thread(tmp_path: Path) -> None:
    sizes = [2, 5, 3, 6]

    async def scenario() -> list[np.ndarray]:
        served = host(tmp_path)
        return await asyncio.gather(*(served.infer(table(n)) for n in sizes))

    scores = asyncio.run(scenario())

    assert Rows.batches == [1, 1, 1, 1]
    assert threading.get_ident() not in Rows.threads
    np.testing.assert_allclose(
        [s.item() for s in scores], [table(n).mean() for n in sizes], rtol=1e-6
    )


def test_the_event_loop_and_describe_stay_free_while_the_runtime_runs(
    tmp_path: Path,
) -> None:
    Rows.release.clear()

    async def scenario() -> tuple[dict[str, Any], int]:
        served = host(tmp_path)
        pending = asyncio.create_task(served.infer(table(4)))
        while not Rows.started.is_set():
            await asyncio.sleep(0.005)
        ticks = 0
        for _ in range(5):
            await asyncio.sleep(0.005)
            ticks += 1
        described = served.describe()
        assert not pending.done()
        Rows.release.set()
        await pending
        return described, ticks

    described, ticks = asyncio.run(scenario())

    assert described["id"] == "rows"
    assert ticks == 5


def test_an_input_larger_than_the_declared_maximum_fails_the_request(
    tmp_path: Path,
) -> None:
    async def scenario() -> np.ndarray:
        served = host(tmp_path)
        await served.infer(table(MOST))
        return await served.infer(table(MOST + 1))

    with pytest.raises(
        ModelInputError, match=r"^rows takes at most 6 along axis 0, got 7"
    ):
        asyncio.run(scenario())

    assert Rows.batches == [1]


def body(values: np.ndarray) -> bytes:
    return lz4.frame.compress(values.tobytes())


async def raw(served: ModelHost, values: np.ndarray, **headers: str) -> Any:
    return await served.raw(body(values), headers)


def test_a_raw_request_sends_its_shape_in_a_header(tmp_path: Path) -> None:
    async def scenario() -> list[Any]:
        served = host(tmp_path)
        return [
            await raw(served, table(n), **{"x-input-shape": f"({n}, 3)"})
            for n in (2, 5)
        ]

    replies = asyncio.run(scenario())

    assert [json.loads(r.content) for r in replies] == pytest.approx(
        [table(2).mean(), table(5).mean()]
    )


def test_a_raw_request_with_one_size_varying_needs_no_header(tmp_path: Path) -> None:
    reply = asyncio.run(raw(host(tmp_path), table(4)))

    assert json.loads(reply.content) == pytest.approx(table(4).mean())


@pytest.mark.parametrize(
    ("rows", "shape", "message"),
    [
        (2, "(2, 4)", r"axis 1 is fixed at 3"),
        (2, "(2, 3, 1)", r"rank 3"),
        (7, "(7, 3)", r"takes at most 6 along axis 0, got 7"),
        (2, "two by three", r"x-input-shape"),
        (2, "(4, 3)", r"holds 24 bytes.*\(4, 3\)"),
    ],
)
def test_a_raw_shape_header_that_breaks_the_declaration_fails_the_request(
    tmp_path: Path, rows: int, shape: str, message: str
) -> None:
    with pytest.raises(ModelInputError, match=message):
        asyncio.run(raw(host(tmp_path), table(rows), **{"x-input-shape": shape}))


def test_an_image_input_keeps_its_channels_last_body(tmp_path: Path) -> None:
    pixels = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    served = host(
        tmp_path,
        input={
            "type": "image",
            "shape": [3, None, None],
            "max_shape": [None, 8, 8],
            "mpp": 0.5,
        },
    )

    reply = asyncio.run(raw(served, pixels, **{"x-input-shape": "(3, 4, 5)"}))

    assert json.loads(reply.content) == pytest.approx(pixels.mean() / 255)


def test_two_varying_sizes_need_the_header(tmp_path: Path) -> None:
    served = host(
        tmp_path,
        input={
            "type": "image",
            "shape": [3, None, None],
            "max_shape": [None, 8, 8],
            "mpp": 0.5,
        },
    )

    with pytest.raises(ModelInputError, match=r"x-input-shape"):
        asyncio.run(raw(served, np.zeros((4, 5, 3), np.uint8)))


def test_an_unpooled_reply_applies_what_each_post_step_says_it_leaves_out(
    tmp_path: Path,
) -> None:
    served = host(
        tmp_path,
        runtime={"use": "echo"},
        input={"type": "table", "shape": [4, 3]},
        post=[{"use": "drop_first"}],
        output={"type": "embedding", "summaries": ["global"]},
    )
    rows = table(4)

    pooled, unpooled = asyncio.run(_both(served, rows))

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
