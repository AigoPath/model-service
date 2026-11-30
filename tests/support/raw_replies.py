"""Raw-route replies of the model host, captured on numpy stand-in runtimes.

A case sends one tile to `ModelHost.raw` of a small model and keeps the reply
exactly: its body, media type and headers. `tests/fixtures/raw_replies/<case>/`
holds the tile (`tile.npy`), the reply body (`content.bin`) and the rest
(`reply.json`). The runtimes are plain numpy, so the numbers don't depend on
ONNX Runtime's kernels. LZ4 frames are compared byte for byte; `uv.lock` pins
the library that wrote them.

Regenerate the fixtures only for a change that should alter the raw route:
`uv run python -m tests.support.raw_replies`.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lz4.frame
import numpy as np

from components import Runtime
from model_service.catalog.models import resolve_model
from model_service.model_host.host import ModelHost
from model_service.registry import Registry, default_registry
from tests.support.paths import REPO


if TYPE_CHECKING:
    from components import BatchFunction, RuntimeContext
    from model_service.model_host.replies import RawReply


FIXTURES = REPO / "tests" / "fixtures" / "raw_replies"

TILE = 8


class Brightness(Runtime):
    """One score per tile, `(1, 1, 1)`: a sigmoid of the mean brightness."""

    name = "brightness"

    def load(self, path: Path, context: RuntimeContext) -> BatchFunction:
        def run(tiles: np.ndarray) -> np.ndarray:
            means = tiles.reshape(len(tiles), -1).mean(axis=1, dtype=np.float32) / 255
            scores = (1 / (1 + np.exp(-(8 * means - 4)))).astype(np.float32)
            return scores.reshape(len(tiles), 1, 1, 1)

        return run


class PixelBrightness(Runtime):
    """A score map per tile: each pixel's mean over the channels, over 255."""

    name = "pixel_brightness"

    def load(self, path: Path, context: RuntimeContext) -> BatchFunction:
        def run(tiles: np.ndarray) -> np.ndarray:
            means = tiles.mean(axis=1, keepdims=True, dtype=np.float32) / 255
            return means.astype(np.float32)

        return run


class RowTokens(Runtime):
    """Tokens per tile: one per image row, holding its channel means."""

    name = "row_tokens"

    def load(self, path: Path, context: RuntimeContext) -> BatchFunction:
        def run(tiles: np.ndarray) -> np.ndarray:
            return (tiles.mean(axis=3, dtype=np.float32) / 255).transpose(0, 2, 1)

        return run


REGISTRY = Registry(
    {
        (c.kind, c.name): c
        for c in [*default_registry(), Brightness, PixelBrightness, RowTokens]
    }
)


def document(runtime: str, **blocks: Any) -> dict[str, Any]:
    """A model document on a stand-in runtime.

    Args:
        runtime: The stand-in runtime's name.
        **blocks: Blocks replacing the defaults.

    Returns:
        The document.
    """
    return {
        "loader": {"use": "local", "path": "unused"},
        "runtime": {"use": runtime},
        "input": {"type": "image", "shape": [3, TILE, TILE], "mpp": 0.5},
        "output": {"type": "scores", "shape": [1, 1, 1], "range": [0, 1]},
        "batching": {"max_size": 4, "wait_s": 0.01},
        "resources": {"memory_gib": 1},
    } | blocks


@dataclass(frozen=True)
class Case:
    """One raw request to capture.

    Attributes:
        name: The fixture folder's name.
        model: The model document.
    """

    name: str
    model: dict[str, Any]


EMBEDDING = document(
    "row_tokens",
    post=[{"use": "cls_mean_pool", "registers": 2}],
    output={
        "type": "embedding",
        "summaries": ["global", "local_mean"],
        "shape": [2, 3],
    },
)

CASES = (
    Case("score", document("brightness")),
    Case(
        "score_map",
        document(
            "pixel_brightness", output={"type": "scores", "shape": [1, TILE, TILE]}
        ),
    ),
    Case("embedding", EMBEDDING),
)


def tile() -> np.ndarray:
    """The tile every case sends: seeded noise, channels first.

    The noise is drawn channels last and transposed, so the pixels are the
    ones the fixtures held when the raw route took channels-last images.

    Returns:
        uint8 `(3, TILE, TILE)`.
    """
    rng = np.random.default_rng(20261128)
    return rng.integers(0, 256, (TILE, TILE, 3), dtype=np.uint8).transpose(2, 0, 1)


def request(pixels: np.ndarray) -> tuple[bytes, dict[str, str]]:
    """The body and headers a client posts for a tile.

    Args:
        pixels: `(3, height, width)`.

    Returns:
        The LZ4-compressed pixels and their shape in `x-input-shape`.
    """
    shape = ",".join(map(str, pixels.shape))
    return lz4.frame.compress(np.ascontiguousarray(pixels)), {"x-input-shape": shape}


def reply(case: Case, pixels: np.ndarray) -> RawReply:
    """Answer a case's request with a fresh host.

    Args:
        case: The case.
        pixels: The tile, `(3, height, width)`.

    Returns:
        The host's reply.
    """
    with tempfile.TemporaryDirectory() as cache:
        model = resolve_model("m1", case.model, REGISTRY)
        host = ModelHost(model, cache_root=Path(cache))
        return asyncio.run(host.raw(*request(pixels)))


def store(case: Case) -> None:
    """Write a case's tile and reply into `FIXTURES`.

    Args:
        case: The case.
    """
    pixels = tile()
    answer = reply(case, pixels)
    folder = FIXTURES / case.name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    np.save(folder / "tile.npy", pixels)
    (folder / "content.bin").write_bytes(answer.content)
    (folder / "reply.json").write_text(
        json.dumps({"media_type": answer.media_type, "headers": answer.headers}) + "\n"
    )


def main() -> None:
    """Capture every case into `FIXTURES`."""
    for case in CASES:
        store(case)
        print(case.name, file=sys.stderr)


if __name__ == "__main__":
    main()
