"""Fake model handles shaped like the catalog's models, and an identity model.

Each handle answers `infer(tile)` and `describe()` as a model host's handle
does. Outputs are exact functions of the tile, so a test can compute them
again from the slide; on `positional_slide` pixels they also say where the
tile came from. The embeddings are `EMBEDDING_DIM` long, not the real 1280 or
1536, to keep fixtures small.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from model_service.catalog.pipelines import ResolvedPipeline


EMBEDDING_DIM = 8
FAKE_WEIGHTS = "/fake/weights"


def prostate_classifier_1(tile: np.ndarray) -> np.ndarray:
    """One score per tile: the red channel's mean over 255.

    Args:
        tile: uint8 `(3, 512, 512)`.

    Returns:
        float32 `(1, 1, 1)` in [0, 1].
    """
    score = tile[0].sum(dtype=np.int64) / (255 * tile[0].size)
    return np.full((1, 1, 1), score, np.float32)


def episeg_1(tile: np.ndarray) -> np.ndarray:
    """A score per pixel: its red value over 255, in float16 as the model's file says.

    Args:
        tile: uint8 `(3, 1024, 1024)`.

    Returns:
        float16 `(1, 1024, 1024)` in [0, 1].
    """
    return (tile[0].astype(np.float32) / 255).astype(np.float16)[None]


def _channel_means(tile: np.ndarray, edge: int, dim: int) -> np.ndarray:
    """The centre `edge` pixels' mean per channel over 255, cycled to `dim` values.

    Args:
        tile: uint8 `(3, size, size)`.
        edge: Edge of the centre crop in pixels.
        dim: Values to give.

    Returns:
        float64 `(dim,)`; value d is the mean of channel `d % 3`.
    """
    start = (tile.shape[1] - edge) // 2
    centre = tile[:, start : start + edge, start : start + edge]
    means = centre.reshape(3, -1).sum(axis=1, dtype=np.int64) / (255 * edge * edge)
    return means[np.arange(dim) % 3]


def virchow2(tile: np.ndarray, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Two summaries: the tile's channel means, and the centre half's.

    Args:
        tile: uint8 `(3, 224, 224)`.
        dim: Embedding length.

    Returns:
        float32 `(2, dim)`, summaries `global` and `local_mean`.
    """
    return np.stack(
        [_channel_means(tile, 224, dim), _channel_means(tile, 112, dim)]
    ).astype(np.float32)


def prov_gigapath(tile: np.ndarray, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """One summary: the centre 196 pixels' channel means plus the index.

    The real encoder crops 224 px tiles to their centre 196 px.

    Args:
        tile: uint8 `(3, 224, 224)`.
        dim: Embedding length.

    Returns:
        float32 `(dim,)`.
    """
    return (_channel_means(tile, 196, dim) + np.arange(dim)).astype(np.float32)


def identity(tile: np.ndarray) -> np.ndarray:
    """The tile itself, whatever its type and shape.

    Args:
        tile: Any array.

    Returns:
        A copy of it.
    """
    return tile.copy()


class FakeHandle:
    """A model's handle: a function of the tile, reporting what it runs.

    Attributes:
        calls: Tiles inferred so far.
    """

    def __init__(
        self,
        compute: Callable[[np.ndarray], np.ndarray],
        digest: str,
        weights_revision: str = FAKE_WEIGHTS,
    ) -> None:
        """Take the function and what `describe()` reports.

        Args:
            compute: Maps one tile to the model's output.
            digest: The declaration digest the pipeline was resolved with.
            weights_revision: The weights it reports running.
        """
        self._compute = compute
        self._digest = digest
        self._weights_revision = weights_revision
        self.calls = 0

    async def describe(self) -> dict[str, Any]:
        """Say what this handle runs.

        Returns:
            The digest, weights and execution providers.
        """
        return {
            "id": "fake",
            "digest": self._digest,
            "weights_revision": self._weights_revision,
            "execution_providers": ["CPUExecutionProvider"],
        }

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        """Infer one tile.

        Args:
            tile: What the model takes.

        Returns:
            The model's output.
        """
        self.calls += 1
        return self._compute(tile)


CATALOG_MODELS: Mapping[str, Callable[[np.ndarray], np.ndarray]] = {
    "prostate-classifier-1": prostate_classifier_1,
    "episeg-1": episeg_1,
    "virchow2": virchow2,
    "prov-gigapath": prov_gigapath,
}


def handles_for(
    resolved: ResolvedPipeline,
    models: Mapping[str, Callable[[np.ndarray], np.ndarray]] | None = None,
) -> dict[str, FakeHandle]:
    """A handle per model a resolved pipeline uses, matching its declarations.

    Args:
        resolved: The pipeline as the control plane resolved it.
        models: Function by model ID; the catalog's fakes by default.

    Returns:
        Handle by model ID, whose `describe()` passes the replica's checks.

    Raises:
        KeyError: If the pipeline uses a model without a function.
    """
    functions = CATALOG_MODELS if models is None else models
    return {
        model_id: FakeHandle(
            functions[model_id],
            digest,
            resolved.pipeline.models[model_id].loader.expected_revision()
            or FAKE_WEIGHTS,
        )
        for model_id, digest in resolved.model_digests.items()
    }
