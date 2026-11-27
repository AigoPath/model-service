"""Model steps at run time: a model's handle per tile, with failure codes.

`RayModel` is the handle on the cluster: the model's Serve
application, called through `infer` and `describe`.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from model_service.catalog.models import EmbeddingOutput, ModelInput
from model_service.contracts.failures import FailureCode, RunFailure
from model_service.model_host.guards import ModelOutputError, check_output


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from components import Batch
    from model_service.catalog.models import Model
    from model_service.catalog.pipelines import ModelStep


class ModelHandle(Protocol):
    """A model as the runner calls it: the host's `infer(tile)`."""

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        """Infer one tile.

        Args:
            tile: uint8 `(3, tile_size, tile_size)`.

        Returns:
            The tile's scores or embedding.
        """
        ...


class DescribedModel(ModelHandle, Protocol):
    """A model's handle that also says what it runs: the host's `describe()`."""

    async def describe(self) -> dict[str, Any]:
        """Report what the replica runs.

        Returns:
            At least `digest` (the declaration digest), `weights_revision` and
            `execution_providers`, which the run's result records.
        """
        ...


class RayModel:
    """A model's Ray Serve application handle, as the runner calls it."""

    def __init__(self, model_id: str) -> None:
        """Look up the application named after the model.

        Args:
            model_id: The model ID, also its application's name.
        """
        from ray import serve

        self._handle = serve.get_app_handle(model_id)

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        """Infer one tile on the model.

        Args:
            tile: uint8 `(3, tile_size, tile_size)`.

        Returns:
            The tile's output.
        """
        return cast("np.ndarray", await self._handle.infer.remote(tile))

    async def describe(self) -> dict[str, Any]:
        """Ask the model what it runs.

        Returns:
            Its `describe()` reply.
        """
        return cast("dict[str, Any]", await self._handle.describe.remote())


def model_inputs(
    step: ModelStep, models: Mapping[str, Model]
) -> Callable[[Batch], np.ndarray]:
    """What a model step sends per row: the tile, or a head's encoder views.

    Args:
        step: The model step.
        models: The pipeline's models, by ID; a head's encoder among them.

    Returns:
        A function giving one input per row of a batch: the tiles, or for a
        head its encoder's views, flattened in the head's order as float32.
    """
    given = step.model.input
    if not isinstance(given, ModelInput):
        return lambda batch: batch["tile"]
    encoder = models[given.model].output
    assert isinstance(encoder, EmbeddingOutput), "the catalog checks a head's encoder"
    picked = [encoder.summaries.index(view) for view in given.views]
    single = len(encoder.summaries) == 1

    def views(batch: Batch) -> np.ndarray:
        """The encoder's views of each row, flattened in the head's order.

        Args:
            batch: Rows with the encoder's column.

        Returns:
            float32 `(rows, features)`.
        """
        features = batch[given.model]
        rows = len(features)
        chosen = features[:, None] if single else features[:, picked]
        return np.ascontiguousarray(chosen.reshape(rows, -1), dtype=np.float32)

    return views


def model_call(
    step: ModelStep, handle: ModelHandle, models: Mapping[str, Model]
) -> Callable[[Batch], Awaitable[Batch]]:
    """Turn a model step and its model's handle into a batch function.

    Each tile is its own call, so the model batches tiles across runs.

    Args:
        step: The model step.
        handle: The model's handle.
        models: The pipeline's models, by ID, for a head's encoder.

    Returns:
        A function adding the step's column (`scores` or `features`, float32,
        in the declared shape) to a batch with `tile`.

    Raises:
        RunFailure: From the returned function: `model_failed` (retryable)
            when a call fails, `invalid_model_output` (not retryable) when an
            output breaks the model's `output:` declaration.
    """
    model = step.model
    inputs = model_inputs(step, models)

    def invalid() -> RunFailure:
        """The failure of an output that breaks the model's declaration.

        Returns:
            `invalid_model_output`, not retryable.
        """
        return RunFailure(
            code=FailureCode.INVALID_MODEL_OUTPUT,
            safe_message=f"model {model.id!r} returned an invalid output",
            retryable=False,
        )

    async def infer(tile: np.ndarray) -> np.ndarray:
        """Infer one tile and check the output against the declaration.

        Args:
            tile: uint8 `(3, tile_size, tile_size)`.

        Returns:
            The checked output.

        Raises:
            RunFailure: `model_failed` (retryable) when the call fails,
                `invalid_model_output` when the output breaks the declaration.
        """
        try:
            output = await handle.infer(tile)
        except ModelOutputError as error:
            raise invalid() from error
        except Exception as error:
            raise RunFailure(
                code=FailureCode.MODEL_FAILED,
                safe_message=f"model {model.id!r} request failed",
                retryable=True,
            ) from error
        try:
            return check_output(model, np.asarray(output))
        except ModelOutputError as error:
            raise invalid() from error

    async def call(batch: Batch) -> Batch:
        """Infer every tile of a batch, one call each, and add the step's column.

        Args:
            batch: Rows with `tile`.

        Returns:
            The batch with the step's column, float32.
        """
        tiles = inputs(batch)
        # A single tile skips gather, so its call is awaited directly.
        if len(tiles) == 1:
            outputs = [await infer(tiles[0])]
        else:
            outputs = list(await asyncio.gather(*(infer(t) for t in tiles)))
        return batch | {step.column: np.stack(outputs).astype(np.float32, copy=False)}

    return call
