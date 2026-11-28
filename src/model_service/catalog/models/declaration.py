"""A resolved model: what it takes and gives, and the digest of what it computes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

from components import Value
from model_service.catalog.models.fields import ScoresOutput


if TYPE_CHECKING:
    from components import Loader, Runtime, Step
    from model_service.catalog.models.fields import (
        Batching,
        Input,
        Output,
        Resources,
        Serving,
    )


@dataclass(frozen=True)
class Model:
    """One model file, resolved: components built, blocks validated.

    Attributes:
        id: The model ID, the file name; also the Serve application's name.
        loader: The loader that fetches the weights.
        runtime: The runtime.
        pre: Steps run on each tile before the runtime.
        post: Steps run on each output after the runtime.
        input: What the model takes: tiles, or another model's output.
        takes: The value it takes, resolved from `input`: uint8
            `[3,tile_size,tile_size]` tiles, or what the model it reads gives.
        output: What the model returns.
        batching: How requests are batched.
        resources: What a replica reserves.
        serving: Scaling and queue limits.
        declaration: The file after the environment's patch, as the chart
            hands it to the host and a pipeline run records it.
    """

    id: str
    loader: Loader
    runtime: Runtime
    pre: tuple[Step, ...]
    post: tuple[Step, ...]
    input: Input
    takes: Value
    output: Output
    batching: Batching
    resources: Resources
    serving: Serving
    declaration: dict[str, Any] = field(compare=False, repr=False)

    @property
    def gives(self) -> Value:
        """The value a model step gives in a pipeline."""
        return gives(self.id, self.output)

    @cached_property
    def digest(self) -> str:
        """A SHA-256 of everything that decides what the model computes.

        It covers the weights (whose options pin the revision), the runtime,
        `pre`, `post`, `input`, `output` and `batching.max_size`, which shapes
        a TensorRT profile. `resources`, `serving` and `batching.wait_s` only
        change how the model is scheduled, so they leave it alone. Defaults
        count as written, so spelling one out keeps the digest.

        The pipeline runner compares it with the running model's
        `describe()`, and the runtime cache directory is named after it.

        Returns:
            The hex digest.
        """
        canonical = {
            "loader": self.loader.spelled_out(),
            "runtime": self.runtime.spelled_out(),
            "pre": [step.spelled_out() for step in self.pre],
            "post": [step.spelled_out() for step in self.post],
            "input": self.input.model_dump(mode="json"),
            "output": self.output.model_dump(mode="json"),
            "batching": {"max_size": self.batching.max_size},
        }
        text = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


def gives(model_id: str, output: Output) -> Value:
    """The value a model step gives: its output as float32, which the runner casts to.

    Args:
        model_id: The model.
        output: Its `output:` block.

    Returns:
        The value; a head over the model takes exactly this.
    """
    return declared(model_id, output, "float32")


def declared(model_id: str, output: Output, dtype: str | None = None) -> Value:
    """The value an `output:` block declares for each tile.

    Args:
        model_id: The model, named as the value's origin.
        output: The block.
        dtype: The dtype to give it; the block's own by default.

    Returns:
        Scores as `[channels,size,size]`; an embedding as `[?]` for one
        summary, else `[summaries,?]`.
    """
    if isinstance(output, ScoresOutput):
        shape: tuple[int | None, ...] = (output.channels, output.size, output.size)
    else:
        count = len(output.summaries)
        shape = (None,) if count == 1 else (count, None)
    return Value(dtype or output.dtype, shape, origin=f"model {model_id}")
