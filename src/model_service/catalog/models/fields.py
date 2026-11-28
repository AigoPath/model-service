"""The plain (non-component) blocks of a model file."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, model_validator


if TYPE_CHECKING:
    import numpy as np


class OutputMismatch(ValueError):
    """One tile's output that breaks its `output:` block.

    Attributes:
        returned: What the output was, e.g. `(4,) scores per tile, …`.
        hint: Which key of the model file to fix.
    """

    def __init__(self, returned: str, hint: str) -> None:
        """Hold what was returned and how to fix it.

        Args:
            returned: What the output was.
            hint: Which key of the model file to fix.
        """
        super().__init__(f"returned {returned}. Hint: {hint}")
        self.returned = returned
        self.hint = hint


class Block(BaseModel):
    """A block of a model file: unknown keys, NaN and infinity are errors."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class TileInput(Block):
    """A model that takes RGB uint8 tiles, `(3, tile_size, tile_size)` per tile.

    Attributes:
        tile_size: Tile edge in pixels.
        mpp: Microns per pixel the model was trained at.
    """

    tile_size: int = Field(gt=0, description="Tile edge in pixels.", strict=True)
    mpp: float = Field(
        gt=0, allow_inf_nan=False, description="Microns per pixel of the tiles."
    )

    @property
    def takes_from(self) -> None:
        """No model: tiles come from the source."""
        return None


class ModelInput(Block):
    """A head: a model that takes exactly the value another model gives.

    Attributes:
        model: The model whose output it takes, by ID.
    """

    model: str = Field(
        min_length=1, description="The model whose output it takes, by ID."
    )

    @property
    def takes_from(self) -> str:
        """The model that must give the value right before it in a pipeline."""
        return self.model


def _input_kind(value: Any) -> str:
    """Tell a head's input from a tile input by its `model` key.

    Args:
        value: The `input:` value.

    Returns:
        `model` or `tile`.
    """
    return "model" if isinstance(value, dict) and "model" in value else "tile"


type Input = Annotated[
    Annotated[TileInput, Tag("tile")] | Annotated[ModelInput, Tag("model")],
    Discriminator(_input_kind),
]


class ScoresOutput(Block):
    """A score map per tile: `(channels, size, size)`.

    Attributes:
        kind: `scores`.
        channels: Score channels.
        size: Edge of the score map; 1 for one score per tile.
        dtype: The scores' NumPy dtype.
        range: The interval every score must lie in, if declared.
    """

    kind: Literal["scores"] = Field(description="`scores` or `embedding`.")
    channels: int = Field(1, gt=0, description="Score channels.", strict=True)
    size: int = Field(
        1,
        gt=0,
        description="Edge of the score map; 1 for one score per tile.",
        strict=True,
    )
    dtype: Literal["float32", "float16"] = Field(
        "float32", description="The scores' dtype: `float32` or `float16`."
    )
    range: tuple[float, float] | None = Field(
        None,
        description=(
            "`[low, high]` every score must lie in, e.g. `[0, 1]` for "
            "probabilities; a model returning logits then fails on its first batch."
        ),
    )

    @model_validator(mode="after")
    def _ordered_range(self) -> ScoresOutput:
        """Refuse a range whose low end is above its high end.

        Returns:
            The output.

        Raises:
            ValueError: If `range` is not `[low, high]` with low <= high.
        """
        if self.range is not None and self.range[0] > self.range[1]:
            raise ValueError("range must be [low, high] with low <= high")
        return self

    def tile_shape(self) -> tuple[int | None, ...]:
        """The shape of one tile's scores.

        Returns:
            `(channels, size, size)`.
        """
        return (self.channels, self.size, self.size)

    def conform(self, output: np.ndarray) -> np.ndarray:
        """Give one tile's output the declared shape.

        Scores may come in any shape holding `channels x size x size` values.

        Args:
            output: One tile's output after `post:`.

        Returns:
            The scores as `(channels, size, size)`.

        Raises:
            OutputMismatch: If the number of values differs.
        """
        shape = (self.channels, self.size, self.size)
        if output.size != math.prod(shape):
            raise OutputMismatch(
                f"{output.shape} scores per tile, declared {shape}",
                "fix `output.channels` and `output.size`",
            )
        return output.reshape(shape)

    def check_values(self, output: np.ndarray) -> None:
        """Refuse a score outside the declared `range`.

        Args:
            output: One tile's finite scores.

        Raises:
            OutputMismatch: For a score outside the range.
        """
        if self.range is None:
            return
        low, high = self.range
        if output.min() < low or output.max() > high:
            value = output.min() if output.min() < low else output.max()
            raise OutputMismatch(
                f"{value}, outside the declared range [{low}, {high}]",
                "a graph that returns logits needs a sigmoid or softmax; "
                "otherwise fix `output.range`",
            )

    def describe(self) -> str:
        """The output in words, for the reference docs.

        Returns:
            Kind, dtype, shape and range.
        """
        shape = ", ".join(map(str, self.tile_shape()))
        limits = f", in [{self.range[0]:g}, {self.range[1]:g}]" if self.range else ""
        return f"scores, {self.dtype} ({shape}) per tile{limits}"


class EmbeddingOutput(Block):
    """One feature vector per summary for each tile.

    Attributes:
        kind: `embedding`.
        summaries: The summary names; one vector each, in this order.
        dtype: The features' NumPy dtype.
    """

    kind: Literal["embedding"] = Field(description="`scores` or `embedding`.")
    summaries: tuple[Annotated[str, Field(min_length=1)], ...] = Field(
        min_length=1,
        description=(
            "Summary names, one vector each, e.g. `[global, local_mean]`; with "
            "one summary a tile's output is one vector."
        ),
    )
    dtype: Literal["float32"] = Field("float32", description="`float32`.")

    def tile_shape(self) -> tuple[int | None, ...]:
        """The shape of one tile's embedding; the vector length is not declared.

        Returns:
            `(?,)` for one summary, else `(summaries, ?)`.
        """
        count = len(self.summaries)
        return (None,) if count == 1 else (count, None)

    def conform(self, output: np.ndarray) -> np.ndarray:
        """Check one tile's output has a vector per summary.

        Args:
            output: One tile's output after `post:`.

        Returns:
            The output unchanged.

        Raises:
            OutputMismatch: For another rank or number of summaries.
        """
        want = self.tile_shape()
        if output.ndim != len(want) or (len(want) == 2 and output.shape[0] != want[0]):
            rendered = "(dim,)" if len(want) == 1 else f"({want[0]}, dim)"
            raise OutputMismatch(
                f"{output.shape} features per tile, declared {rendered} for "
                f"summaries {list(self.summaries)}",
                "fix `output.summaries` or the `post:` steps",
            )
        return output

    def check_values(self, output: np.ndarray) -> None:
        """Accept any finite features: an embedding declares no range.

        Args:
            output: One tile's finite features.
        """

    def describe(self) -> str:
        """The output in words, for the reference docs.

        Returns:
            Kind, dtype and summaries.
        """
        return f"embedding, {self.dtype}: {', '.join(self.summaries)}"


type Output = Annotated[ScoresOutput | EmbeddingOutput, Field(discriminator="kind")]


class Batching(Block):
    """How requests are batched for the runtime.

    Attributes:
        max_size: The largest batch.
        wait_s: How long a batch waits to fill.
    """

    max_size: int = Field(
        gt=0, description="The largest batch the runtime gets.", strict=True
    )
    wait_s: float = Field(ge=0, description="Seconds a batch waits to fill up.")


class Resources(Block):
    """What one replica reserves.

    Attributes:
        gpus: GPUs (fractions share one).
        cpus: CPUs.
        memory_gib: Memory in GiB.
    """

    gpus: float = Field(0, ge=0, description="GPUs per replica; 0.5 shares one.")
    cpus: float = Field(1, gt=0, description="CPUs per replica.")
    memory_gib: float = Field(gt=0, description="Memory per replica in GiB.")


class Serving(Block):
    """Scaling and queue limits; left out, they follow from `batching.max_size`.

    Attributes:
        min_replicas: Replicas kept when idle.
        max_replicas: Most replicas.
        target_ongoing_requests: Requests per replica the autoscaler aims at.
        max_ongoing_requests: Requests one replica takes at once.
        max_queued_requests: Requests queued before callers are refused.
        downscale_delay_s: Idle seconds before the autoscaler removes a replica.
        max_concurrent_runs: Scheduled pipeline runs using the model at once.
    """

    min_replicas: int = Field(
        0, ge=0, description="Replicas kept when idle.", strict=True
    )
    max_replicas: int = Field(4, ge=1, description="The most replicas.", strict=True)
    target_ongoing_requests: int | None = Field(
        None,
        gt=0,
        description="Requests per replica the autoscaler aims at; half a batch.",
        strict=True,
    )
    max_ongoing_requests: int | None = Field(
        None,
        gt=0,
        description="Requests one replica takes at once; two batches.",
        strict=True,
    )
    max_queued_requests: int | None = Field(
        None,
        gt=0,
        description="Requests queued before callers are refused; sixteen batches.",
        strict=True,
    )
    downscale_delay_s: float | None = Field(
        None,
        ge=0,
        description=(
            "Seconds of low load before the autoscaler removes a replica; Ray "
            "Serve's default (600) when left out."
        ),
    )
    max_concurrent_runs: int | None = Field(
        None,
        gt=0,
        description=(
            "Scheduled pipeline runs using this model at once; the control plane's "
            "PER_MODEL_LIMIT when left out."
        ),
        strict=True,
    )

    @model_validator(mode="after")
    def _replicas_in_order(self) -> Serving:
        """Refuse more replicas kept idle than allowed at all.

        Returns:
            The serving block.

        Raises:
            ValueError: If `min_replicas` is above `max_replicas`.
        """
        if self.min_replicas > self.max_replicas:
            raise ValueError(
                f"min_replicas ({self.min_replicas}) must not exceed "
                f"max_replicas ({self.max_replicas})"
            )
        return self


class Fields(Block):
    """Every top-level key of a model file.

    The component keys are resolved through the registry; here they are only
    listed so a misspelt key names every key that fits.

    Attributes:
        loader: The loader that fetches the weights.
        runtime: The runtime.
        pre: Steps before the runtime, per tile.
        post: Steps after the runtime, per tile.
        input: What the model takes: tiles, or another model's output.
        output: What the model returns.
        batching: How requests are batched.
        resources: What a replica reserves.
        serving: Scaling and queue limits.
    """

    loader: Any = Field(description="A loader: `{use: mlflow, uri: …}`.")
    runtime: Any = Field(description="A runtime: `{use: onnx, …}`.")
    pre: Any = Field(None, description="Steps run on each tile before the runtime.")
    post: Any = Field(None, description="Steps run on each output after the runtime.")
    input: Input = Field(
        description=(
            "`{tile_size: …, mpp: …}` for tiles, or `{model: <id>}` for a head "
            "that takes another model's output."
        )
    )
    output: Output = Field(
        description="`{kind: scores, …}` or `{kind: embedding, summaries: […]}`."
    )
    batching: Batching = Field(description="`{max_size: …, wait_s: …}`.")
    resources: Resources = Field(description="`{gpus: …, cpus: …, memory_gib: …}`.")
    serving: Serving = Field(
        default_factory=Serving, description="Scaling and queue limits."
    )
