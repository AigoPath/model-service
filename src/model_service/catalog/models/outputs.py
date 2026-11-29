"""The `output:` block of a model file: what one item the model gives is.

Each variant answers for itself: the shape of one item, how a raw output is
checked and given that shape, how it reads in the reference, and the
resolution it sits at.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, model_validator

from model_service.catalog.models.block import Block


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


class ScoresOutput(Block):
    """A score map per tile: `(channels, height, width)`.

    Attributes:
        type: `scores`.
        shape: `[channels, height, width]`; `[1, 1, 1]` is one score per tile.
        dtype: The scores' NumPy dtype.
        range: The interval every score must lie in, if declared.
    """

    type: Literal["scores"] = Field(description="`scores` or `embedding`.")
    shape: tuple[
        Annotated[int, Field(gt=0, strict=True)],
        Annotated[int, Field(gt=0, strict=True)],
        Annotated[int, Field(gt=0, strict=True)],
    ] = Field(
        description=(
            "`[channels, height, width]` of a tile's scores; `[1, 1, 1]` is one "
            "score per tile."
        ),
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
            ValueError: If range is not `[low, high]` with low <= high.
        """
        if self.range is not None and self.range[0] > self.range[1]:
            raise ValueError("range must be [low, high] with low <= high")
        return self

    @property
    def one_per_tile(self) -> bool:
        """Whether a tile gets a single score, not a map."""
        return math.prod(self.shape) == 1

    def tile_shape(self) -> tuple[int | None, ...]:
        """The shape of one tile's scores.

        Returns:
            `(channels, height, width)`.
        """
        return self.shape

    def resolution(self, mpp: float | None, taken: tuple[object, ...]) -> float | None:
        """The resolution of the scores: the input's, scaled by output over input size.

        Args:
            mpp: Microns per pixel of the input, if declared.
            taken: The input's shape.

        Returns:
            Microns per score cell, or None if the input has no resolution or
            no fixed width.
        """
        width = taken[-1]
        if mpp is None or not isinstance(width, int):
            return None
        return mpp * width / self.shape[-1]

    @property
    def summary_names(self) -> tuple[str, ...]:
        """Scores have no summaries."""
        return ()

    def scaled(
        self, scale: float, taken: tuple[int, ...], given: tuple[int, ...]
    ) -> float:
        """The placement scale of the scores, from the input's.

        Args:
            scale: Data pixels per level pixel of the input.
            taken: The shape of one item the model took.
            given: The shape of one item it gave.

        Returns:
            `scale` times output width over input width: a score map covers
            what its input covered.
        """
        return scale * given[-1] / taken[-1]

    def conform(self, output: np.ndarray) -> np.ndarray:
        """Give one tile's output the declared shape.

        Scores may come in any shape holding as many values as `shape`.

        Args:
            output: One tile's output after `post:`.

        Returns:
            The scores as `shape`.

        Raises:
            OutputMismatch: If the number of values differs.
        """
        if output.size != math.prod(self.shape):
            raise OutputMismatch(
                f"{output.shape} scores per tile, declared {self.shape}",
                "fix `output.shape`",
            )
        return output.reshape(self.shape)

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
            Type, dtype, shape and range.
        """
        shape = ", ".join(map(str, self.shape))
        limits = f", in [{self.range[0]:g}, {self.range[1]:g}]" if self.range else ""
        return f"scores, {self.dtype} ({shape}) per tile{limits}"

    def describe_reply(self) -> str:
        """What the raw-inference route replies, in words.

        Returns:
            The reply format.
        """
        if self.one_per_tile:
            return "the score as a JSON float"
        return f"LZ4-compressed {self.dtype} bytes"


class EmbeddingOutput(Block):
    """One feature vector per summary for each tile.

    Attributes:
        type: `embedding`.
        summaries: The summary names; one vector each, in this order.
        shape: One tile's shape, `[dim]` for one summary, else
            `[summaries, dim]`; the vector length may be `null`.
        dtype: The features' NumPy dtype.
    """

    type: Literal["embedding"] = Field(description="`scores` or `embedding`.")
    summaries: tuple[Annotated[str, Field(min_length=1)], ...] = Field(
        min_length=1,
        description=(
            "Summary names, one vector each, e.g. `[global, local_mean]`; with "
            "one summary a tile's output is one vector."
        ),
    )
    shape: tuple[Annotated[int, Field(gt=0, strict=True)] | None, ...] | None = Field(
        None,
        description=(
            "A tile's shape: `[dim]` for one summary, else `[summaries, dim]`; "
            "`null` for the vector length if unknown. Left out, the length is "
            "unknown."
        ),
    )
    dtype: Literal["float32"] = Field("float32", description="`float32`.")

    @model_validator(mode="after")
    def _one_vector_per_summary(self) -> EmbeddingOutput:
        """Refuse a shape that holds another number of vectors than summaries.

        Returns:
            The output.

        Raises:
            ValueError: If `shape` is not `[dim]` for one summary, or
                `[summaries, dim]` for several.
        """
        if self.shape is None:
            return self
        count = len(self.summaries)
        if len(self.shape) != (1 if count == 1 else 2) or (
            count > 1 and self.shape[0] != count
        ):
            wanted = "[dim]" if count == 1 else f"[{count}, dim]"
            raise ValueError(
                f"`shape` is {list(self.shape)}, but {count} "
                f"summaries give a tile {wanted}"
            )
        return self

    @property
    def summary_names(self) -> tuple[str, ...]:
        """The summary names, one vector each."""
        return self.summaries

    def scaled(
        self, scale: float, taken: tuple[int, ...], given: tuple[int, ...]
    ) -> float:
        """An embedding has no extent on the slide, so the scale stays.

        Args:
            scale: Data pixels per level pixel of the input.
            taken: Unused.
            given: Unused.

        Returns:
            `scale`.
        """
        return scale

    def tile_shape(self) -> tuple[int | None, ...]:
        """The shape of one tile's embedding.

        Returns:
            The declared shape; else `(?,)` for one summary, `(summaries, ?)`.
        """
        if self.shape is not None:
            return self.shape
        count = len(self.summaries)
        return (None,) if count == 1 else (count, None)

    def resolution(self, mpp: float | None, taken: tuple[object, ...]) -> None:
        """An embedding has no place on the slide.

        Args:
            mpp: Unused.
            taken: Unused.

        Returns:
            None.
        """
        return None

    def conform(self, output: np.ndarray) -> np.ndarray:
        """Check one tile's output has a vector per summary, of the declared length.

        Args:
            output: One tile's output after `post:`.

        Returns:
            The output unchanged.

        Raises:
            OutputMismatch: For another rank, number of summaries or length.
        """
        want = self.tile_shape()
        if output.ndim != len(want) or any(
            w is not None and w != got
            for w, got in zip(want, output.shape, strict=True)
        ):
            rendered = ", ".join("dim" if w is None else str(w) for w in want)
            raise OutputMismatch(
                f"{output.shape} features per tile, declared ({rendered}) for "
                f"summaries {list(self.summaries)}",
                "fix `output.summaries`, `output.shape` or the `post:` steps",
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
            Type, dtype and summaries.
        """
        return f"embedding, {self.dtype}: {', '.join(self.summaries)}"

    def describe_reply(self) -> str:
        """What the raw-inference route replies, in words.

        Returns:
            The reply format.
        """
        return "LZ4-compressed features with an `x-output-shape` header"


type Output = Annotated[ScoresOutput | EmbeddingOutput, Field(discriminator="type")]
