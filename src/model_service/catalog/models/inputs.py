"""The `input:` block of a model file: what one item given to the model is.

An input names a value type, a dtype, a shape and optionally a resolution
(`mpp`), the same four things a value declares, so any step giving that data
fits the model. A shape size is a number, or `null` or a name when it varies;
a varying shape declares `max_shape`, the largest size each such axis takes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

import numpy as np
from pydantic import Field, StrictInt, model_validator

from components import Value
from model_service.catalog.models.block import Block


if TYPE_CHECKING:
    from components._kinds.values import Dim


class _Input(Block):
    """What every input declares; the variants add their type and dtype default.

    Attributes:
        shape: One item's shape without the batch axis; a size is a number,
            or `null` or a name if it varies.
        max_shape: The largest size of each varying axis; `null` for the
            fixed ones. Required exactly when a size varies.
        mpp: Microns per pixel of the data, where it sits on a slide.
    """

    type: str
    dtype: str
    shape: tuple[StrictInt | str | None, ...] = Field(
        min_length=1,
        description=(
            "One item's shape without the batch axis, e.g. `[3, 512, 512]`; "
            "`null` or a name for a size that varies."
        ),
    )
    max_shape: tuple[StrictInt | None, ...] | None = Field(
        None,
        description=(
            "The largest size of each varying axis, `null` for the fixed ones; "
            "required if `shape` has a size that varies."
        ),
    )
    mpp: float | None = Field(
        None,
        gt=0,
        allow_inf_nan=False,
        description="Microns per pixel of the data, where it sits on a slide.",
    )

    @model_validator(mode="after")
    def _bounded(self) -> _Input:
        """Require a maximum for each size that varies, and for none that doesn't.

        Returns:
            The input.

        Raises:
            ValueError: If `max_shape` is missing, or does not match `shape`.
        """
        sizes = [
            d for d in (*self.shape, *(self.max_shape or ())) if isinstance(d, int)
        ]
        if any(d <= 0 for d in sizes):
            raise ValueError("sizes are positive numbers")
        varying = [i for i, d in enumerate(self.shape) if not isinstance(d, int)]
        if self.max_shape is None:
            if varying:
                raise ValueError(
                    f"shape {list(self.shape)} varies at axes {varying}: "
                    "declare the largest size of each in `max_shape`"
                )
            return self
        if len(self.max_shape) != len(self.shape):
            raise ValueError(
                f"`max_shape` has {len(self.max_shape)} sizes, but `shape` has "
                f"{len(self.shape)}"
            )
        if not varying:
            raise ValueError("`max_shape` is for a `shape` with a size that varies")
        for axis, (size, most) in enumerate(
            zip(self.shape, self.max_shape, strict=True)
        ):
            if axis in varying and most is None:
                raise ValueError(f"`max_shape` needs a size for axis {axis}")
            if axis not in varying and most not in (None, size):
                raise ValueError(
                    f"`max_shape` says {most} for axis {axis}, which `shape` fixes "
                    f"at {size}"
                )
        return self

    @property
    def varies(self) -> bool:
        """Whether a size of the shape varies from item to item."""
        return self.max_shape is not None

    def value(self, model_id: str) -> Value:
        """The value the model takes.

        Args:
            model_id: The model, named as the origin of the sizes.

        Returns:
            The value; a model step maps, so it takes many items.
        """
        shape: tuple[Dim, ...] = self.shape
        return Value(
            self.type,
            self.dtype,
            shape,
            resolution=self.mpp,
            origin=f"model {model_id}",
        )


class ImageInput(_Input):
    """RGB pixels `(3, height, width)`, e.g. the tiles a pipeline cuts.

    Attributes:
        type: `image`.
        dtype: The pixels' NumPy dtype.
    """

    type: Literal["image"] = Field(description="The value type of the input.")
    dtype: Literal["uint8", "float32"] = Field(
        "uint8", description="The NumPy dtype of the pixels; `uint8` by default."
    )

    @model_validator(mode="after")
    def _rgb(self) -> ImageInput:
        """Refuse a shape that is not three channels of height and width.

        Returns:
            The input.

        Raises:
            ValueError: If `shape` is not `[3, height, width]`.
        """
        if len(self.shape) != 3 or self.shape[0] != 3:
            raise ValueError(
                f"an image is `[3, height, width]`, got {list(self.shape)}"
            )
        return self

    def tile_geometry(self) -> tuple[int, float] | None:
        """The tile size and resolution a tiling step could take from the model.

        Returns:
            `(edge, mpp)` for a square tile of fixed size at a known
            resolution, else None.
        """
        _, height, width = self.shape
        if isinstance(height, int) and height == width and self.mpp is not None:
            return height, self.mpp
        return None

    def from_body(self, data: bytes) -> np.ndarray:
        """Read a raw-inference body: channels last, as clients send tiles.

        Args:
            data: The decompressed body, `(height, width, 3)`.

        Returns:
            The pixels as `shape`, channels first.
        """
        _, height, width = self.shape
        sizes = [d if isinstance(d, int) else -1 for d in (height, width)]
        pixels = np.frombuffer(data, dtype=self.dtype).reshape(*sizes, 3)
        return pixels.transpose(2, 0, 1)


class ArrayInput(_Input):
    """A score map, an embedding or a table, taken as one array.

    Attributes:
        type: `scores`, `embedding` or `table`.
        dtype: The NumPy dtype of the data.
    """

    type: Literal["scores", "embedding", "table"] = Field(
        description="The value type of the input."
    )
    dtype: Literal["float16", "float32"] = Field(
        "float32", description="The NumPy dtype of the data; `float32` by default."
    )

    def tile_geometry(self) -> None:
        """No tile geometry: only an image is cut from a slide.

        Returns:
            None.
        """
        return None

    def from_body(self, data: bytes) -> np.ndarray:
        """Read a raw-inference body: the array's bytes in its dtype and shape.

        Args:
            data: The decompressed body.

        Returns:
            The array, one varying size inferred.
        """
        shape = [d if isinstance(d, int) else -1 for d in self.shape]
        return np.frombuffer(data, dtype=self.dtype).reshape(shape)


type Input = Annotated[ImageInput | ArrayInput, Field(discriminator="type")]
