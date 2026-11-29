"""The `input:` block of a model file: what one item given to the model is.

An input names a value type, a dtype, a shape and optionally a resolution
(`mpp`), the same four things a value declares, so any step giving that data
fits the model. Every size of the shape is a number: a model takes one fixed
shape.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, StrictInt, model_validator

from components import Value
from model_service.catalog.models.block import Block


if TYPE_CHECKING:
    from components._kinds.values import Dim


class _Input(Block):
    """What every input declares; the variants add their type and dtype default.

    Attributes:
        shape: One item's shape without the batch axis.
        mpp: Microns per pixel of the data, where it sits on a slide.
    """

    type: str
    dtype: str
    shape: tuple[Annotated[StrictInt, Field(gt=0)], ...] = Field(
        min_length=1,
        description="One item's shape without the batch axis, e.g. `[3, 512, 512]`.",
    )
    mpp: float | None = Field(
        None,
        gt=0,
        allow_inf_nan=False,
        description="Microns per pixel of the data, where it sits on a slide.",
    )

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
        if height == width and self.mpp is not None:
            return height, self.mpp
        return None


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


type Input = Annotated[ImageInput | ArrayInput, Field(discriminator="type")]
