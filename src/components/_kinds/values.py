"""The value a pipeline passes from step to step, and the batch carrying it.

One value flows through a pipeline: the source gives it, each step takes it
and gives the next, the sinks take the last. A component declares what it
takes and gives as a `Value`: a dtype, a shape without the batch axis, and a
granularity (`tile`: one per tile; `slide`: one per slide). A dimension is a
fixed size, `None` for any size, or a name: the name of one of the
component's options, filled in from its value, or else a name bound to the
size of the value taken, so `takes: float32[3,h,w]` and `gives: uint8[3,h,w]`
keep the height and width.

Beside the value rides the context the source adds per tile, e.g. its
position; steps never see it, sinks use it to place values.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal


if TYPE_CHECKING:
    import numpy as np
    from pydantic import BaseModel


type Dim = int | str | None
type Granularity = Literal["tile", "slide"]


@dataclass(frozen=True)
class Value:
    """A value's dtype, shape and granularity.

    Attributes:
        dtype: The NumPy dtype name, e.g. `uint8` or `float32`.
        shape: The dimensions without the batch axis; `None` means any rank.
            In what a step gives, `None` means the shape it took.
        granularity: `tile` for one value per tile, `slide` for one per slide.
        origin: Where resolved dimensions came from, for error messages.
    """

    dtype: str
    shape: tuple[Dim, ...] | None = ()
    granularity: Granularity = "tile"
    origin: str = field(default="", compare=False)

    def __str__(self) -> str:
        """Render as `dtype[d0,d1,...]`, `?` for unknown dimensions, ` per slide` if so."""
        if self.shape is None:
            text = f"{self.dtype}[...]"
        elif self.shape:
            dims = ",".join("?" if d is None else str(d) for d in self.shape)
            text = f"{self.dtype}[{dims}]"
        else:
            text = self.dtype
        return text + (" per slide" if self.granularity == "slide" else "")

    def fits(self, other: Value) -> bool:
        """Whether a value declared as `other` satisfies this declaration.

        Args:
            other: The value on offer.

        Returns:
            True when granularities, dtypes and ranks match and every dimension
            that is a number on both sides is equal.
        """
        if self.granularity != other.granularity or self.dtype != other.dtype:
            return False
        if self.shape is None or other.shape is None:
            return True
        return len(self.shape) == len(other.shape) and all(
            a == b or not (isinstance(a, int) and isinstance(b, int))
            for a, b in zip(self.shape, other.shape, strict=True)
        )

    def resolve(self, options: BaseModel) -> Value:
        """Fill in the dimensions named after options.

        Args:
            options: The component's validated options.

        Returns:
            The value with each option-named dimension replaced by its value
            (`None` while the option is unset).
        """
        if self.shape is None:
            return self
        dims: list[Dim] = []
        origins: list[str] = []
        for dim in self.shape:
            if isinstance(dim, str) and dim in type(options).model_fields:
                size = getattr(options, dim)
                if size is not None:
                    origins.append(f"{dim}: {size}")
                dim = size
            dims.append(dim)
        return replace(
            self, shape=tuple(dims), origin=", ".join(dict.fromkeys(origins))
        )

    def given(self, takes: Value, value: Value) -> Value:
        """What a step declaring `takes` and this `gives` gives for `value`.

        Named dimensions take the size `value` has where `takes` names them;
        a `gives` of any rank keeps `value`'s shape.

        Args:
            takes: The step's resolved `takes`, which `value` fits.
            value: The value the step takes.

        Returns:
            The value the step gives, with every size it can know.
        """
        if self.shape is None:
            return replace(self, shape=value.shape, origin=value.origin)
        bound: dict[str, Dim] = {}
        if takes.shape is not None and value.shape is not None:
            bound = {
                name: size
                for name, size in zip(takes.shape, value.shape, strict=True)
                if isinstance(name, str)
            }
        dims = tuple(bound.get(d) if isinstance(d, str) else d for d in self.shape)
        origin = value.origin if bound else self.origin
        return replace(self, shape=dims, origin=origin)


@dataclass(frozen=True, eq=False)
class Batch:
    """Some tiles' values and their context.

    Attributes:
        values: The value of each item, stacked: `(items, *shape)`.
        context: Per-item fields the source adds (e.g. `tile_x`, `tile_y`),
            each `(items,)`.
    """

    values: np.ndarray
    context: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        """The number of items."""
        return len(self.values)

    def with_values(self, values: np.ndarray) -> Batch:
        """The same items with new values, as a step gives them.

        Args:
            values: One value per item.

        Returns:
            A batch with `values` and this batch's context.
        """
        return replace(self, values=values)
