"""The value a pipeline passes from step to step, and the batch carrying it.

One value flows through a pipeline: the source gives it, each step takes it
and gives the next, the sinks take the last. A component declares what it
takes and gives as a `Value`: a value type (`image`, `scores`, `embedding`,
...), a dtype, a shape without the batch axis, a count (`one` item or `many`)
and optionally a resolution. A dimension is a fixed size, `None` for any
size, or a name: the name of one of the component's options, filled in from
its value, or else a name bound to the size of the value taken, so
`takes: float32[3,h,w]` and `gives: uint8[3,h,w]` keep the height and width.

The type is the name of a value type, which the `model_service.value_types`
package declares; this module only carries the name, because `components`
must not import `model_service`.

Beside the value rides the context the source adds per tile, e.g. its
position; steps never see it, sinks use it to place values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal


if TYPE_CHECKING:
    import numpy as np
    from pydantic import BaseModel


type Dim = int | str | None
type Count = Literal["one", "many"]


@dataclass(frozen=True)
class Value:
    """A value's type, dtype, shape, count and resolution.

    Attributes:
        type: The name of the value type, e.g. `image`. `None` means any
            type; in what a step gives, it means the type the step took.
        dtype: The NumPy dtype name, e.g. `uint8` or `float32`.
        shape: The dimensions without the batch axis; `None` means any rank.
            In what a step gives, `None` means the shape it took.
        count: `one` if the value is a single item, `many` for a set of them.
        resolution: Microns per pixel of the data, where it sits on a slide;
            `None` means not known. In what a step gives, `None` means the
            resolution it took.
        origin: Where resolved dimensions came from, for error messages.
    """

    type: str | None
    dtype: str
    shape: tuple[Dim, ...] | None = ()
    count: Count = "many"
    resolution: float | None = None
    origin: str = field(default="", compare=False)

    def __str__(self) -> str:
        """Render as `type dtype[d0,d1,...]`, with the count and resolution if known.

        Unknown dimensions show as `?`, any rank as `...`; the type is left
        out when any is accepted, the count when it is `many`.
        """
        if self.shape is None:
            text = f"{self.dtype}[...]"
        elif self.shape:
            dims = ",".join("?" if d is None else str(d) for d in self.shape)
            text = f"{self.dtype}[{dims}]"
        else:
            text = self.dtype
        if self.type is not None:
            text = f"{self.type} {text}"
        if self.count == "one":
            text += " (one item)"
        if self.resolution is not None:
            text += f" at {self.resolution:g} mpp"
        return text

    def fits(self, other: Value) -> bool:
        """Whether a value declared as `other` satisfies this declaration.

        Args:
            other: The value on offer.

        Returns:
            True when counts and dtypes are equal, the types and resolutions
            are equal where both are known, and ranks match with every
            dimension that is a number on both sides equal.
        """
        if self.count != other.count or self.dtype != other.dtype:
            return False
        if self.type is not None and other.type not in (None, self.type):
            return False
        if (
            self.resolution is not None
            and other.resolution is not None
            and not math.isclose(self.resolution, other.resolution, rel_tol=1e-6)
        ):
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
        a `gives` of any rank keeps `value`'s shape, one without a type its
        type and one without a resolution its resolution.

        Args:
            takes: The step's resolved `takes`, which `value` fits.
            value: The value the step takes.

        Returns:
            The value the step gives, with every size it can know.
        """
        carried = replace(
            self,
            type=self.type if self.type is not None else value.type,
            resolution=(
                self.resolution if self.resolution is not None else value.resolution
            ),
        )
        if self.shape is None:
            return replace(carried, shape=value.shape, origin=value.origin)
        bound: dict[str, Dim] = {}
        if takes.shape is not None and value.shape is not None:
            bound = {
                name: size
                for name, size in zip(takes.shape, value.shape, strict=True)
                if isinstance(name, str)
            }
        dims = tuple(bound.get(d) if isinstance(d, str) else d for d in self.shape)
        origin = value.origin if bound else self.origin
        return replace(carried, shape=dims, origin=origin)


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
