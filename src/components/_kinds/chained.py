"""Chained: what a pipeline's steps share.

A pipeline is one chain through which a value flows: each component takes the
value before it and gives the next. The kinds that sit in the chain are the
step (a map: one item in, one out), the split (one item to many) and the
gather (many to one). Each answers for its own item count in `link`, so the
catalog checks a chain without asking which kind is which; the runner is the
one place that sorts them, to build its stages. A chained component is itself
a pipeline step, beside the catalog's model step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self

from components._kinds.component import Component
from components._kinds.slot import Slot


if TYPE_CHECKING:
    from components._kinds.problems import Problem
    from components._kinds.tiling import TileGeometryOptions
    from components._kinds.values import Count, Value


@dataclass(frozen=True)
class Contract:
    """What a component takes and gives where it sits in a chain.

    Attributes:
        takes: The value it takes, options filled in.
        gives: The value it gives, options filled in.
    """

    takes: Value
    gives: Value


@dataclass(frozen=True)
class Spacing:
    """The square tiles a split cuts, as its options fix them at load.

    Attributes:
        tile: Tile edge in pixels.
        stride: Distance between neighbouring tiles in pixels.
    """

    tile: int
    stride: int


class Chained(Component):
    """A component in a pipeline's chain: it takes a value and gives one.

    Attributes:
        takes: The value it takes.
        gives: The value it gives.
        counts: The item counts a kind's `takes` and `gives` must declare,
            e.g. one and many for a split; None for a kind that takes the
            count it follows.
    """

    declares: ClassVar[tuple[str, ...]] = ("takes", "gives")
    takes: ClassVar[Value]
    gives: ClassVar[Value]
    counts: ClassVar[tuple[Count, Count] | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check a concrete component declares the item counts of its kind.

        Raises:
            TypeError: If `takes` or `gives` declares another count.
        """
        super().__init_subclass__(**kwargs)
        if (
            "name" in cls.__dict__
            and cls.counts is not None
            and (cls.takes.count, cls.gives.count) != cls.counts
        ):
            takes, gives = (_items(count) for count in cls.counts)
            raise TypeError(
                f"{cls.__qualname__} is a {cls.kind}: `takes` must be {takes} and "
                f"`gives` {gives}; a Value states its count, e.g. "
                '`Value(type="slide", dtype="object", count="one")`'
            )

    def link(self, incoming: Value) -> Contract:
        """What this component takes and gives after the value `incoming`.

        The default is the declared values with the options filled in, which
        is right for a component whose declaration states its item counts.
        One whose declaration depends on what it follows overrides it.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract the chain check compares with `incoming`.
        """
        return Contract(
            self.takes.resolve(self.options), self.gives.resolve(self.options)
        )

    def tile_geometry(self) -> TileGeometryOptions | None:
        """The tile geometry options, if this component cuts tiles at a model's size.

        Returns:
            The options, or None for a component that cuts no such tiles.
        """
        return None

    def with_geometry(self, values: dict[str, Any]) -> Self:
        """The component rebuilt with its tile geometry options set.

        Args:
            values: The options, `tile_size` and `mpp` filled in.

        Returns:
            A new component.
        """
        return self.from_options(values)

    def spacing(self) -> Spacing | None:
        """The tiles this component cuts, if it is a split whose options fix them.

        Returns:
            The spacing, or None for a component that cuts no grid.
        """
        return None

    def check_spacing(self, spacing: Spacing, value: Value) -> Problem | None:
        """Check, at load, that this component can gather tiles cut at `spacing`.

        Args:
            spacing: The tiles the split before it cuts.
            value: The value it takes, every size the catalog knows.

        Returns:
            What doesn't fit, or None.
        """
        return None

    def components(self) -> tuple[Self]:
        """The components a pipeline step runs in the runner's process.

        Returns:
            This component.
        """
        return (self,)

    def models(self) -> tuple[()]:
        """The models a pipeline step calls.

        Returns:
            None: a component calls no model.
        """
        return ()

    def facts(self) -> list[tuple[str, str]]:
        """The reference rows of a chained component: what it takes and gives, and its inputs.

        Returns:
            Label and Markdown value, built from the example options.
        """
        rows = [
            (name.capitalize(), f"`{getattr(self, name)}`") for name in self.declares
        ]
        if inputs := self.inputs():
            rows.append(("Inputs (example options)", _inputs(inputs)))
        return rows


STEPS: Slot[Chained] = Slot("pipeline", "steps", Chained, what="step, split or gather")


def _items(count: Count) -> str:
    """A count in words.

    Args:
        count: `one` or `many`.

    Returns:
        `one item` or `many items`.
    """
    return "one item" if count == "one" else "many items"


def _inputs(inputs: dict[str, bool]) -> str:
    """A component's inputs and whether each is required.

    Args:
        inputs: Input name to whether it is required.

    Returns:
        The inputs, comma-separated.
    """
    return ", ".join(
        f"`{name}` ({'required' if required else 'optional'})"
        for name, required in inputs.items()
    )
