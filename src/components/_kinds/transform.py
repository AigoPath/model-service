"""ItemTransform: maps items in a pipeline; `Transform`, an item transform on bare arrays."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from components._kinds.chained import STEPS, Chained, Contract
from components._kinds.slot import Slot


if TYPE_CHECKING:
    import numpy as np

    from components._kinds.items import Items
    from components._kinds.run_context import RunContext
    from components._kinds.values import Value


class ItemTransform(Chained):
    """Maps a pipeline's items: one item in, one item out.

    It sees the items (keys, placements, band) and the run, so it can move
    data on the slide, read the run's inputs or change the band; only a
    pipeline's `steps:` can name it. Its `takes` and `gives` state their item
    counts. A transform that needs only the values is a `Transform`, which a
    model's `pre:` and `post:` can name too.
    """

    kind: ClassVar[str] = "transform"
    folder: ClassVar[str] = "transforms"

    @abstractmethod
    def map(self, items: Items, run: RunContext) -> Items:
        """Map the items of a pipeline.

        Args:
            items: The items, with their placements.
            run: The run's artifacts.

        Returns:
            One item per item taken, with the same keys. One that does not
            give the slide gives on the band it took; only one that gives
            the slide may change it.
        """


class Transform(ItemTransform):
    """Transforms each item's value, seeing only the values.

    The same transform can be in a model's `pre:` or `post:` or a step of a
    pipeline; the catalog file decides where it runs. It keeps the number of
    items, so it works on one item as on many.

    Attributes:
        takes: The value it takes; its item count is ignored, the transform
            takes whatever count it follows.
        gives: The value it gives, with the count it took.
    """

    @abstractmethod
    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Return the value of each item after this transform.

        Args:
            values: One value per item, as declared in `takes`, stacked on
                the first axis.

        Returns:
            One value per item, in order, as declared in `gives`.
        """

    def link(self, incoming: Value) -> Contract:
        """The declared values with the item count of `incoming`.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            A contract whose takes and gives have `incoming`'s count.
        """
        contract = super().link(incoming)
        return replace(
            contract,
            takes=replace(contract.takes, count=incoming.count),
            gives=replace(contract.gives, count=incoming.count),
        )

    def map(self, items: Items, run: RunContext) -> Items:
        """Apply `__call__` to the items' values.

        Args:
            items: The items, with their placements.
            run: Unused.

        Returns:
            The items with their new values; keys, placements and band kept.
        """
        return items.with_values(self(items.values))


PRE: Slot[Transform] = Slot("model", "pre", Transform)
POST: Slot[Transform] = Slot("model", "post", Transform)
ItemTransform.slots = (STEPS,)
Transform.slots = (PRE, POST, STEPS)
