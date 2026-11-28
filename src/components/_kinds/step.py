"""Step: maps each item's value to a new value."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from components._kinds.chained import STEPS, Chained, Contract
from components._kinds.slot import Slot


if TYPE_CHECKING:
    import numpy as np

    from components._kinds.chained import ChainVisitor
    from components._kinds.items import Items
    from components._kinds.run_context import RunContext
    from components._kinds.values import Value


class Step(Chained):
    """Transforms each item's value; it never sees the context.

    The same step can be a model's `pre:` or `post:` or a pipeline
    step; the catalog file decides where it runs. In a pipeline a step is a
    map: it keeps the number of items, so it works on one item as on many.

    Attributes:
        takes: The value it takes; its item count is ignored, the step takes
            whatever count it follows.
        gives: The value it gives, with the count it took.
    """

    kind: ClassVar[str] = "step"
    folder: ClassVar[str] = "steps"

    @abstractmethod
    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Return the value of each item after this step.

        Args:
            values: One value per item, as declared in `takes`, stacked on
                the first axis.

        Returns:
            One value per item, in order, as declared in `gives`.
        """

    def accept(self, visitor: ChainVisitor) -> None:
        """Hand this step to the visitor.

        Args:
            visitor: What walks the chain.
        """
        visitor.step(self)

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
        """Map the items of a pipeline; the default applies `__call__`.

        Args:
            items: The items, with their placements.
            run: The run's artifacts, for a step that reads them.

        Returns:
            One item per item taken, with the same keys and placements.
            A step that reads the run, or moves data on the slide, overrides it.
        """
        return items.with_values(self(items.values))

    def unreduced(self, output: np.ndarray) -> np.ndarray:
        """What an unreduced raw reply keeps of the data this step would reduce.

        A model host answers a raw request for the runtime's output before its
        `post:` steps; each step then says what it would have left out. A step
        that reduces data overrides this; the default keeps everything. The steps apply in order to one item's runtime output.

        Args:
            output: One item's unreduced data, after the hooks of the steps
                before this one.

        Returns:
            The data without what this step leaves out of its result.
        """
        return output


PRE: Slot[Step] = Slot("model", "pre", Step)
POST: Slot[Step] = Slot("model", "post", Step)
# The only steps a pipeline file takes until its loader reads splits and gathers.
MAP_STEPS: Slot[Step] = Slot("pipeline", "steps", Step)
Step.slots = (PRE, POST, MAP_STEPS, STEPS)
