"""Step: maps each item's value to a new value; `MapStep`, a pipeline-only step, maps items."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

from components._kinds.chained import STEPS, Chained, Contract
from components._kinds.slot import Slot


if TYPE_CHECKING:
    import numpy as np

    from components._kinds.items import Items
    from components._kinds.problems import Problem
    from components._kinds.run_context import RunContext
    from components._kinds.values import Value


class Step(Chained):
    """Transforms each item's value.

    The same step can be a model's `pre:` or `post:` or a pipeline
    step; the catalog file decides where it runs. In a pipeline a step is a
    map: it keeps the number of items, so it works on one item as on many.
    A step that needs its items' placements or the run is a `MapStep`, which
    only a pipeline's `steps:` can name.

    Attributes:
        takes: The value it takes; its item count is ignored, the step takes
            whatever count it follows.
        gives: The value it gives, with the count it took.
        narrows: True for a step that gives items another band than it took;
            no other step may change the band.
    """

    kind: ClassVar[str] = "step"
    folder: ClassVar[str] = "steps"
    narrows: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check a concrete step can run on arrays, unless it is a `MapStep`.

        Raises:
            TypeError: If it defines no `__call__`.
        """
        super().__init_subclass__(**kwargs)
        if (
            "name" in cls.__dict__
            and cls.__call__ is Step.__call__
            and not issubclass(cls, MapStep)
        ):
            raise TypeError(
                f"{cls.__qualname__} must define `__call__(values)` on arrays; a "
                "step that needs its items' placements or the run derives from "
                "`MapStep` and defines `map(items, run)`"
            )

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Return the value of each item after this step.

        Args:
            values: One value per item, as declared in `takes`, stacked on
                the first axis.

        Returns:
            One value per item, in order, as declared in `gives`.

        Raises:
            NotImplementedError: For a step that works on items only.
        """
        raise NotImplementedError(f"{self.label} works on items, not arrays")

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
            One item per item taken, with the same keys, placements and
            band. A step that reads the run, or moves data on the slide,
            overrides it and gives the band on; only a step with `narrows`
            may change it.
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


class MapStep(Step):
    """A step that works on items and the run, so only a pipeline can use it.

    It defines `map` and no `__call__`: it moves data on the slide, reads the
    run or changes the band, which a model's `pre:` and `post:` steps, seeing
    bare arrays, cannot do. The catalog names it under `steps:` only.
    """

    @classmethod
    def hint(cls, problem: Problem) -> str | None:
        """Say why a model cannot run it.

        Args:
            problem: The failed check.

        Returns:
            Where it belongs when it was named in a model, or None.
        """
        if problem.code == "wrong_slot":
            return (
                "it works on a pipeline's items and the run, which a model's "
                "`pre:` and `post:` never see; put it in a pipeline's `steps:`"
            )
        return None

    @abstractmethod
    def map(self, items: Items, run: RunContext) -> Items:
        """Map the items of a pipeline.

        Args:
            items: The items, with their placements.
            run: The run's artifacts.

        Returns:
            One item per item taken.
        """


PRE: Slot[Step] = Slot("model", "pre", Step)
POST: Slot[Step] = Slot("model", "post", Step)
Step.slots = (PRE, POST, STEPS)
MapStep.slots = (STEPS,)
