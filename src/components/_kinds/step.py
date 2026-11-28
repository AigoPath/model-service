"""Step: maps each item's value to a new value."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from components._kinds.component import Component
from components._kinds.slots import POST, PRE, STEPS


if TYPE_CHECKING:
    import numpy as np

    from components._kinds.slots import Slot
    from components._kinds.values import Value


class Step(Component):
    """Transforms each item's value; it never sees the context.

    The same step can be a model's `pre:` or `post:` or a pipeline
    step; the catalog file decides where it runs.

    Attributes:
        takes: The value it takes.
        gives: The value it gives.
    """

    kind: ClassVar[str] = "step"
    folder: ClassVar[str] = "steps"
    slots: ClassVar[tuple[Slot[Any], ...]] = (PRE, POST, STEPS)
    declares: ClassVar[tuple[str, ...]] = ("takes", "gives")
    takes: ClassVar[Value]
    gives: ClassVar[Value]

    @abstractmethod
    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Return the value of each item after this step.

        Args:
            values: One value per item, as declared in `takes`, stacked on
                the first axis.

        Returns:
            One value per item, in order, as declared in `gives`.
        """
