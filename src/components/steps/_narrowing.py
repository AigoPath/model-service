"""The base of the steps that take the slide and give it back with a narrower band."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar

from components import Step, Value


if TYPE_CHECKING:
    import numpy as np

    from components import Items, RunContext, Validity


class SlideNarrowing(Step):
    """A step from the slide to the slide whose only work is to narrow the band.

    A subclass says where the value stays valid by implementing `narrowed`;
    the slide itself and everything else about the item carry on unchanged.
    """

    takes: ClassVar[Value] = Value("slide", "object", (), "one")
    gives: ClassVar[Value] = Value("slide", "object", (), "one")

    @abstractmethod
    def narrowed(self, band: Validity, run: RunContext) -> Validity:
        """The band after this step.

        Args:
            band: Where the slide is valid so far.
            run: The run's artifacts.

        Returns:
            `band` narrowed; never wider.
        """

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Give the slides back: narrowing changes the band, not the value.

        Args:
            values: The open slides.

        Returns:
            The same slides.
        """
        return values

    def map(self, items: Items, run: RunContext) -> Items:
        """Give the slide with the band narrowed.

        Args:
            items: The one item whose data is the open slide.
            run: The run's artifacts.

        Returns:
            The item with its band narrowed.
        """
        return items.with_validity(self.narrowed(items.validity, run))
