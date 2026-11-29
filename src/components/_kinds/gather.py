"""Gather: turns many items into one, e.g. stitches tiles into a map."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from components._kinds.chained import STEPS, Chained


if TYPE_CHECKING:
    from components._kinds.items import Grid, Items
    from components._kinds.run_context import RunContext
    from components._kinds.values import Value


class Gather(Chained):
    """Collects the items a split cut into one item.

    The runner calls `open` once, `add` for each batch, then `close`. When the
    split keeps no tile, the runner still adds one empty batch, carrying what
    the producer adds to every batch (a model's `model_id` and
    `summary_names`), so a gather can write a header for an empty result. The
    result is a single item whose data may be a memory-mapped file; the
    runner calls `release` once the next stage has read it. A failed run calls
    `abort` instead of `close`. A pipeline ends with a gather when its
    result is many items made into one: the runner writes that item in its
    value type's format.

    Attributes:
        takes: The value it takes, many items.
        gives: The value it gives, one item.
        ordered: True if items must arrive in key order.
    """

    kind: ClassVar[str] = "gather"
    folder: ClassVar[str] = "gathers"
    ordered: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check a concrete gather takes many items and gives one.

        Raises:
            TypeError: If the declared counts say otherwise.
        """
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__ and (
            cls.takes.count != "many" or cls.gives.count != "one"
        ):
            raise TypeError(
                f"{cls.__qualname__} is a gather: `takes` must be many items and "
                '`gives` one, e.g. `Value("scores", "float32", (1, 1, 1), "one")`'
            )

    def facts(self) -> list[tuple[str, str]]:
        """What it takes and gives, and whether it needs items in key order.

        Returns:
            Label and Markdown value.
        """
        return [*super().facts(), ("Items in order", "yes" if self.ordered else "no")]

    @abstractmethod
    def open(self, grid: Grid, value: Value, run: RunContext) -> None:
        """Start collecting; called once, before any batch.

        Args:
            grid: How the split before cut the item.
            value: The value it takes with every size the catalog knows.
            run: The run's artifacts.
        """

    @abstractmethod
    def add(self, items: Items) -> None:
        """Collect one batch.

        Args:
            items: The items' data, placements and metadata.
        """

    @abstractmethod
    def close(self) -> Items:
        """Finish the result; called once, even when every batch was empty.

        Returns:
            One item, keyed by the cut item's key (`grid.parent`), whose
            placement says where it sits on the slide. The runner gives it
            the band of the cut item; a gather leaves `validity` alone.
        """

    def release(self) -> None:
        """Remove what backs the result, e.g. a temporary file.

        Called after `close` once the consumer of the result is done with it.
        """

    def abort(self) -> None:
        """Release what was collected; called instead of `close` when the run fails."""


Gather.slots = (STEPS,)
