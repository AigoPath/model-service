"""Split: turns one item into many, e.g. cuts a slide into tiles."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from components._kinds.chained import STEPS, Chained


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager

    from components._kinds.chained import ChainVisitor
    from components._kinds.items import Grid, Items, Key
    from components._kinds.run_context import RunContext
    from components._kinds.values import Value


@dataclass
class Cut:
    """An open split: the positions of one item's pieces and how to read them.

    Attributes:
        grid: How the item was cut, which the gather or output after reads.
        keys: One key per position, in run order; keys of positions that
            `load` drops still count toward progress.
        load: Reads the items at some keys, with their placements and the
            cut item's `validity`; it may return fewer items than keys when
            it drops some (e.g. background tiles).
    """

    grid: Grid
    keys: Sequence[Key]
    load: Callable[[Sequence[Key]], Items]


class Split(Chained):
    """Turns one item into many, in a stream of keys read in batches.

    A split takes one item and gives many; its declaration says so and a
    component that declares otherwise fails when its class is created. When
    what it takes depends on what it follows (`tiles` cuts a slide, regions or
    a map), `takes` and `gives` state the first case and `link` the others.

    Attributes:
        takes: The value it takes, one item.
        gives: The value it gives, many items.
    """

    kind: ClassVar[str] = "split"
    folder: ClassVar[str] = "splits"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check a concrete split takes one item and gives many.

        Raises:
            TypeError: If the declared counts say otherwise.
        """
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__ and (
            cls.takes.count != "one" or cls.gives.count != "many"
        ):
            raise TypeError(
                f"{cls.__qualname__} is a split: `takes` must be one item and "
                '`gives` many, e.g. `Value("slide", "object", (), "one")`'
            )

    def accept(self, visitor: ChainVisitor) -> None:
        """Hand this split to the visitor.

        Args:
            visitor: What walks the chain.
        """
        visitor.split(self)

    @abstractmethod
    def cut(
        self, item: Items, value: Value, run: RunContext
    ) -> AbstractContextManager[Cut]:
        """Open the split of one item.

        Args:
            item: The one item to cut, with its key and placement.
            value: The value `item` has, with every size the catalog knows.
            run: The run's artifacts.

        Returns:
            A context manager giving the open split and closing it after.
        """


Split.slots = (STEPS,)
