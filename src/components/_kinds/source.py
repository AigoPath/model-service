"""Source: opens a run's inputs and yields items by key, each a value with context."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from components._kinds.component import Component
from components._kinds.slot import Slot


if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from pathlib import Path

    from components._kinds.run import Run
    from components._kinds.values import Batch, Value


@dataclass
class Opened:
    """An open source.

    Attributes:
        frame: The one row describing the whole input (e.g. slide extents,
            level, stride), which sinks read through `frame_reads`.
        keys: One key per item, in run order.
        load: Loads the items of some keys, their values and context; it may
            return fewer items than keys when it drops some (e.g. background
            tiles).
    """

    frame: dict[str, Any]
    keys: Sequence[Any]
    load: Callable[[Sequence[Any]], Batch]


class Source(Component):
    """Produces a pipeline's items from its inputs, e.g. tiles of a slide.

    A source whose options derive from `TileGeometryOptions` takes
    `tile_size` and `mpp` from the pipeline's first model step wherever the
    file leaves them out; the catalog fills them in when the pipeline loads.

    Attributes:
        gives: The value of each item, which the first step takes.
        context: The per-item fields it adds beside the value, e.g. a tile's
            position; steps never see them, sinks read them.
        frame: The fields of the frame row the source gives.
    """

    kind: ClassVar[str] = "source"
    folder: ClassVar[str] = "sources"
    declares: ClassVar[tuple[str, ...]] = ("gives",)
    gives: ClassVar[Value]
    context: ClassVar[dict[str, Value]] = {}
    frame: ClassVar[dict[str, Value]] = {}

    @abstractmethod
    def open(self, inputs: dict[str, Path], run: Run) -> AbstractContextManager[Opened]:
        """Open the inputs for one run.

        Args:
            inputs: Local paths of the run's inputs, keyed by input name.
            run: The run's `Run`.

        Returns:
            A context manager giving the open source and closing it after.
        """


SOURCE: Slot[Source] = Slot("pipeline", "source", Source)
Source.slots = (SOURCE,)
