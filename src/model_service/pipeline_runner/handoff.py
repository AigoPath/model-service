"""Handing a stage's result to the next: a gather collects, then its file is released.

A stage that ends in a gather feeds the gather, closes it, and the single item
it gives starts the next stage; that item may be backed by a temporary file in
the system temp folder. The file stays until the next stage has read it, which
is when that stage is done, and goes at the latest when the run ends, failed or
cancelled. At most two results exist at once: the one being read and the one
being made.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Self


if TYPE_CHECKING:
    from types import TracebackType

    from components import Gather, Grid, Items, RunContext
    from model_service.pipeline_runner.plan import Gathering
    from model_service.pipeline_runner.timing import Timings


logger = logging.getLogger(__name__)


class GatherCollector:
    """A stage's closing gather, as the stage feeds it.

    Attributes:
        ordered: True if the gather needs items in key order.
    """

    def __init__(self, gathering: Gathering, run: RunContext, timings: Timings) -> None:
        """Hold the gather.

        Args:
            gathering: The gather and the value it takes.
            run: The run's artifacts.
            timings: Where each add and close is timed.
        """
        self._gather = gathering.gather
        self._takes = gathering.takes
        self._run = run
        self._timings = timings
        self.ordered = self._gather.ordered
        self._state = "new"

    @property
    def gather(self) -> Gather:
        """The component, whose result a `Handoff` releases."""
        return self._gather

    def open(self, grid: Grid | None) -> None:
        """Start collecting.

        Args:
            grid: How the split of this stage cut the item.

        Raises:
            ValueError: If the stage cut nothing, so there is no grid.
        """
        if grid is None:
            raise ValueError("a gather needs a split before it in its stage")
        self._gather.open(grid, self._takes, self._run)
        self._state = "open"

    def add(self, items: Items) -> None:
        """Collect one batch.

        Args:
            items: The items.
        """
        self._timings.time(self._gather.name, self._gather.add, items)

    def close(self) -> Items:
        """Finish the result.

        Returns:
            The one item the next stage starts from.
        """
        item = self._timings.time(self._gather.name, self._gather.close)
        self._state = "closed"
        return item

    def abort(self) -> None:
        """Release what was collected, unless the result was already made."""
        if self._state == "open":
            self._gather.abort()
            self._state = "aborted"


class Handoff:
    """The gathers whose results are still needed; use it as a context manager.

    Leaving the block releases whatever is held, so a failed or cancelled
    run leaves no temporary file behind.
    """

    def __init__(self) -> None:
        """Start holding nothing."""
        self._held: Gather | None = None

    def __enter__(self) -> Self:
        """Start the run's hand-offs."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Release what is still held."""
        self.release()

    def hold(self, gather: Gather) -> None:
        """Keep a closed gather's result for the next stage.

        The stage that read the result before has finished by now, so what
        was held before is released.

        Args:
            gather: The gather that has just closed.
        """
        self.release()
        self._held = gather

    def release(self) -> None:
        """Release the held result, logging what fails."""
        gather, self._held = self._held, None
        if gather is None:
            return
        try:
            gather.release()
        except Exception:
            logger.exception("gather %s failed to release its result", gather.name)
