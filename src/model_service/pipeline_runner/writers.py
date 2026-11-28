"""Writers: the final value of a plan, each written to one output.

An output is a component of the `output` kind or a gather named as an output;
both end in one file of the output's name. A writer wraps one of them so the
run opens, feeds, closes and aborts them alike, and `Writers` does so for all
of a plan's outputs together, on top of the staging that makes them commit
all or none.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from components import Destination
from model_service.value_types import get


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from components import Gather, Grid, Items, Output, RunContext, Value
    from model_service.pipeline_runner.outputs import Staging
    from model_service.pipeline_runner.timing import Timings


logger = logging.getLogger(__name__)


class Writer(ABC):
    """One output of a plan.

    Attributes:
        name: The output's name in the pipeline file.
        ordered: True if items must arrive in key order.
    """

    name: str
    ordered: bool

    @abstractmethod
    def open(
        self, destination: Destination, run: RunContext, grid: Grid | None
    ) -> None:
        """Start collecting; called once, before any batch.

        Args:
            destination: Where to write.
            run: The run's artifacts.
            grid: How the last split cut the slide; None for a value of one item.
        """

    @abstractmethod
    def add(self, items: Items) -> None:
        """Collect one batch.

        Args:
            items: The items' data, placements and metadata.
        """

    @abstractmethod
    def close(self) -> Path:
        """Finish the file.

        Returns:
            Its path in the destination's directory.
        """

    @abstractmethod
    def abort(self) -> None:
        """Release what was collected, instead of `close`."""


class OutputWriter(Writer):
    """An `output` component."""

    def __init__(self, name: str, output: Output, takes: Value) -> None:
        """Hold the component and the value it takes.

        Args:
            name: The output's name.
            output: The component.
            takes: The value it takes, with every size the chain knows.
        """
        self.name = name
        self.ordered = output.ordered
        self._output = output
        self._takes = takes

    def open(
        self, destination: Destination, run: RunContext, grid: Grid | None
    ) -> None:
        """Open the component.

        Args:
            destination: Where to write.
            run: The run's artifacts.
            grid: How the last split cut the slide, if it did.
        """
        self._output.open(destination, self._takes, run, grid)

    def add(self, items: Items) -> None:
        """Collect one batch.

        Args:
            items: The items.
        """
        self._output.add(items)

    def close(self) -> Path:
        """Finish the component's file.

        Returns:
            Its path.
        """
        return self._output.close()

    def abort(self) -> None:
        """Abort the component."""
        self._output.abort()


class GatherWriter(Writer):
    """A gather named as an output: its result is written in its value type's format."""

    def __init__(self, name: str, gather: Gather, takes: Value, gives: Value) -> None:
        """Hold the gather and the value it makes.

        Args:
            name: The output's name.
            gather: The component.
            takes: The value it takes, with every size the chain knows.
            gives: The value it gives, whose type has the file format.

        Raises:
            ValueTypeError: If `gives` names an unknown type or one without a file format.
        """
        self.name = name
        self.ordered = gather.ordered
        self._gather = gather
        self._takes = takes
        self._kind = get(gives.type or "")
        self._extension = self._kind.file_format().extension

    def open(
        self, destination: Destination, run: RunContext, grid: Grid | None
    ) -> None:
        """Open the gather.

        Args:
            destination: Where to write.
            run: The run's artifacts.
            grid: How the last split cut the slide.

        Raises:
            ValueError: If the value before is one item, so there is no grid.
        """
        if grid is None:
            raise ValueError(
                f"output {self.name!r} gathers, so a split must come before"
            )
        self._path = destination.path(self._extension)
        self._gather.open(grid, self._takes, run)

    def add(self, items: Items) -> None:
        """Collect one batch.

        Args:
            items: The items.
        """
        self._gather.add(items)

    def close(self) -> Path:
        """Close the gather, write its result and release what backs it.

        Returns:
            The written file.
        """
        try:
            self._kind.write(self._path, self._gather.close())
        except BaseException:
            self._gather.abort()
            raise
        self._gather.release()
        return self._path

    def abort(self) -> None:
        """Abort the gather."""
        self._gather.abort()


class Writers:
    """A plan's writers for one run: opened together, closed in order, aborted if not."""

    def __init__(
        self,
        writers: Sequence[Writer],
        staging: Staging,
        run: RunContext,
        timings: Timings,
    ) -> None:
        """Hold the writers and where they write.

        Args:
            writers: One per output.
            staging: Gives each output its directory.
            run: The run's artifacts.
            timings: Where each add and close is timed.
        """
        self._writers = tuple(writers)
        self._staging = staging
        self._run = run
        self._timings = timings
        self._open: list[Writer] = []
        self.ordered = any(w.ordered for w in self._writers)

    def open(self, grid: Grid | None) -> None:
        """Open every writer.

        Args:
            grid: How the last split cut the slide; None for a value of one item.
        """
        for writer in self._writers:
            destination = Destination(writer.name, self._staging.work_dir(writer.name))
            writer.open(destination, self._run, grid)
            self._open.append(writer)

    def add(self, items: Items) -> None:
        """Give a batch to every writer.

        Args:
            items: The items.
        """
        for writer in self._open:
            self._timings.time(f"output {writer.name}", writer.add, items)

    def close(self) -> dict[str, Path]:
        """Close every open writer, in order, and collect their files.

        Returns:
            The file by output name.
        """
        # A writer whose close fails cleans up after itself; the rest are aborted.
        artifacts = {}
        while self._open:
            writer = self._open.pop(0)
            artifacts[writer.name] = self._timings.time(
                f"output {writer.name}", writer.close
            )
        return artifacts

    def abort(self) -> None:
        """Abort every writer still open, logging what fails."""
        while self._open:
            writer = self._open.pop()
            try:
                writer.abort()
            except Exception:
                logger.exception("output %s failed to abort", writer.name)
