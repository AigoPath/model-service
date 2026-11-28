"""Sink: collects a run's final values into one artifact in a data format."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field

from components._kinds.component import Component
from components._kinds.options import Options
from components._kinds.slots import SINKS


if TYPE_CHECKING:
    from pathlib import Path

    from components._kinds.problems import Problem
    from components._kinds.run import Run
    from components._kinds.slots import Slot
    from components._kinds.values import Batch, Value
    from model_service.catalog.models.declaration import Model


class SinkOptions(Options):
    """Options every sink has.

    Attributes:
        output: The output name callers and providers refer to.
    """

    output: str = Field(description="The output name callers and providers refer to.")


class Sink(Component):
    """Writes a run's results into a file of one data format.

    Attributes:
        takes: The value it takes, the one the last step gives.
        format: The data format the artifact has, e.g. `score_grid`.
        context_reads: The per-item context fields it needs, e.g. `tile_x`.
        frame_reads: The source frame fields the sink needs before any item.
        ordered: True if items must arrive in key order.
    """

    kind: ClassVar[str] = "sink"
    folder: ClassVar[str] = "sinks"
    slots: ClassVar[tuple[Slot[Any], ...]] = (SINKS,)
    Options: ClassVar[type[Options]] = SinkOptions
    declares: ClassVar[tuple[str, ...]] = ("takes",)
    takes: ClassVar[Value]
    format: ClassVar[str]
    context_reads: ClassVar[frozenset[str]] = frozenset()
    frame_reads: ClassVar[frozenset[str]] = frozenset()
    ordered: ClassVar[bool] = False
    options: SinkOptions

    def check(self, value: Value, model: Model | None) -> Problem | None:
        """Check, at load, what `takes` can't say about the value it gets.

        Args:
            value: The value reaching the sinks, every size the catalog knows.
            model: The model that produced it, or None.

        Returns:
            What doesn't fit, or None.
        """
        return None

    @abstractmethod
    def open(self, frame: dict[str, Any], run: Run) -> None:
        """Start collecting; called once, before any batch.

        Args:
            frame: The source's frame row.
            run: The run's `Run`: `run.work_dir` is where to write,
                `run.value` the value it takes with every size the catalog
                knows, and `run.model` the model that produced it.
        """

    @abstractmethod
    def add(self, batch: Batch) -> None:
        """Collect one batch.

        Args:
            batch: The items' values and their context, which carries at
                least the declared `context_reads`.
        """

    @abstractmethod
    def close(self) -> Path:
        """Finish the artifact; called once, even when no batch came.

        Returns:
            The path of the written artifact.
        """

    def abort(self) -> None:
        """Release what was collected; called instead of `close` when the run fails.

        The runner removes `run.work_dir` afterwards, so only resources held
        elsewhere (temporary files, memory maps) need releasing here.
        """
