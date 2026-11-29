"""Running one stage: its maps, its split, and the stream of pieces into a collector.

A stage maps its starting item (the head), cuts it with its split, and streams
the pieces through the rest of its maps under today's concurrency rules: at
most the in-flight count of keys at once, results delivered as they finish or
in key order when the collector needs that, and a key the split drops still counts
toward progress. The collector is the gather that ends the stage, or the final item.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import wait
from typing import TYPE_CHECKING, Protocol

import numpy as np

from components import Items
from model_service.pipeline_runner.streaming import stream_keys


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from concurrent.futures import Executor, Future

    from components import Cut, Grid, Key, RunContext, Validity
    from model_service.pipeline_runner.plan import Stage
    from model_service.pipeline_runner.streaming import Concurrency
    from model_service.pipeline_runner.timing import Timings


logger = logging.getLogger(__name__)
PROGRESS_LOG_SECONDS = 60


class Collector(Protocol):
    """Where a stage's items go: a gather collecting them, or the pipeline's final item.

    Attributes:
        ordered: True if items must arrive in key order.
    """

    ordered: bool

    def open(self, grid: Grid | None) -> None:
        """Start collecting; called once, before any batch.

        Args:
            grid: How the stage's split cut its item; None if it had none.
        """
        ...

    def add(self, items: Items) -> None:
        """Collect one batch.

        Args:
            items: The items.
        """
        ...


class FinalItem:
    """Where a stage with no gather ends: the one item the pipeline writes.

    Attributes:
        ordered: Always False; there is one item.
        item: The item, once the stage has delivered it.
    """

    ordered = False
    item: Items

    def open(self, grid: Grid | None) -> None:
        """Accept the stage's start.

        Args:
            grid: How the stage's split cut its item.

        Raises:
            ValueError: If the stage cut its item, so it ends in many.
        """
        if grid is not None:
            raise ValueError(
                "a stage that ends the pipeline without a gather has no split"
            )

    def add(self, items: Items) -> None:
        """Hold the stage's one item.

        Args:
            items: The stage's result.
        """
        self.item = items


class StageProgress:
    """A stage's share of the run's progress: completed stages plus its own share."""

    def __init__(
        self, report: Callable[[float], None], index: int, stages: int
    ) -> None:
        """Place the stage among the run's.

        Args:
            report: Takes the share of the whole run done, 0 to 1.
            index: How many stages are done before this one.
            stages: The number of stages in the run.
        """
        self._report = report
        self._index = index
        self._stages = stages

    def share(self, done: float) -> None:
        """Report how far the stage is.

        Args:
            done: The share of the stage's keys done, 0 to 1. Skipped keys count.
        """
        self._report((self._index + done) / self._stages)


class StageRunner:
    """Runs the stages of one run: the read pool, timings and limits are shared."""

    def __init__(
        self,
        run: RunContext,
        pool: Executor,
        timings: Timings,
        concurrency: Concurrency,
        name: str,
    ) -> None:
        """Hold what every stage of the run shares.

        Args:
            run: The run's artifacts.
            pool: The read pool, for splits' loads and component steps.
            timings: Where each call is timed.
            concurrency: The limits; a stage raises the in-flight count to its
                largest model batch.
            name: What logs call the run.
        """
        self._run = run
        self._pool = pool
        self._timings = timings
        self._concurrency = concurrency
        self._name = name

    async def run(
        self, stage: Stage, start: Items, collector: Collector, progress: StageProgress
    ) -> Validity:
        """Run a stage from its starting item into a collector, opening the collector.

        The caller closes the collector after, or aborts it if this raises.

        Args:
            stage: The stage.
            start: The one item it starts from.
            collector: Where its items go.
            progress: Where it reports.

        Returns:
            The band of the item the stage cut, which a gather's result keeps.
        """
        items = start
        for mapper in stage.head:
            items = await self._timed(
                mapper.label, mapper.apply(items, self._run, self._pool)
            )
        cutting = stage.cutting
        if cutting is None:
            collector.open(None)
            collector.add(items)
            progress.share(1.0)
            return items.validity
        with cutting.split.cut(items, cutting.takes, self._run) as cut:
            collector.open(cut.grid)
            # A gather writing a header needs the producer even if every piece is dropped.
            collector.add(_empty(stage.producer_meta))
            await self._stream(stage, cutting.split.name, cut, collector, progress)
        return items.validity

    async def _timed[T](self, label: str, call: Awaitable[T]) -> T:
        """Await a call and record how long it took.

        Args:
            label: The name timings use.
            call: What to await.

        Returns:
            What it gave.
        """
        began = time.perf_counter()
        try:
            return await call
        finally:
            self._timings.add(label, time.perf_counter() - began)

    async def _stream(
        self,
        stage: Stage,
        split_label: str,
        cut: Cut,
        collector: Collector,
        progress: StageProgress,
    ) -> None:
        """Stream the pieces of a cut through the stage's maps into the collector.

        Args:
            stage: The stage.
            split_label: The name timings use for loads.
            cut: The open split.
            collector: Where the items go.
            progress: Where it reports.
        """
        loop = asyncio.get_running_loop()
        reads: set[Future[Items]] = set()
        keys = list(cut.keys)
        total = len(keys)
        done = 0
        last_log = time.monotonic()

        def deliver(items: Items) -> None:
            """Hand a finished key's items to the collector and report progress.

            Args:
                items: The items, possibly none.
            """
            nonlocal done, last_log
            if len(items):
                collector.add(items)
            done += 1
            progress.share(done / total)
            if time.monotonic() - last_log >= PROGRESS_LOG_SECONDS:
                last_log = time.monotonic()
                logger.info(
                    "pipeline %s: %d of %d keys; per call: %s",
                    self._name,
                    done,
                    total,
                    self._timings,
                )

        async def process(key: Key) -> Items:
            """Load one key's pieces and map them.

            Args:
                key: The split's key.

            Returns:
                The items that reached the end of the stage.
            """
            read = self._pool.submit(self._timings.time, split_label, cut.load, [key])
            reads.add(read)
            read.add_done_callback(reads.discard)
            items = await asyncio.wrap_future(read)
            for mapper in stage.tail:
                if not len(items):
                    break
                items = await self._timed(
                    mapper.label, mapper.apply(items, self._run, self._pool)
                )
            return items

        if not keys:
            progress.share(1.0)
        try:
            await stream_keys(
                keys,
                process,
                deliver,
                in_flight=max(self._concurrency.in_flight, stage.batch_size),
                ordered=collector.ordered,
            )
        finally:
            # Cancelling a key leaves its thread reading; the cut must not close under it.
            await loop.run_in_executor(None, wait, list(reads))


def _empty(meta: dict[str, object]) -> Items:
    """A batch of no items that carries only what the producers add.

    Args:
        meta: The producers' metadata.

    Returns:
        The empty batch.
    """
    return Items((), np.empty((0,)), (), meta)
