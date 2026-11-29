"""Running one stage: its maps, its split, and the stream of pieces into its gather.

A stage maps its starting item, cuts it with its split, and streams the pieces
through the rest of its maps under today's concurrency rules: at most the
in-flight count of keys at once, results delivered as they finish or in key
order when the gather needs that, and a key the split drops still counts
toward progress. The gather collects them into the one item the next stage
starts from.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import wait
from typing import TYPE_CHECKING

import numpy as np

from components import Items
from model_service.pipeline_runner.streaming import stream_keys


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from concurrent.futures import Executor, Future

    from components import Cut, Key, Producer, RunContext
    from model_service.pipeline_runner.mappers import Mapper
    from model_service.pipeline_runner.plan import Fan, Stage
    from model_service.pipeline_runner.streaming import Concurrency
    from model_service.pipeline_runner.timing import Timings


logger = logging.getLogger(__name__)
PROGRESS_LOG_SECONDS = 60


def stage_progress(
    report: Callable[[float], None], index: int, stages: int
) -> Callable[[float], None]:
    """A stage's share of the run's progress: completed stages plus its own share.

    Args:
        report: Takes the share of the whole run done, 0 to 1.
        index: How many stages are done before this one.
        stages: The number of stages in the run.

    Returns:
        Takes the share of the stage's keys done, 0 to 1; skipped keys count.
    """

    def share(done: float) -> None:
        report((index + done) / stages)

    return share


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
        self, stage: Stage, start: Items, progress: Callable[[float], None]
    ) -> Items:
        """Run a stage from its starting item to its result.

        If anything fails after the gather opened, it aborts the gather.

        Args:
            stage: The stage.
            start: The one item it starts from.
            progress: Takes the share of the stage's keys done.

        Returns:
            The gather's one item, with the band of the item the stage cut; for
            a stage without a fan, the item its maps made.
        """
        items = start
        for mapper in stage.before_split:
            items = await self._map(mapper, items)
        fan = stage.fan
        if fan is None:
            progress(1.0)
            return items
        opened = False
        try:
            with fan.split.cut(items, fan.cuts, self._run) as cut:
                fan.gather.open(cut.grid, fan.collects, self._run)
                opened = True
                # A gather writing a header needs the producer even if every piece is dropped.
                self._collect(fan, _empty(fan.producer))
                await self._stream(fan, cut, progress)
            result = self._timings.time(fan.gather.name, fan.gather.close)
        except BaseException:
            if opened:
                fan.gather.abort()
            raise
        return result.with_validity(items.validity)

    def _collect(self, fan: Fan, items: Items) -> None:
        """Hand a batch to the gather, timed.

        Args:
            fan: The stage's fan.
            items: The batch.
        """
        self._timings.time(fan.gather.name, fan.gather.add, items)

    async def _map(self, mapper: Mapper, items: Items) -> Items:
        """Apply a map to some items, timed.

        Args:
            mapper: The map.
            items: The items.

        Returns:
            What it gives.
        """
        return await self._timed(
            mapper.label, mapper.apply(items, self._run, self._pool)
        )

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
        self, fan: Fan, cut: Cut, progress: Callable[[float], None]
    ) -> None:
        """Stream the pieces of a cut through the fan's maps into its gather.

        Args:
            fan: The stage's fan.
            cut: The open split.
            progress: Takes the share of keys done.
        """
        loop = asyncio.get_running_loop()
        reads: set[Future[Items]] = set()
        keys = list(cut.keys)
        total = len(keys)
        done = 0
        last_log = time.monotonic()

        def deliver(items: Items) -> None:
            """Hand a finished key's items to the gather and report progress.

            Args:
                items: The items, possibly none.
            """
            nonlocal done, last_log
            if len(items):
                self._collect(fan, items)
            done += 1
            progress(done / total)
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
            read = self._pool.submit(
                self._timings.time, fan.split.name, cut.load, [key]
            )
            reads.add(read)
            read.add_done_callback(reads.discard)
            items = await asyncio.wrap_future(read)
            for mapper in fan.after_split:
                if not len(items):
                    break
                items = await self._map(mapper, items)
            return items

        if not keys:
            progress(1.0)
        try:
            await stream_keys(
                keys,
                process,
                deliver,
                in_flight=max(self._concurrency.in_flight, fan.batch_size),
                ordered=fan.gather.ordered,
            )
        finally:
            # Cancelling a key leaves its thread reading; the cut must not close under it.
            await loop.run_in_executor(None, wait, list(reads))


def _empty(producer: Producer | None) -> Items:
    """A batch of no items that carries only the model that would have made them.

    Args:
        producer: The last model among the maps of each piece, if any.

    Returns:
        The empty batch.
    """
    return Items((), np.empty((0,)), (), producer=producer)
