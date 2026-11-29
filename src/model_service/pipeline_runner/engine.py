"""The stage engine: runs a compiled plan on one set of inputs.

Stages run one after the other. A stage ending in a gather hands its single
result item to the next; the last stage feeds the outputs, which are written
into staging directories and committed all together, or not at all. The run's
slide, regions and tissue mask stay open from the first stage until every
output is closed, and the system temp folder holds only the gather results
still needed: each is released once the stage after it is done, and on any
failure or cancellation.
"""

from __future__ import annotations

import logging
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from components import RunContext
from model_service.pipeline_runner.handoff import GatherCollector, Handoff
from model_service.pipeline_runner.outputs import Staging, check_destinations
from model_service.pipeline_runner.stages import StageProgress, StageRunner
from model_service.pipeline_runner.streaming import Concurrency
from model_service.pipeline_runner.timing import Timings
from model_service.pipeline_runner.writers import Writers


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from model_service.pipeline_runner.plan import Plan


logger = logging.getLogger(__name__)


def _ignore(_: float) -> None:
    """Drop a progress report.

    Args:
        _: The share of the run done.
    """


async def run_plan(
    plan: Plan,
    inputs: Mapping[str, Path],
    outputs: Mapping[str, Path],
    *,
    concurrency: Concurrency = Concurrency(),  # noqa: B008 - frozen dataclass
    report_progress: Callable[[float], None] = _ignore,
) -> dict[str, Path]:
    """Run a plan and write its outputs, all of them or none.

    Cancelling the calling task stops the run; like any failure, it leaves no
    output, no staging file and no temporary map behind, and every
    destination as it was.

    Args:
        plan: The plan, built for this run.
        inputs: Input name to local path; `slide` is required.
        outputs: Output name to the path to write.
        concurrency: Read threads and keys in flight.
        report_progress: Takes the share of the run done, 0 to 1: the stages
            completed plus the current stage's share of its keys (skipped
            keys included), over the number of stages. A plan of one stage
            reports exactly its keys' share. Called once per key, so it must
            be cheap.

    Returns:
        Output name to the written path.

    Raises:
        InvalidInvocation: For outputs that don't match the plan's or replace
            an input, or from a component that finds the inputs unusable.
        RunFailure: From a model or a component that fails.
    """
    check_destinations(outputs, plan.output_names, inputs.values())
    started = time.monotonic()
    timings = Timings()
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        staging = stack.enter_context(Staging(outputs))
        run = stack.enter_context(RunContext(scratch, inputs))
        # Entered after the run's artifacts and before the pool: on the way
        # out the pool waits for its reads, then the held results are released,
        # then the slide closes.
        handoff = stack.enter_context(Handoff())
        pool = stack.enter_context(
            ThreadPoolExecutor(max_workers=concurrency.read_threads)
        )
        runner = StageRunner(run, pool, timings, concurrency, plan.name)
        writers = Writers(plan.writers, staging, run, timings)
        try:
            item = run.slide_item()
            for index, stage in enumerate(plan.stages):
                progress = StageProgress(report_progress, index, len(plan.stages))
                if stage.gathering is None:
                    await runner.run(stage, item, writers, progress)
                    continue
                collector = GatherCollector(stage.gathering, run, timings)
                try:
                    validity = await runner.run(stage, item, collector, progress)
                    item = collector.close().with_validity(validity)
                except BaseException:
                    collector.abort()
                    raise
                handoff.hold(collector.gather)
            if plan.stages[-1].gathering is not None:
                writers.open(None)
                writers.add(item)
            artifacts = writers.close()
            handoff.release()
            written = staging.commit(artifacts)
        finally:
            writers.abort()
            logger.info(
                "pipeline %s: %d stages in %.1f s; per call: %s",
                plan.name,
                len(plan.stages),
                time.monotonic() - started,
                timings,
            )
    return written
