"""The stage engine: runs a compiled plan on one set of inputs.

Stages run one after the other. A stage ending in a gather hands its single
result item to the next; the last stage gives the final item, which is written
in its value type's format into a staging directory and committed to its
destination, or not at all. The run's slide, regions and tissue mask stay open
from the first stage until the file is written, and the system temp folder
holds only the gather results still needed: each is released once the stage
after it is done, and on any failure or cancellation.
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
from model_service.pipeline_runner.stages import (
    FinalItem,
    StageProgress,
    StageRunner,
)
from model_service.pipeline_runner.staging import Staging, check_destination
from model_service.pipeline_runner.streaming import Concurrency
from model_service.pipeline_runner.timing import Timings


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
    output: Path,
    *,
    concurrency: Concurrency = Concurrency(),  # noqa: B008 - frozen dataclass
    report_progress: Callable[[float], None] = _ignore,
) -> Path:
    """Run a plan and write its output, or nothing.

    Cancelling the calling task stops the run; like any failure, it leaves no
    output, no staging file and no temporary map behind, and the destination
    as it was.

    Args:
        plan: The plan, built for this run.
        inputs: Input name to local path; `slide` is required.
        output: The path to write the final value to.
        concurrency: Read threads and keys in flight.
        report_progress: Takes the share of the run done, 0 to 1: the stages
            completed plus the current stage's share of its keys (skipped
            keys included), over the number of stages. A plan of one stage
            reports exactly its keys' share. Called once per key, so it must
            be cheap.

    Returns:
        The written path.

    Raises:
        InvalidInvocation: For an output path that replaces an input or
            cannot be written, or from a component that finds the inputs
            unusable.
        RunFailure: From a model or a component that fails.
    """
    check_destination(output, inputs.values())
    started = time.monotonic()
    timings = Timings()
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        staging = stack.enter_context(Staging(output))
        run = stack.enter_context(RunContext(scratch, inputs))
        # Entered after the run's artifacts and before the pool: on the way
        # out the pool waits for its reads, then the held results are released,
        # then the slide closes.
        handoff = stack.enter_context(Handoff())
        pool = stack.enter_context(
            ThreadPoolExecutor(max_workers=concurrency.read_threads)
        )
        runner = StageRunner(run, pool, timings, concurrency, plan.name)
        try:
            item = run.slide_item()
            for index, stage in enumerate(plan.stages):
                progress = StageProgress(report_progress, index, len(plan.stages))
                if stage.gathering is None:
                    final = FinalItem()
                    await runner.run(stage, item, final, progress)
                    item = final.item
                    continue
                collector = GatherCollector(stage.gathering, run, timings)
                try:
                    validity = await runner.run(stage, item, collector, progress)
                    item = collector.close().with_validity(validity)
                except BaseException:
                    collector.abort()
                    raise
                handoff.hold(collector.gather)
            artifact = staging.path(plan.kind.file_format().extension)
            timings.time("output", plan.kind.write, artifact, item)
            handoff.release()
            written = staging.commit(artifact)
        finally:
            logger.info(
                "pipeline %s: %d stages in %.1f s; per call: %s",
                plan.name,
                len(plan.stages),
                time.monotonic() - started,
                timings,
            )
    return written
