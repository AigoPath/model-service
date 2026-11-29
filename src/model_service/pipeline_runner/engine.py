"""The stage engine: runs a compiled plan on one set of inputs.

Stages run one after the other. A stage ending in a gather hands its single
result item to the next; the last stage gives the final item, which is written
in its value type's format into a staging directory and committed to its
destination, or not at all. The run's slide, regions and tissue mask stay open
from the first stage until the file is written, and the system temp folder
holds only the gather results still needed: each is released once the stage
after it is done, and on any failure or cancellation. A gather's result may be
a temporary file, so at most two exist at once: the one being read and the one
being made.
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
from model_service.pipeline_runner.stages import StageRunner, stage_progress
from model_service.pipeline_runner.staging import Staging, check_destination
from model_service.pipeline_runner.streaming import Concurrency
from model_service.pipeline_runner.timing import Timings


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from components import Gather
    from model_service.pipeline_runner.plan import Plan


logger = logging.getLogger(__name__)


def ignore_progress(_: float) -> None:
    """Drop a progress report.

    Args:
        _: The share of the run done.
    """


def _release(gather: Gather | None) -> None:
    """Release a gather's result, logging what fails.

    Args:
        gather: The gather whose result is done with; None if there is none.
    """
    if gather is None:
        return
    try:
        gather.release()
    except Exception:
        logger.exception("gather %s failed to release its result", gather.name)


async def run_plan(
    plan: Plan,
    inputs: Mapping[str, Path],
    output: Path,
    *,
    concurrency: Concurrency = Concurrency(),  # noqa: B008 - frozen dataclass
    report_progress: Callable[[float], None] = ignore_progress,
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
    held: Gather | None = None
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        staging = stack.enter_context(Staging(output))
        run = stack.enter_context(RunContext(scratch, inputs))
        try:
            # The pool joins its reads before `finally` releases the held
            # result, and the slide closes after both.
            with ThreadPoolExecutor(max_workers=concurrency.read_threads) as pool:
                runner = StageRunner(run, pool, timings, concurrency, plan.name)
                item = run.slide_item()
                for index, stage in enumerate(plan.stages):
                    share = stage_progress(report_progress, index, len(plan.stages))
                    item = await runner.run(stage, item, share)
                    if stage.fan is not None:
                        # The stage that read the previous result is done.
                        _release(held)
                        held = stage.fan.gather
            artifact = staging.path(plan.kind.file_format().extension)
            timings.time("output", plan.kind.write, artifact, item)
            _release(held)
            held = None
            written = staging.commit(artifact)
        finally:
            _release(held)
            logger.info(
                "pipeline %s: %d stages in %.1f s; per call: %s",
                plan.name,
                len(plan.stages),
                time.monotonic() - started,
                timings,
            )
    return written
