"""The pipeline runner core: one resolved pipeline, run on one set of inputs.

The pipeline's steps and outputs are added to a plan builder as new instances
(a run owns the components it uses), which checks each takes the value before
it and compiles the stages; the stage engine runs the plan. Wrapping failures
and checking inputs happen here, digest checks in the replica before the run.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from model_service.contracts.failures import (
    FailureCode,
    InvalidInvocation,
    RunFailure,
)
from model_service.pipeline_runner.engine import run_plan
from model_service.pipeline_runner.plan import PlanBuilder
from model_service.pipeline_runner.streaming import Concurrency


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from model_service.catalog.pipelines import Pipeline
    from model_service.pipeline_runner.models import ModelHandle


logger = logging.getLogger(__name__)


def _ignore(_: float) -> None:
    """Drop a progress report.

    Args:
        _: The share of the run done.
    """


async def run_pipeline(
    pipeline: Pipeline,
    inputs: Mapping[str, Path],
    outputs: Mapping[str, Path],
    models: Mapping[str, ModelHandle],
    *,
    concurrency: Concurrency = Concurrency(),  # noqa: B008 - frozen dataclass
    report_progress: Callable[[float], None] = _ignore,
) -> dict[str, Path]:
    """Run a pipeline and write its outputs, all of them or none.

    Cancelling the calling task stops the run; like any failure, it leaves no
    output and no staging file behind, and every destination as it was.

    Args:
        pipeline: The resolved pipeline, with the run's parameters applied.
        inputs: Input name to local path.
        outputs: Output name to the path to write.
        models: Model ID to its handle, for every model step.
        concurrency: Read threads and keys in flight.
        report_progress: Takes the share of the run done, 0 to 1: the stages
            completed plus the current stage's share of its keys, over the
            number of stages; called once per key, so it must be cheap.

    Returns:
        Output name to the written path.

    Raises:
        InvalidInvocation: For missing, unknown or unreadable inputs, or
            outputs that don't match the pipeline's or replace an input.
        RunFailure: `model_failed`, `invalid_model_output`, or
            `run_internal_error` for anything else that went wrong.
        ValueError: If a model step has no handle.
    """
    _check_inputs(pipeline, inputs)
    missing = sorted(set(pipeline.models) - set(models))
    if missing:
        raise ValueError(f"no handle for the models {missing}")
    builder = PlanBuilder(models, pipeline.id)
    for step in pipeline.steps:
        step.apply(builder)
    for output in pipeline.outputs:
        output.apply(builder)
    try:
        return await run_plan(
            builder.build(),
            inputs,
            outputs,
            concurrency=concurrency,
            report_progress=report_progress,
        )
    except (InvalidInvocation, RunFailure):
        raise
    except Exception as error:
        logger.exception("pipeline %s failed unexpectedly", pipeline.id)
        raise RunFailure(
            code=FailureCode.INTERNAL_ERROR,
            safe_message=f"pipeline {pipeline.id!r} failed unexpectedly",
            retryable=True,
        ) from error


def _check_inputs(pipeline: Pipeline, inputs: Mapping[str, Path]) -> None:
    """Refuse missing required inputs and inputs the pipeline doesn't read.

    Args:
        pipeline: The pipeline.
        inputs: Local path by input name.

    Raises:
        InvalidInvocation: Naming the missing and unknown inputs.
    """
    declared = pipeline.inputs
    missing = sorted(
        n for n, required in declared.items() if required and n not in inputs
    )
    unknown = sorted(set(inputs) - set(declared))
    if missing or unknown:
        raise InvalidInvocation(
            f"inputs of {pipeline.id}: {', '.join(sorted(declared))}; "
            f"missing required {missing or 'none'}, unknown {unknown or 'none'}"
        )
