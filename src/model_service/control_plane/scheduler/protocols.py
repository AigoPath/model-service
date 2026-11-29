"""How the scheduler resolves pipelines and runs them.

HTTPPipelineDispatch implements `PipelineDispatch`; tests pass fakes. The
`Scheduler` routes call is in contracts/scheduling.py.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol


if TYPE_CHECKING:
    from model_service.catalog.pipelines import ResolvedPipeline
    from model_service.contracts.json_values import JsonObject
    from model_service.contracts.pipeline_http import PipelineRunRequest
    from model_service.contracts.result import RunResult


type PipelineResolver = Callable[[str, JsonObject | None], ResolvedPipeline]
"""Resolve a deployed pipeline with parameter values (None keeps the defaults),
raising UnknownPipelineError or InvalidInvocation."""


class PipelineDispatch(Protocol):
    """How the control plane runs a resolved pipeline on the pipeline runner."""

    async def run_pipeline(self, request: PipelineRunRequest) -> RunResult:
        """Run one resolved pipeline and return its result.

        Args:
            request: The resolved document, the invocation and the attempt.

        Returns:
            The run's result.
        """
        ...
