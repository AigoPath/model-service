"""A request to run a pipeline: inputs, their access, parameters and output path."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from model_service.contracts.invocation import (
    Deadline,
    InputAccessContext,
    Invocation,
    RunInput,
)
from model_service.contracts.json_values import JsonObject


class RunRequest(BaseModel):
    """Inputs and their access, parameters, and an optional output path.

    Attributes:
        inputs: The pipeline's inputs, by name.
        input_access: How the runner reaches them.
        configuration: Parameter values that differ from the pipeline's defaults;
            see its parameters for the names, types and limits.
        output_path: Where the single artifact output is written.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    inputs: Annotated[dict[str, RunInput], Field(strict=True)]
    input_access: InputAccessContext
    configuration: Annotated[
        JsonObject | None,
        Field(
            description="Parameter values that differ from the pipeline's "
            "defaults, by name; GET /v1/pipelines gives each pipeline's "
            "parameters with their schemas."
        ),
    ] = None
    output_path: Annotated[str, Field(strict=True, min_length=1)] | None = None

    def invocation(self, deadline_at: Deadline) -> Invocation:
        """Build the invocation of this request; each attempt applies its parameters.

        Args:
            deadline_at: When the execution must finish.

        Returns:
            The invocation.
        """
        return Invocation(
            inputs=self.inputs,
            configuration=self.configuration,
            input_access=self.input_access,
            deadline_at=deadline_at,
            output_path=self.output_path,
        )
