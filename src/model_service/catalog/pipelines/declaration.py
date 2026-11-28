"""A resolved pipeline: its components, models, inputs, parameters and final value."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from model_service.catalog.pipelines import tuning


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Sink, Source, Value
    from model_service.catalog.models import Model
    from model_service.catalog.pipelines.parameters import Parameter
    from model_service.catalog.pipelines.providers import EmpaiaPipelineSettings
    from model_service.catalog.pipelines.steps import PipelineStep


@dataclass(frozen=True)
class Pipeline:
    """One pipeline file, resolved and checked.

    Attributes:
        id: The pipeline ID, the file name.
        summary: One line saying what it does.
        parameters: What callers may change, by name.
        source: The source, with its tile geometry filled in.
        steps: Component steps and model steps, in order.
        sinks: The sinks.
        inputs: Input name to whether a run must give it; the union of what
            the components read.
        value: The value reaching the sinks, with every size the catalog knows.
        model: The model that produced it, or None when no model step did.
        declaration: The file after the environment's patch.
        empaia: The EMPAIA app it becomes, from `providers.empaia`; None if
            it is not offered in EMPAIA.
    """

    id: str
    summary: str
    parameters: Mapping[str, Parameter]
    source: Source
    steps: tuple[PipelineStep, ...]
    sinks: tuple[Sink, ...]
    inputs: Mapping[str, bool]
    value: Value
    model: Model | None
    declaration: dict[str, Any] = field(compare=False, repr=False)
    empaia: EmpaiaPipelineSettings | None = None

    @property
    def models(self) -> dict[str, Model]:
        """The models the model steps call, by ID, in step order."""
        return {s.model.id: s.model for s in self.steps if s.model is not None}

    def parameter_values(self) -> dict[str, Any]:
        """The value each parameter has in this pipeline.

        Returns:
            Parameter name to value: the file's defaults, or what
            `with_parameters` set.
        """
        return {name: p.value for name, p in self.parameters.items()}

    def parameters_schema(self) -> dict[str, Any]:
        """The JSON Schema of the parameters a run may send.

        Returns:
            An object schema with one property per parameter: the schema
            merged from its bound options, with the file's default.
        """
        return {
            "title": f"{self.id} parameters",
            "type": "object",
            "additionalProperties": False,
            "properties": {
                name: {**p.schema, "default": p.default}
                for name, p in self.parameters.items()
            },
        }

    def with_parameters(self, values: Mapping[str, Any]) -> Pipeline:
        """The pipeline with a caller's parameter values applied.

        Args:
            values: Parameter name to value.

        Returns:
            A new pipeline whose bound options hold the values; this one is
            unchanged.

        Raises:
            InvalidParameters: For a name that is not a parameter, a value a
                bound option refuses, or one that changes what a component
                takes or gives; the message names the parameters.
        """
        return tuning.apply(self, values)
