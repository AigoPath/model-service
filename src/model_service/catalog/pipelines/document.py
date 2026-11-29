"""Pipeline files: resolving one with every load-time check, and their schema.

A pipeline file lists steps (which may call models) and outputs. One value
flows through it: it starts as the run's slide, each step takes the value the
one before gives, and every output takes the last and writes it as a file. The
`parameters` block lists what callers may change; options bind to a parameter
with `{parameter: <name>}`:

```yaml
summary: Scores each tile of a prostate slide into a heatmap.
parameters:
  stride_fraction: {default: 0.5}
steps:
  - {use: tiles, stride_fraction: {parameter: stride_fraction}}
  - {model: prostate-classifier-1}
  - {use: stitch}
outputs:
  heatmap: {use: write}
```
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model

from components import slots
from model_service.catalog.pipelines import checks, outputs, parameters, references
from model_service.catalog.pipelines.declaration import Pipeline
from model_service.catalog.pipelines.providers import (
    providers_schema,
    resolve_providers,
)
from model_service.catalog.schema import usable, with_bindings, with_use


if TYPE_CHECKING:
    from components import Component
    from model_service.catalog.context import ResolveContext
    from model_service.registry import Registry


FOLDER = "pipelines"
SUMMARY = "Pipeline files: steps (which may call models) and outputs."


class Fields(BaseModel):
    """Every top-level key of a pipeline file.

    The component keys are resolved through the registry; here they are only
    listed so a misspelt key names every key that fits.

    Attributes:
        summary: One line saying what the pipeline does.
        parameters: What callers may change: `{<name>: {default: …}}`.
        steps: Steps, in order.
        outputs: Outputs by name.
        providers: How the pipeline is offered beyond the public API, e.g. in EMPAIA.
    """

    model_config = ConfigDict(extra="forbid")

    summary: str = Field("", description="One line saying what the pipeline does.")
    parameters: Any = Field(
        None,
        description="What callers may change: `{<name>: {default: <value>}}`. "
        "An option binds to one with `{parameter: <name>}`.",
    )
    steps: Any = Field(
        None,
        description="Steps in order: `{use: <component>, …}` or `{model: <id>}`. "
        "The first step takes the run's slide.",
    )
    outputs: Any = Field(
        None,
        description="Outputs by name, each taking the value the last step gives: "
        "`{<name>: {use: <output>, …}}`.",
    )
    providers: Any = Field(
        None, description="How the pipeline is offered: `{empaia: {…}}` for an app."
    )


def build_pipeline(document: dict[str, Any], ctx: ResolveContext) -> Pipeline | None:
    """Resolve the steps and outputs of one pipeline file and run every load-time check.

    Args:
        document: The pipeline file after the environment's patch.
        ctx: Resolves components and models and collects errors.

    Returns:
        The `Pipeline`, or None if anything failed.
    """
    fields = ctx.fields(Fields, document)
    defaults, failed = parameters.declared(ctx, document.get("parameters"))
    binder = parameters.Binder(ctx, defaults, failed)
    ctx.binder = binder
    steps = references.steps(ctx, document.get("steps"))
    written = outputs.outputs(ctx, document.get("outputs"))
    declared = binder.parameters()
    if (
        fields is None
        or declared is None
        or steps is None
        or written is None
        or ctx.errors
    ):
        return None
    filled = checks.fill_geometry(ctx, steps)
    end = checks.check_chain(ctx, filled)
    if ctx.errors or end is None:
        return None
    checked = outputs.check(ctx, written, end)
    if ctx.errors or checked is None:
        return None
    components = [s.component for s in filled if s.component is not None]
    pipeline = Pipeline(
        id=ctx.document_id,
        summary=fields.summary,
        parameters=declared,
        steps=tuple(filled),
        outputs=checked,
        inputs=checks.inputs([*components, *(o.component for o in checked)]),
        value=end.value,
        declaration=document,
    )
    empaia = resolve_providers(ctx, document.get("providers"), pipeline)
    if ctx.errors:
        return None
    return replace(pipeline, empaia=empaia)


def pipeline_schema(registry: Registry) -> type[BaseModel]:
    """A pipeline file, with the steps and outputs there are.

    Args:
        registry: The components files may name.

    Returns:
        The file's model, for its JSON Schema.
    """
    step = usable(registry, slots.STEPS, bindable) | references.ModelRef
    output = usable(registry, slots.OUTPUTS, bindable)
    name = Annotated[str, StringConstraints(pattern=f"^{outputs.NAME.pattern}$")]
    info = Fields.model_fields
    return create_model(
        "pipeline",
        __base__=Fields,
        __doc__=SUMMARY,
        parameters=(
            dict[str, parameters.ParameterFields],
            Field(None, description=info["parameters"].description),
        ),
        steps=(
            list[step],  # type: ignore[valid-type]
            Field(None, description=info["steps"].description),
        ),
        outputs=(
            dict[name, output],  # type: ignore[valid-type]
            Field(
                min_length=1,
                description=info["outputs"].description,
                json_schema_extra={"additionalProperties": False},
            ),
        ),
        providers=(
            providers_schema(registry),
            Field(None, description=info["providers"].description),
        ),
    )


def bindable(component: type[Component]) -> type[BaseModel]:
    """A component's schema model, its scalar options open to parameter bindings.

    Args:
        component: A component usable in a pipeline file.

    Returns:
        The model.
    """
    return with_bindings(with_use(component))


__all__ = ["FOLDER", "Fields", "build_pipeline", "pipeline_schema"]
