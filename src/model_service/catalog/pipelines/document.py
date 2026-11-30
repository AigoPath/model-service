"""Pipeline files: resolving one with every load-time check, and their schema.

A pipeline file lists steps (which may call models) and the name of its
output. One value flows through it: it starts as the run's slide, each step
takes the value the one before gives, and the last, one item, is written as
the output's file. The `parameters` block lists what callers may change;
options bind to a parameter
with `{parameter: <name>}`:

```yaml
summary: Scores each tile of a prostate slide into a heatmap.
parameters:
  stride_fraction: {default: 0.5}
steps:
  - {use: tiles, stride_fraction: {parameter: stride_fraction}}
  - {model: prostate-classifier-1}
  - {use: stitch}
output: heatmap
```
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model

from components import NAME, slots
from model_service.catalog import chain
from model_service.catalog.errors import CatalogInvalid
from model_service.catalog.pipelines import checks, output, parameters, references
from model_service.catalog.pipelines.declaration import Pipeline
from model_service.catalog.pipelines.parameters import ParameterFields, ParameterName
from model_service.catalog.pipelines.section import providers_schema, resolve_offers
from model_service.catalog.schema import usable, with_bindings, with_use


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from components import Component
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.pipelines.section import PipelineSection
    from model_service.registry import Registry


FOLDER = "pipelines"
SUMMARY = "Pipeline files: steps (which may call models) and the output's name."
OutputName = Annotated[str, StringConstraints(pattern=f"^{NAME.pattern}$")]


class Fields(BaseModel):
    """Every top-level key of a pipeline file.

    The component keys are resolved through the registry; here they are only
    listed so a misspelt key names every key that fits.

    Attributes:
        summary: One line saying what the pipeline does.
        parameters: What callers may change: `{<name>: {default: …}}`.
        steps: Steps, in order.
        output: The output's name.
        providers: How the pipeline is offered beyond the public API, e.g. in EMPAIA.
    """

    model_config = ConfigDict(extra="forbid")

    summary: str = Field("", description="One line saying what the pipeline does.")
    parameters: dict[ParameterName, ParameterFields] = Field(
        default_factory=dict,
        description="What callers may change: `{<name>: {default: <value>}}`. "
        "An option binds to one with `{parameter: <name>}`.",
    )
    steps: Any = Field(
        None,
        description="Steps in order: `{use: <component>, …}` or `{model: <id>}`. "
        "The first step takes the run's slide.",
    )
    output: OutputName = Field(
        description="The pipeline's output name in snake_case, e.g. `heatmap`. "
        "The last step gives it: one item whose value type has a data format, "
        "as a `stitch` or a `stack` makes."
    )
    providers: Any = Field(
        None, description="How the pipeline is offered: `{empaia: {…}}` for an app."
    )


def build_pipeline(
    document: dict[str, Any],
    ctx: ResolveContext,
    values: Mapping[str, Any] | None = None,
) -> Pipeline | None:
    """Resolve the steps of one pipeline file and run every load-time check.

    Args:
        document: The pipeline file after the environment's patch.
        ctx: Resolves components and models and collects errors.
        values: A caller's value for a parameter, bound in place of its
            default; every check runs on it.

    Returns:
        The `Pipeline`, or None if anything failed.
    """
    fields = ctx.fields(Fields, document)
    binder = parameters.Binder(ctx, fields.parameters if fields else None, values)
    steps = references.steps(ctx.binding(binder), document.get("steps"))
    declared = binder.parameters()
    if fields is None or declared is None or steps is None or ctx.errors:
        return None
    filled = checks.fill_geometry(ctx, steps)
    walk = chain.follow(ctx, chain.End(chain.SLIDE, "the run's slide"), "steps", filled)
    if ctx.errors or walk is None:
        return None
    checks.spacing(ctx, filled, walk.links)
    checked = output.check(ctx, fields.output, walk.end)
    if ctx.errors or checked is None:
        return None
    pipeline = Pipeline(
        id=ctx.document_id,
        summary=fields.summary,
        parameters=declared,
        steps=tuple(filled),
        links=walk.links,
        output=checked,
        inputs=checks.inputs(filled),
        declaration=document,
        reload=lambda again: resolve_pipeline(document, ctx.fresh(), again),
    )
    offers = resolve_offers(ctx, document.get("providers"), pipeline)
    if ctx.errors:
        return None
    return replace(pipeline, offers=offers)


def resolve_pipeline(
    document: dict[str, Any],
    ctx: ResolveContext,
    values: Mapping[str, Any] | None = None,
) -> Pipeline:
    """`build_pipeline`, raising what it found.

    Args:
        document: The pipeline file after the environment's patch.
        ctx: Resolves components and models and collects errors.
        values: A caller's value for a parameter, bound in place of its default.

    Returns:
        The `Pipeline`.

    Raises:
        CatalogInvalid: With every error found.
    """
    pipeline = build_pipeline(document, ctx, values)
    if ctx.errors or pipeline is None:
        raise CatalogInvalid(ctx.errors)
    return pipeline


def pipeline_schema(
    registry: Registry, sections: Sequence[PipelineSection[Any]] = ()
) -> type[BaseModel]:
    """A pipeline file, with the steps and the `providers:` keys there are.

    Args:
        registry: The components files may name.
        sections: The keys `providers:` may hold.

    Returns:
        The file's model, for its JSON Schema.
    """
    step = usable(registry, slots.STEPS, bindable) | references.ModelRef
    info = Fields.model_fields
    return create_model(
        "pipeline",
        __base__=Fields,
        __doc__=SUMMARY,
        steps=(
            list[step],  # type: ignore[valid-type]
            Field(None, description=info["steps"].description),
        ),
        providers=(
            providers_schema(registry, sections),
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


__all__ = ["FOLDER", "Fields", "build_pipeline", "pipeline_schema", "resolve_pipeline"]
