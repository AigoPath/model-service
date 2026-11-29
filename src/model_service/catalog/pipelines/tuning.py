"""Applying a caller's parameter values to a resolved pipeline.

Each value is written into the options bound to its parameter, which are
validated again. The load-time checks ran with the defaults, so a value that
changes what a component takes or gives, or what the run's inputs are, is
refused rather than left unchecked.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from model_service.catalog import chain
from model_service.catalog.chain import Link
from model_service.catalog.pipelines.parameters import InvalidParameters


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Chained
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.pipelines.declaration import Pipeline
    from model_service.catalog.pipelines.steps import PipelineStep


def apply(pipeline: Pipeline, values: Mapping[str, Any]) -> Pipeline:
    """The pipeline with the values written into the options bound to them.

    Args:
        pipeline: The pipeline.
        values: Parameter name to value.

    Returns:
        A new pipeline; the given one is unchanged.

    Raises:
        InvalidParameters: For a name that is not a parameter, a value a bound
            option refuses, or one that changes what a component takes or
            gives; the message names the parameters.
    """
    unknown = sorted(set(values) - set(pipeline.parameters))
    if unknown:
        raise InvalidParameters(
            f"unknown parameters of {pipeline.id}: {', '.join(unknown)}; "
            f"parameters: {', '.join(pipeline.parameters) or 'none'}"
        )
    options: dict[YamlPath, dict[str, tuple[str, Any]]] = {}
    for name, value in values.items():
        for binding in pipeline.parameters[name].bindings:
            options.setdefault(binding.path, {})[binding.option] = (name, value)
    refused: set[str] = set()

    def tuned[C: Chained](path: YamlPath, component: C) -> C:
        """The component with the values of the parameters bound to it.

        Args:
            path: Where the component sits in the file.
            component: A step, split or gather.

        Returns:
            A copy with the new options, or the component itself if no
            parameter of the call is bound to it.
        """
        mine = options.get(path)
        if not mine:
            return component
        changed = component.options.model_dump() | {
            option: value for option, (_, value) in mine.items()
        }
        try:
            return type(component)(type(component.options).model_validate(changed))
        except ValidationError as error:
            refused.update(
                mine[str(e["loc"][0])][0] for e in error.errors() if e["loc"]
            )
            return component

    def tuned_step(index: int, step: PipelineStep) -> PipelineStep:
        """The step with the values of the parameters bound to its component.

        Args:
            index: The step's position in the file.
            step: A component step or a model step.

        Returns:
            The tuned step.
        """
        return step.tuned(lambda component: tuned(("steps", index), component))

    steps = tuple(tuned_step(i, s) for i, s in enumerate(pipeline.steps))
    links = _links(steps)
    result = replace(
        pipeline,
        steps=steps,
        links=links,
        parameters={
            name: replace(p, value=values[name]) if name in values else p
            for name, p in pipeline.parameters.items()
        },
    )
    if refused:
        raise InvalidParameters(
            f"invalid parameters of {pipeline.id}: {', '.join(sorted(refused))}"
        )
    # What the load-time checks read of a step: its inputs and its contract.
    changed = {
        new.path
        for old_step, old, step, new in zip(
            pipeline.steps, pipeline.links, steps, links, strict=True
        )
        if (old_step.inputs(), old.contract) != (step.inputs(), new.contract)
    }
    if changed:
        names = sorted(
            name
            for name, p in pipeline.parameters.items()
            if name in values and any(b.path in changed for b in p.bindings)
        )
        raise InvalidParameters(
            f"invalid parameters of {pipeline.id}: {', '.join(names)}; the load-time "
            "checks passed for the defaults, but these values change what a "
            "component takes or gives"
        )
    return result


def _links(steps: tuple[PipelineStep, ...]) -> tuple[Link, ...]:
    """The steps' links after the load-time walk, without its checks.

    Args:
        steps: The tuned steps.

    Returns:
        One link per step, each after the value the one before gives.
    """
    links: list[Link] = []
    value = chain.SLIDE
    for i, step in enumerate(steps):
        links.append(Link.of(("steps", i), step, value))
        value = links[-1].outgoing
    return tuple(links)
