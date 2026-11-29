"""The load-time checks of a pipeline's steps, each reporting through the context.

- geometry: a tiling step takes `tile_size` and `mpp` from the model directly
  after it, and a value it was given must agree with that model;
- the chain: each step takes the value the one before it gives, starting from
  the run's slide, and each output takes the last;
- inputs: the slide, and what the components read beside it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from components import Problem
from model_service.catalog import chain


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from components import Component
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.pipelines.steps import PipelineStep


def fill_geometry(
    ctx: ResolveContext, steps: Sequence[PipelineStep]
) -> list[PipelineStep]:
    """Give each tiling step the tile geometry of the model directly after it.

    A tiling step leaves `tile_size` or `mpp` out to take them from the model
    right after it, which must take square tiles of fixed size at a known
    resolution. With another step in between, or no such model, the values are
    required, and a value given must equal the model's. A conflict is
    reported and replaced by the model's value, so the chain check doesn't
    report the same mistake again.

    Args:
        ctx: Collects errors.
        steps: The resolved steps.

    Returns:
        The steps, each tiling step with its geometry filled in; the others as
        they are.
    """
    return [
        _filled(ctx, ("steps", i), step, steps[i + 1 :]) for i, step in enumerate(steps)
    ]


def _filled(
    ctx: ResolveContext,
    path: YamlPath,
    step: PipelineStep,
    after: Sequence[PipelineStep],
) -> PipelineStep:
    """One step with its tile geometry filled in, if it cuts tiles.

    Args:
        ctx: Collects errors.
        path: Where the step is in the file.
        step: The step.
        after: The steps after it, in order.

    Returns:
        The step with the geometry of the next step's model, or as it is.
    """
    options = step.geometry()
    if options is None or step.component is None:
        return step
    given = {"tile_size": options.tile_size, "mpp": options.mpp}
    taken = after[0].takes_tiles() if after else None
    if taken is None:
        unset = [key for key, value in given.items() if value is None]
        if unset:
            _report(
                ctx,
                path,
                step.component,
                Problem(
                    "missing_geometry",
                    f"`{step.component.name}` leaves out `{', '.join(unset)}`, "
                    f"but {_why_not_inferred(after)}",
                    f"E.g. `{{use: {step.component.name}, tile_size: 256, mpp: 1.0}}`",
                    {"option": unset[0]},
                ),
                "set `tile_size` and `mpp`",
            )
        return step
    wanted = {"tile_size": taken[0], "mpp": taken[1]}
    model_id = after[0].label
    for key, value in given.items():
        if value is not None and value != wanted[key]:
            _report(
                ctx,
                (*path, key),
                step.component,
                Problem(
                    "geometry_conflict",
                    f"`{value}`, but {model_id} right after it takes {wanted[key]}",
                    f"The model's value, tile_size {taken[0]} and mpp {taken[1]}",
                    {"option": key},
                ),
                f"remove `{key}`",
            )
    values = options.model_dump(exclude_unset=True) | wanted
    return step.tuned(lambda component: component.from_options(values))


def _why_not_inferred(after: Sequence[PipelineStep]) -> str:
    """Why the model after a tiling step cannot give it its geometry.

    Args:
        after: The steps after the tiling step.

    Returns:
        A clause for the error: no step follows, another sits in between, or
        the next model's input is not a square tile.
    """
    if not after:
        return "no model follows it to take them from"
    if after[0].model is not None:
        return (
            f"{after[0].label} right after it takes no square tile of fixed "
            "size at a known resolution"
        )
    later = next((s for s in after if s.model is not None), None)
    between = f"{after[0].label} sits right after it"
    if later is None:
        return f"{between} and no model follows"
    return f"{between}, between it and {later.label}; only the model directly after takes part"


def check_chain(ctx: ResolveContext, steps: Sequence[PipelineStep]) -> chain.End | None:
    """Check each step takes what the one before it gives, from the slide on.

    Args:
        ctx: Collects errors.
        steps: The resolved steps, geometry filled in.

    Returns:
        The value reaching the outputs, or None after an error.
    """
    end = chain.End(chain.SLIDE, "the run's slide")
    for i, step in enumerate(steps):
        link = step.link(("steps", i), end.value)
        if not chain.takes(ctx, link, end):
            return None
        end = chain.End(link.gives.given(link.takes, end.value), link.named)
    return end


def inputs(components: Iterable[Component]) -> dict[str, bool]:
    """The inputs a run gets: the slide, and what the components declare.

    Args:
        components: Every component of the pipeline, steps and outputs.

    Returns:
        Input name to whether a run must give it; a component that requires
        an input wins over one that only reads it.
    """
    declared = {"slide": True}
    for component in components:
        for name, required in component.inputs().items():
            declared[name] = declared.get(name, False) or required
    return declared


def _report(
    ctx: ResolveContext,
    path: YamlPath,
    component: Component,
    problem: Problem,
    hint: str,
) -> None:
    """Record a problem with the component's own hint, else `hint`.

    Args:
        ctx: Collects errors.
        path: Where the component is in the file.
        component: The component, whose `hint()` is asked first.
        problem: The failed check.
        hint: The fallback hint.
    """
    ctx.error(path, problem.message, problem.fits, component.hint(problem) or hint)
