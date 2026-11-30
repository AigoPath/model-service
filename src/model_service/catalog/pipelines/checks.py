"""The load-time checks of a pipeline's steps, each reporting through the context.

- geometry: a tiling step takes `tile_size` and `mpp` from the model directly
  after it, and a value it was given must agree with that model;
- spacing: a gather can put back the tiles the split before it cuts;
- inputs: the slide, and what the steps read beside it.

The chain check, that each step takes the value the one before it gives, is
`chain.follow`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from components import Spacing
    from model_service.catalog.chain import Link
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
    options = step.tile_geometry()
    if options is None:
        return step
    given = {"tile_size": options.tile_size, "mpp": options.mpp}
    models = after[0].models() if after else ()
    taken = models[0].input.tile_geometry() if models else None
    if taken is None:
        unset = [key for key, value in given.items() if value is None]
        if unset:
            ctx.error(
                path,
                f"{step.label} leaves out `{', '.join(unset)}`, and no model "
                "right after it takes square tiles of fixed size at a known "
                "resolution to give them",
                "E.g. `tile_size: 256, mpp: 1.0`",
                "set `tile_size` and `mpp`",
            )
        return step
    wanted = {"tile_size": taken[0], "mpp": taken[1]}
    model_id = after[0].label
    for key, value in given.items():
        if value is not None and value != wanted[key]:
            ctx.error(
                (*path, key),
                f"`{value}`, but {model_id} right after it takes {wanted[key]}",
                f"The model's value, tile_size {taken[0]} and mpp {taken[1]}",
                f"remove `{key}`",
            )
    values = options.model_dump(exclude_unset=True) | wanted
    return step.with_geometry(values)


def spacing(
    ctx: ResolveContext, steps: Sequence[PipelineStep], links: Sequence[Link]
) -> None:
    """Check each gather can put back the tiles the split before it cuts.

    The problem is reported at the split, whose options set the tiles.

    Args:
        ctx: Collects errors.
        steps: The steps, geometry filled in.
        links: One link per step, as the chain check met it.
    """
    cut: tuple[Link, Spacing] | None = None
    for step, link in zip(steps, links, strict=True):
        for component in step.components():
            if (spaced := component.spacing()) is not None:
                cut = (link, spaced)
            elif (
                cut is not None
                and (problem := component.check_spacing(cut[1], link.incoming))
                is not None
            ):
                ctx.error(
                    cut[0].path,
                    problem.message,
                    problem.fits,
                    f"change the stride of {cut[0].label}",
                )


def inputs(steps: Iterable[PipelineStep]) -> dict[str, bool]:
    """The inputs a run gets: the slide, and what the steps declare.

    Args:
        steps: The pipeline's steps.

    Returns:
        Input name to whether a run must give it; a component that requires
        an input wins over one that only reads it.
    """
    declared = {"slide": True}
    for step in steps:
        for name, required in step.inputs().items():
            declared[name] = declared.get(name, False) or required
    return declared
