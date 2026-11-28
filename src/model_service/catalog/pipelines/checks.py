"""The load-time checks of a pipeline, each reporting through the context.

- geometry: the source takes `tile_size`/`mpp` from the first model step that
  takes tiles;
- the chain: each step takes the value the one before it gives, and each sink
  the last one; a head comes right after the model it takes from;
- the context and frame fields sinks read;
- per-run settings, one flat name each;
- one sink per output name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from components import (
    Problem,
    Source,
    TileGeometryOptions,
    per_run_fields,
    slots,
)
from model_service.catalog import chain
from model_service.catalog.errors import render_path
from model_service.catalog.models import TileInput
from model_service.catalog.pipelines.model_step import ModelStep


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from components import Component, Sink, Value
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.pipelines.declaration import PipelineStep


def fill_geometry(
    ctx: ResolveContext, source: Source, steps: Sequence[PipelineStep]
) -> Source:
    """Give the source the tile geometry of the first model step that takes tiles.

    A conflicting value is reported and replaced by the model's, so the
    chain check doesn't report the same mistake again.

    Args:
        ctx: Collects errors.
        source: The source as the file gives it.
        steps: The resolved steps.

    Returns:
        The source with that model's `tile_size` and `mpp`; as given if its
        options aren't `TileGeometryOptions` or no model step takes tiles.
    """
    models = [
        (s.model.id, s.model.input)
        for s in steps
        if isinstance(s, ModelStep) and isinstance(s.model.input, TileInput)
    ]
    if not isinstance(source.options, TileGeometryOptions):
        return source
    given = {"tile_size": source.options.tile_size, "mpp": source.options.mpp}
    if not models:
        if None in given.values():
            problem = Problem(
                "missing_geometry",
                "a model-free pipeline must set `tile_size` and `mpp`",
                f"E.g. `source: {{use: {source.name}, tile_size: 256, mpp: 1.0}}`",
                {"option": "tile_size"},
            )
            _report(ctx, ("source",), source, problem, "set `tile_size` and `mpp`")
        return source
    model_id, tiles = models[0]
    wanted = {"tile_size": tiles.tile_size, "mpp": tiles.mpp}
    for key, value in given.items():
        if value is not None and value != wanted[key]:
            problem = Problem(
                "geometry_conflict",
                f"`{value}`, but model step `{model_id}` takes {wanted[key]}",
                "The first model step's value",
                {"option": key},
            )
            _report(ctx, ("source", key), source, problem, f"remove `{key}`")
    options = source.options.model_dump(exclude_unset=True) | wanted
    return cast("Source", source.from_options(options))


def check_chain(
    ctx: ResolveContext,
    source: Source,
    steps: Sequence[PipelineStep],
    sinks: Sequence[Sink],
) -> chain.End | None:
    """Check each step takes what the one before it gives, and each sink the last.

    Also checks the context and frame fields each sink reads.

    Args:
        ctx: Collects errors.
        source: The source, geometry filled in.
        steps: The resolved steps.
        sinks: The resolved sinks.

    Returns:
        The value reaching the sinks and the model that produced it, or None
        after an error.
    """
    gives = source.gives.resolve(source.options)
    start = chain.End(gives, f"`{source.name}` at source")
    if not chain.takes(
        ctx, chain.Link(("source",), f"`{source.name}`", gives, gives), start
    ):
        return None
    end = chain.follow(ctx, start, [_link(i, step) for i, step in enumerate(steps)])
    if end is None:
        return None
    ok = True
    for i, sink in enumerate(sinks):
        path: YamlPath = ("sinks", i)
        takes = sink.takes.resolve(sink.options)
        link = chain.Link(path, f"`{sink.name}`", takes, takes, sink)
        ok = chain.takes(ctx, link, end) and ok
        if (problem := sink.check(end.value, end.model)) is not None:
            _report(ctx, path, sink, problem, "use a sink that fits the value")
            ok = False
        ok = (
            _check_fields(
                ctx, path, sink, source, "context", sink.context_reads, _context
            )
            and ok
        )
        ok = (
            _check_fields(ctx, path, sink, source, "frame", sink.frame_reads, _frame)
            and ok
        )
    return end if ok else None


def check_settings(
    ctx: ResolveContext,
    source: Source,
    steps: Sequence[PipelineStep],
    sinks: Sequence[Sink],
) -> None:
    """Refuse two components offering a per-run setting of the same name.

    Args:
        ctx: Collects errors.
        source: The source.
        steps: The resolved steps.
        sinks: The resolved sinks.
    """
    placed: list[tuple[YamlPath, Component]] = [(("source",), source)]
    placed += [
        (("steps", i), s) for i, s in enumerate(steps) if not isinstance(s, ModelStep)
    ]
    placed += [(("sinks", i), s) for i, s in enumerate(sinks)]
    owners: dict[str, tuple[YamlPath, Component]] = {}
    for path, component in placed:
        for name in sorted(per_run_fields(type(component.options))):
            if name in owners:
                first_path, first = owners[name]
                where = render_path(first_path)
                ctx.error(
                    path,
                    f"per-run setting `{name}` of `{component.name}` is also a "
                    f"setting of `{first.name}` at {where}",
                    "Settings are flat names, one per pipeline",
                    "drop one of the two components or use another in its place",
                )
            else:
                owners[name] = (path, component)


def check_outputs(ctx: ResolveContext, sinks: Sequence[Sink]) -> None:
    """Refuse two sinks writing the same output.

    Args:
        ctx: Collects errors.
        sinks: The resolved sinks.
    """
    seen: dict[str, int] = {}
    for i, sink in enumerate(sinks):
        output = sink.options.output
        if output in seen:
            ctx.error(
                ("sinks", i, "output"),
                f"output `{output}` is also written by sinks[{seen[output]}]",
                "One sink per output name",
                "rename one `output:`",
            )
        seen.setdefault(output, i)


def _link(index: int, step: PipelineStep) -> chain.Link:
    """A pipeline step as a link of the chain.

    Args:
        index: Its place in `steps:`.
        step: A model step or a component step.

    Returns:
        The link; a head's link names the model that must come right before it.
    """
    path: YamlPath = ("steps", index)
    if isinstance(step, ModelStep):
        model = step.model
        return chain.Link(
            path,
            step.label,
            model.takes,
            model.gives,
            model=model,
            after=model.input.takes_from,
        )
    return chain.Link(
        path,
        f"`{step.name}`",
        step.takes.resolve(step.options),
        step.gives.resolve(step.options),
        step,
    )


def _context(source: type[Source] | Source) -> Mapping[str, Value]:
    """The per-tile context fields a source gives.

    Args:
        source: A source or its class.

    Returns:
        Field name to type.
    """
    return source.context


def _frame(source: type[Source] | Source) -> Mapping[str, Value]:
    """The frame fields a source gives.

    Args:
        source: A source or its class.

    Returns:
        Field name to type.
    """
    return source.frame


def _check_fields(
    ctx: ResolveContext,
    path: YamlPath,
    sink: Sink,
    source: Source,
    noun: str,
    reads: frozenset[str],
    fields_of: Callable[[type[Source] | Source], Mapping[str, Value]],
) -> bool:
    """Report fields a sink reads that the source doesn't give.

    Args:
        ctx: Collects errors.
        path: Where the sink is in the file.
        sink: The sink.
        source: The pipeline's source.
        noun: What the fields are called in the error, `context` or `frame`.
        reads: The fields the sink reads.
        fields_of: The fields of that kind a source gives.

    Returns:
        True if the source gives every field.
    """
    given = fields_of(source)
    missing = sorted(reads - given.keys())
    if not missing:
        return True
    givers = [
        c.name
        for c in ctx.registry.usable_in(slots.SOURCE)
        if issubclass(c, Source) and reads <= fields_of(c).keys()
    ]
    problem = Problem(
        f"missing_{noun}_fields",
        f"`{sink.name}` reads {noun} fields {', '.join(missing)}, which "
        f"`{source.name}` doesn't give",
        f"{noun.capitalize()} fields of `{source.name}`: "
        f"{', '.join(sorted(given)) or 'none'}",
        {"fields": missing},
    )
    example = f", e.g. {', '.join(givers)}" if givers else ""
    _report(ctx, path, sink, problem, f"use a source that gives them{example}")
    return False


def _report(
    ctx: ResolveContext, path: YamlPath, component: Any, problem: Problem, hint: str
) -> None:
    """Record a problem with the component's own hint, else `hint`.

    Args:
        ctx: Collects errors.
        path: Where the component is in the file.
        component: The component, whose `hint()` is asked first.
        problem: The failed check.
        hint: The fallback hint.
    """
    own = component.hint(problem) if hasattr(component, "hint") else None
    ctx.error(path, problem.message, problem.fits, own or hint)
