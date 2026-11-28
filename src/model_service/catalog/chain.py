"""The chain check: each step takes the value the one before it gives.

A pipeline is a chain (source, steps, sinks) and so is a model (`input:`,
`pre:`, the weights, `post:`, `output:`). Each link declares the value it
takes and gives; the check follows the value from the start, fills in the
sizes it learns, and reports the first link that takes something else, naming
both ends. Only tile granularity runs today, so a link that takes or gives
one value per slide is refused as not supported yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from components import Problem
from model_service.catalog.errors import render_path


if TYPE_CHECKING:
    from collections.abc import Sequence

    from components import Component, Value
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.models import Model


SUPPORTED = "tile"


@dataclass(frozen=True)
class Link:
    """One link of a chain.

    Attributes:
        path: Where it is in the file.
        label: How errors name it, e.g. "`normalize`" or "model `virchow2`".
        takes: The value it takes, its options filled in.
        gives: The value it gives, its options filled in; ignored for a sink.
        component: The component, whose `hint()` is asked first; None for a
            model step or a source.
        model: The model a model step calls.
        after: The model that must give the value right before it, for a head.
    """

    path: YamlPath
    label: str
    takes: Value
    gives: Value
    component: Component | None = None
    model: Model | None = None
    after: str | None = None

    @property
    def named(self) -> str:
        """How errors name it as the giver of a value, with its place."""
        return f"{self.label} at {render_path(self.path)}"


@dataclass(frozen=True)
class End:
    """Where a chain ends up.

    Attributes:
        value: The value the last link gives, with every size known so far.
        giver: The link that gives it, as errors name it.
        model: The model that produced it: the last model step's, kept
            through component steps; None if no model step came before.
        last_model: The model of the link that gives it, if that link is a
            model step; what a head must come right after.
    """

    value: Value
    giver: str
    model: Model | None = None
    last_model: Model | None = None


def follow(ctx: ResolveContext, start: End, links: Sequence[Link]) -> End | None:
    """Follow the value through the links, reporting the first that doesn't fit.

    Args:
        ctx: Collects errors.
        start: The first value and who gives it.
        links: The links, in order.

    Returns:
        The end of the chain, or None after an error.
    """
    end = start
    for link in links:
        if not takes(ctx, link, end):
            return None
        end = End(
            link.gives.given(link.takes, end.value),
            link.named,
            link.model or end.model,
            link.model,
        )
    return end


def takes(ctx: ResolveContext, link: Link, end: End) -> bool:
    """Check one link takes the value at the end of the chain so far.

    Args:
        ctx: Collects errors.
        link: The link, e.g. a step or a sink.
        end: The value it would take and who gives it.

    Returns:
        True if it fits; False after reporting why not.
    """
    for what, value in (("takes", link.takes), ("gives", link.gives)):
        if value.granularity != SUPPORTED:
            ctx.error(
                link.path,
                f"{link.label} {what} {value}: only values per tile are supported yet",
                "A component that takes and gives one value per tile",
                "use a tile component; steps that gather tiles into a slide "
                "value, slide-level models and tiling from a slide value are "
                "future work",
            )
            return False
    after = end.last_model
    if link.after is not None and (after is None or after.id != link.after):
        ctx.error(
            link.path,
            f"{link.label} takes {link.takes} from `{link.after}`, but "
            f"{end.giver} gives {end.value}",
            f"`{{model: {link.after}}}` right before it",
            f"put `{{model: {link.after}}}` right before it",
        )
        return False
    if link.takes.fits(end.value):
        return True
    problem = Problem(
        "value_mismatch",
        f"{link.label} takes {link.takes}{_origin(link.takes)}, but {end.giver} "
        f"gives {end.value}{_origin(end.value)}",
        f"A value {link.takes}",
        {"takes": str(link.takes), "given": str(end.value)},
    )
    own = link.component.hint(problem) if link.component is not None else None
    ctx.error(
        link.path,
        problem.message,
        problem.fits,
        own
        or f"pick a component that takes {end.value}, or put a step before it "
        f"that gives {link.takes}",
    )
    return False


def _origin(value: Value) -> str:
    """Where a value's sizes came from, in parentheses, if known.

    Args:
        value: The value.

    Returns:
        ` (<origin>)`, or an empty string.
    """
    return f" ({value.origin})" if value.origin else ""
