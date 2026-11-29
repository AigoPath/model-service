"""The chain check: each step takes the value the one before it gives.

A pipeline is a chain (the slide, steps, outputs) and so is a model (`input:`,
`pre:`, the weights, `post:`, `output:`). Each link declares the value it
takes and gives; the check follows the value from the start, fills in the
sizes it learns, and reports the first link that takes something else, naming
both ends: type, dtype, shape, item count and resolution. A link may also
refuse a value it takes, with a reason of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from components import Problem, Value
from model_service.catalog.errors import render_path


if TYPE_CHECKING:
    from collections.abc import Sequence

    from components import Component
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath


SLIDE = Value("slide", "object", (), "one")
"""The value a pipeline starts from: the run's slide, one item."""


@dataclass(frozen=True)
class Link:
    """One link of a chain.

    Attributes:
        path: Where it is in the file.
        label: How errors name it, e.g. "`normalize`" or "model `virchow2`".
        takes: The value it takes, its options filled in.
        gives: The value it gives, its options filled in; ignored for an output.
        component: The component, whose `hint()` is asked first; None for a
            model step.
        refusal: Why the link cannot work on the value it follows even when it
            fits `takes`; None if it can.
    """

    path: YamlPath
    label: str
    takes: Value
    gives: Value
    component: Component | None = None
    refusal: str | None = None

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
    """

    value: Value
    giver: str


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
        end = End(link.gives.given(link.takes, end.value), link.named)
    return end


def takes(ctx: ResolveContext, link: Link, end: End) -> bool:
    """Check one link takes the value at the end of the chain so far.

    Args:
        ctx: Collects errors.
        link: The link, e.g. a step or an output.
        end: The value it would take and who gives it.

    Returns:
        True if it fits and is not refused; False after reporting why not.
    """
    if not link.takes.fits(end.value):
        _mismatch(ctx, link, end)
        return False
    if link.refusal is None:
        return True
    problem = Problem(
        "refused",
        f"{link.label} cannot follow {end.giver}: {link.refusal}",
        f"A value {link.takes}",
        {"takes": str(link.takes), "given": str(end.value)},
    )
    own = link.component.hint(problem) if link.component is not None else None
    ctx.error(link.path, problem.message, problem.fits, own or "change the options")
    return False


def _mismatch(ctx: ResolveContext, link: Link, end: End) -> None:
    """Report a link that takes another value than the one before it gives.

    Args:
        ctx: Collects errors.
        link: The link.
        end: The value it was given and who gives it.
    """
    counts = (
        f"; it takes {_count(link.takes)}, the value is {_count(end.value)}"
        if link.takes.count != end.value.count
        else ""
    )
    problem = Problem(
        "value_mismatch",
        f"{link.label} takes {link.takes}{_origin(link.takes)}, but {end.giver} "
        f"gives {end.value}{_origin(end.value)}{counts}",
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


def _count(value: Value) -> str:
    """A value's item count in words.

    Args:
        value: The value.

    Returns:
        `one item` or `many items`.
    """
    return "one item" if value.count == "one" else "many items"


def _origin(value: Value) -> str:
    """Where a value's sizes came from, in parentheses, if known.

    Args:
        value: The value.

    Returns:
        ` (<origin>)`, or an empty string.
    """
    return f" ({value.origin})" if value.origin else ""
