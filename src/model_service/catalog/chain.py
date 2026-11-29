"""The chain check: each step takes the value the one before it gives.

A pipeline is a chain (the slide, then steps) and so is a model (`input:`,
`pre:`, the weights, `post:`, `output:`). Each link declares the value it
takes and gives; the check follows the value from the start, fills in the
sizes it learns, and reports the first link that takes something else, naming
both ends: type, dtype, shape, item count and resolution. A link may also
refuse a value it takes, with a reason of its own.

`follow` is the one walk. It keeps each `Link` it meets, with the value before
it and its contract there, so a pipeline records them and the runner builds its
stages from them without checking again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from components import Problem, Value
from model_service.catalog.errors import render_path


if TYPE_CHECKING:
    from collections.abc import Sequence

    from components import Contract
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath


SLIDE = Value("slide", "object", (), "one")
"""The value a pipeline starts from: the run's slide, one item."""


class Linkable(Protocol):
    """What sits in a chain: a component, or a pipeline step."""

    @property
    def label(self) -> str:
        """How errors name it, e.g. "`normalize`" or "model `virchow2`"."""
        ...

    def link(self, incoming: Value) -> Contract:
        """What it takes and gives after the value `incoming`.

        Args:
            incoming: The value at the end of the chain so far.
        """
        ...

    def hint(self, problem: Problem) -> str | None:
        """How to fix a problem with its use, or None for the generic hint.

        Args:
            problem: The failed check.
        """
        ...


@dataclass(frozen=True)
class Link:
    """One link of a chain, as the walk met it.

    Attributes:
        path: Where it is in the file.
        source: The component or step.
        incoming: The value at the end of the chain before it, with every size
            known so far.
        contract: What it takes and gives after `incoming`; it may refuse a
            value it takes, with a reason of its own.
    """

    path: YamlPath
    source: Linkable
    incoming: Value
    contract: Contract

    @classmethod
    def of(cls, path: YamlPath, source: Linkable, incoming: Value) -> Link:
        """The link of a component or step placed after `incoming`.

        Args:
            path: Where it is in the file.
            source: The component or step.
            incoming: The value at the end of the chain so far.

        Returns:
            The link.
        """
        return cls(path, source, incoming, source.link(incoming))

    @property
    def label(self) -> str:
        """How errors name it, e.g. "`normalize`" or "model `virchow2`"."""
        return self.source.label

    @property
    def named(self) -> str:
        """How errors name it as the giver of a value, with its place."""
        return f"{self.label} at {render_path(self.path)}"

    @property
    def outgoing(self) -> Value:
        """The value it gives, with every size the chain knows."""
        return self.contract.gives.given(self.contract.takes, self.incoming)

    def hint(self, problem: Problem, fallback: str) -> str:
        """How to fix a problem with it: its own hint, else `fallback`.

        Args:
            problem: The failed check.
            fallback: The generic hint.

        Returns:
            One sentence.
        """
        return self.source.hint(problem) or fallback


@dataclass(frozen=True)
class End:
    """Where a chain ends up.

    Attributes:
        value: The value the last link gives, with every size known so far.
        giver: The link that gives it, as errors name it.
    """

    value: Value
    giver: str


@dataclass(frozen=True)
class Walk:
    """A chain that holds.

    Attributes:
        links: One link per step, in order.
        end: Where it ends.
    """

    links: tuple[Link, ...]
    end: End


def follow(
    ctx: ResolveContext, start: End, key: str, sources: Sequence[Linkable]
) -> Walk | None:
    """Follow the value through the chain, reporting the first link that doesn't fit.

    Args:
        ctx: Collects errors.
        start: The first value and who gives it.
        key: The file key holding the sources, e.g. `steps`.
        sources: The components or steps, in order.

    Returns:
        The walk, or None after an error.
    """
    end = start
    links: list[Link] = []
    for i, source in enumerate(sources):
        link = Link.of((key, i), source, end.value)
        if not takes(ctx, link, end):
            return None
        links.append(link)
        end = End(link.outgoing, link.named)
    return Walk(tuple(links), end)


def takes(ctx: ResolveContext, link: Link, end: End) -> bool:
    """Check one link takes the value at the end of the chain so far.

    Args:
        ctx: Collects errors.
        link: The link, e.g. a step.
        end: The value it would take and who gives it.

    Returns:
        True if it fits and is not refused; False after reporting why not.
    """
    wanted = link.contract.takes
    if not wanted.fits(end.value):
        _mismatch(ctx, link, end)
        return False
    if link.contract.refusal is None:
        return True
    problem = Problem(
        "refused",
        f"{link.label} cannot follow {end.giver}: {link.contract.refusal}",
        f"A value {wanted}",
        {"takes": str(wanted), "given": str(end.value)},
    )
    ctx.error(
        link.path,
        problem.message,
        problem.fits,
        link.hint(problem, "change the options"),
    )
    return False


def _mismatch(ctx: ResolveContext, link: Link, end: End) -> None:
    """Report a link that takes another value than the one before it gives.

    Args:
        ctx: Collects errors.
        link: The link.
        end: The value it was given and who gives it.
    """
    wanted = link.contract.takes
    counts = (
        f"; it takes {_count(wanted)}, the value is {_count(end.value)}"
        if wanted.count != end.value.count
        else ""
    )
    problem = Problem(
        "value_mismatch",
        f"{link.label} takes {wanted}{_origin(wanted)}, but {end.giver} "
        f"gives {end.value}{_origin(end.value)}{counts}",
        f"A value {wanted}",
        {"takes": str(wanted), "given": str(end.value)},
    )
    ctx.error(
        link.path,
        problem.message,
        problem.fits,
        link.hint(
            problem,
            f"pick a component that takes {end.value}, or put a step before it "
            f"that gives {wanted}",
        ),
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
