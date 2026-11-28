"""Chained: what a pipeline's steps and outputs share.

A pipeline is one chain through which a value flows: each component takes the
value before it and gives the next. The kinds that sit in the chain are the
step (a map: one item in, one out), the split (one item to many), the gather
(many to one) and the output (the final value to a file). Each answers for its
own item count in `link`, so the catalog checks a chain without asking which
kind is which.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol

from components._kinds.component import Component
from components._kinds.slot import Slot


if TYPE_CHECKING:
    from components._kinds.gather import Gather
    from components._kinds.output import Output
    from components._kinds.split import Split
    from components._kinds.step import Step
    from components._kinds.values import Value


@dataclass(frozen=True)
class Contract:
    """What a component takes and gives where it sits in a chain.

    Attributes:
        takes: The value it takes, options filled in.
        gives: The value it gives, options filled in.
        refusal: Why it cannot work on the value it was linked to even when
            the value fits `takes`, as one sentence; None if it can.
    """

    takes: Value
    gives: Value
    refusal: str | None = None


class ChainVisitor(Protocol):
    """What walks a chain and treats each kind of link in its own way.

    A link calls the method of its own kind, so the walker never asks which
    kind it holds; a stage compiler is one.
    """

    def step(self, step: Step) -> None:
        """Take a map step.

        Args:
            step: The step.
        """
        ...

    def split(self, split: Split) -> None:
        """Take a split.

        Args:
            split: The split.
        """
        ...

    def gather(self, gather: Gather) -> None:
        """Take a gather.

        Args:
            gather: The gather.
        """
        ...

    def output(self, output: Output) -> None:
        """Take an output.

        Args:
            output: The output.
        """
        ...


class Chained(Component):
    """A component in a pipeline's chain: it takes a value and gives one.

    Attributes:
        takes: The value it takes.
        gives: The value it gives; an output's is what it writes.
    """

    declares: ClassVar[tuple[str, ...]] = ("takes", "gives")
    takes: ClassVar[Value]
    gives: ClassVar[Value]

    @abstractmethod
    def accept(self, visitor: ChainVisitor) -> None:
        """Hand this link to the visitor's method for its kind.

        Args:
            visitor: What walks the chain.
        """

    def link(self, incoming: Value) -> Contract:
        """What this component takes and gives after the value `incoming`.

        The default is the declared values with the options filled in, which
        is right for a component whose declaration states its item counts.
        One whose declaration depends on what it follows overrides it.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract the chain check compares with `incoming`.
        """
        return Contract(
            self.takes.resolve(self.options), self.gives.resolve(self.options)
        )


STEPS: Slot[Chained] = Slot("pipeline", "steps", Chained, what="step, split or gather")
OUTPUTS: Slot[Chained] = Slot("pipeline", "outputs", Chained, what="output or gather")
