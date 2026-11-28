"""A compiled plan: the stages of one run, each ended by a gather.

A pipeline is one chain through which a value flows: maps, splits and gathers
in a list, then outputs. The plan cuts the list into stages at the gathers. A
stage starts from one item (the slide, or what the gather before it made),
maps it, optionally splits it into many, streams the many through more maps,
and ends in a gather or in the outputs. A stage has at most one split, because
a split takes one item and the value after it is many; the gather that ends
the stage makes it one again. A gather that is only an output is not a
boundary, and one that ends the list is not followed by an empty stage.

`PlanBuilder` follows the value along the chain, checks each link takes it, and
sorts each link by its kind through the `ChainVisitor` the kinds answer to. A
plan holds component instances, which keep state while they run, so a plan is
built for one run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

from components import Value
from model_service.pipeline_runner.mappers import (
    ComponentMapper,
    Mapper,
    ModelMapper,
)
from model_service.pipeline_runner.writers import GatherWriter, OutputWriter, Writer


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from components import Chained, Contract, Gather, Output, Split, Step
    from model_service.catalog.models import Model
    from model_service.pipeline_runner.models import ModelHandle


SLIDE = Value("slide", "object", (), "one")


@dataclass(frozen=True)
class Cutting:
    """The split of a stage.

    Attributes:
        split: The component.
        takes: The value it cuts, with every size the chain knows.
    """

    split: Split
    takes: Value


@dataclass(frozen=True)
class Gathering:
    """The gather that ends a stage.

    Attributes:
        gather: The component.
        takes: The value it collects, with every size the chain knows.
    """

    gather: Gather
    takes: Value


@dataclass(frozen=True)
class Stage:
    """One stage: maps on the starting item, a split, maps on its pieces, a gather.

    Attributes:
        head: Maps of the one starting item, before the split.
        cutting: The split, or None if the stage maps one item throughout.
        tail: Maps of each piece the split cut.
        gathering: The gather that ends the stage, or None for the last stage
            when it feeds the outputs.
    """

    head: tuple[Mapper, ...] = ()
    cutting: Cutting | None = None
    tail: tuple[Mapper, ...] = ()
    gathering: Gathering | None = None

    @property
    def batch_size(self) -> int:
        """The largest batch any model of the stage wants in flight."""
        return max((m.batch_size for m in self.tail), default=1)

    @property
    def producer_meta(self) -> dict[str, Any]:
        """What the maps of each piece add to its metadata, even to a piece never made."""
        meta: dict[str, Any] = {}
        for mapper in self.tail:
            meta.update(mapper.meta)
        return meta

    def is_empty(self) -> bool:
        """Whether the stage has nothing in it."""
        return not (self.head or self.cutting or self.tail or self.gathering)


@dataclass(frozen=True)
class Plan:
    """What the engine runs.

    Attributes:
        name: What logs call the run.
        stages: The stages in order; at least one. Each but the last ends in a
            gather; the last does too when a gather ends the chain, and then
            its result goes to the outputs.
        writers: One per output, in the order they are written.
    """

    name: str
    stages: tuple[Stage, ...]
    writers: tuple[Writer, ...]

    @property
    def output_names(self) -> list[str]:
        """The names of the outputs."""
        return [w.name for w in self.writers]


class PlanBuilder:
    """Builds a plan by following the value along the chain.

    Add the steps in order with `add` and `add_model`, then the outputs with
    `output`, then `build`. Each addition checks it takes the value before it.
    """

    def __init__(
        self, handles: Mapping[str, ModelHandle], name: str = "pipeline"
    ) -> None:
        """Start from the slide.

        Args:
            handles: Each model's handle by ID; one handle serves every step of that model.
            name: What logs call the run.
        """
        self._handles = handles
        self._name = name
        self.value = SLIDE
        self._head: list[Mapper] = []
        self._cutting: Cutting | None = None
        self._tail: list[Mapper] = []
        self._stages: list[Stage] = []
        self._writers: list[Writer] = []

    def add(self, component: Chained) -> Self:
        """Add a step, split or gather.

        Args:
            component: The component.

        Returns:
            The builder.

        Raises:
            ValueError: If it does not take the value before it, refuses it,
                or breaks the shape of a stage.
        """
        contract = component.link(self.value)
        self._check(f"`{component.name}`", contract)
        component.accept(_StepVisitor(self._map, self._cut, self._close))
        self._advance(contract)
        return self

    def add_model(self, model: Model) -> Self:
        """Add a model step.

        Args:
            model: The model; its handle is looked up by ID.

        Returns:
            The builder.

        Raises:
            ValueError: If there is no handle for the model, or it does not take
                the value before it.
        """
        if model.id not in self._handles:
            raise ValueError(f"no handle for the model {model.id!r}")
        contract = model.link(self.value)
        self._check(f"model `{model.id}`", contract)
        self._map(ModelMapper(model, self._handles[model.id]))
        self._advance(contract)
        return self

    def output(self, name: str, component: Chained) -> Self:
        """Add an output, which takes the final value.

        Args:
            name: The output's name.
            component: An output, or a gather that is written in its type's format.

        Returns:
            The builder.

        Raises:
            ValueError: If the name is taken, or the component does not take the
                final value or cannot be an output.
        """
        if any(w.name == name for w in self._writers):
            raise ValueError(f"two outputs are named {name!r}")
        contract = component.link(self.value)
        self._check(f"output {name!r}", contract)
        visitor = _OutputVisitor(
            name, self.value, contract.gives.given(contract.takes, self.value)
        )
        component.accept(visitor)
        self._writers.append(visitor.writer)
        return self

    def build(self) -> Plan:
        """Close the last stage.

        Returns:
            The plan.

        Raises:
            ValueError: If there is no output.
        """
        if not self._writers:
            raise ValueError("a plan needs at least one output")
        stages = list(self._stages)
        last = Stage(tuple(self._head), self._cutting, tuple(self._tail))
        # A gather that ends the chain is a stage of its own; nothing follows it.
        if not last.is_empty() or not stages:
            stages.append(last)
        return Plan(self._name, tuple(stages), tuple(self._writers))

    def _check(self, label: str, contract: Contract) -> None:
        """Refuse a link that cannot work on the value before it.

        Args:
            label: How the error names the link.
            contract: What it takes and gives after the value.

        Raises:
            ValueError: Naming the link, what it takes and what it was given.
        """
        if not contract.takes.fits(self.value):
            raise ValueError(
                f"{label} takes {contract.takes}, but the value before it is {self.value}"
            )
        if contract.refusal:
            raise ValueError(f"{label} cannot follow {self.value}: {contract.refusal}")

    def _advance(self, contract: Contract) -> None:
        """Move the value past a link.

        Args:
            contract: What the link takes and gives.
        """
        self.value = contract.gives.given(contract.takes, self.value)

    def _map(self, mapper: Mapper) -> None:
        """Put a map where it belongs: before the split, or after it.

        Args:
            mapper: The map.
        """
        (self._head if self._cutting is None else self._tail).append(mapper)

    def _cut(self, split: Split) -> None:
        """Start the stage's pieces.

        The chain check makes this the stage's only split: a split takes one
        item, and what follows one is many until a gather ends the stage.

        Args:
            split: The split.
        """
        self._cutting = Cutting(split, self.value)

    def _close(self, gather: Gather) -> None:
        """End the stage with a gather and start the next.

        Args:
            gather: The gather, which takes many items, so the stage has a split.
        """
        gathering = Gathering(gather, self.value)
        self._stages.append(
            Stage(tuple(self._head), self._cutting, tuple(self._tail), gathering)
        )
        self._head, self._cutting, self._tail = [], None, []


class _StepVisitor:
    """Puts each kind of step in its place in the stage being built."""

    def __init__(
        self,
        place_map: Callable[[Mapper], None],
        place_split: Callable[[Split], None],
        place_gather: Callable[[Gather], None],
    ) -> None:
        """Hold where each kind goes.

        Args:
            place_map: Takes a map into the stage.
            place_split: Starts the stage's pieces.
            place_gather: Ends the stage.
        """
        self._place_map = place_map
        self._place_split = place_split
        self._place_gather = place_gather

    def step(self, step: Step) -> None:
        """A map goes into the stage.

        Args:
            step: The step.
        """
        self._place_map(ComponentMapper(step))

    def split(self, split: Split) -> None:
        """A split starts the stage's pieces.

        Args:
            split: The split.
        """
        self._place_split(split)

    def gather(self, gather: Gather) -> None:
        """A gather ends the stage.

        Args:
            gather: The gather.
        """
        self._place_gather(gather)

    def output(self, output: Output) -> None:
        """An output is not a step.

        Args:
            output: The output.

        Raises:
            ValueError: Always.
        """
        raise ValueError(f"`{output.name}` is an output, not a step")


class _OutputVisitor:
    """Makes the writer of an output, whichever kind is named under `outputs`."""

    def __init__(self, name: str, takes: Value, gives: Value) -> None:
        """Hold what the writer needs to know.

        Args:
            name: The output's name.
            takes: The final value.
            gives: What the component makes of it.
        """
        self._name = name
        self._takes = takes
        self._gives = gives
        self.writer: Writer

    def step(self, step: Step) -> None:
        """A step is not an output.

        Args:
            step: The step.

        Raises:
            ValueError: Always.
        """
        raise ValueError(f"`{step.name}` is a step, not an output")

    def split(self, split: Split) -> None:
        """A split is not an output.

        Args:
            split: The split.

        Raises:
            ValueError: Always.
        """
        raise ValueError(f"`{split.name}` is a split, not an output")

    def gather(self, gather: Gather) -> None:
        """A gather is written in the format of the type it makes.

        Args:
            gather: The gather.
        """
        self.writer = GatherWriter(self._name, gather, self._takes, self._gives)

    def output(self, output: Output) -> None:
        """An output writes its own file.

        Args:
            output: The output.
        """
        self.writer = OutputWriter(self._name, output, self._takes)
