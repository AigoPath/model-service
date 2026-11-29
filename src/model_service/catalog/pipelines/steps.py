"""A pipeline's steps: a component the runner calls, or a model it asks.

Both take a value and give one, and the catalog checks them the same way.
They differ in where they run. A component step (`{use: <name>, …}`) is code
the runner calls in its own process: a map, a split or a gather, with options
a pipeline parameter may set. A model step (`{model: <id>}`) is a request to
the model's own Serve application, which batches items across runs on its own
hardware and is pinned by its digest. Each class answers for its kind, so
nothing else asks which kind a step is.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from components import TileGeometryOptions
from model_service.catalog import chain


if TYPE_CHECKING:
    from collections.abc import Callable

    from components import Chained, Value
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.models import Model


class PlanTarget(Protocol):
    """What a pipeline's steps and outputs are added to: the runner's plan builder."""

    def add(self, component: Chained) -> object:
        """Add a step, split or gather.

        Args:
            component: A component the run owns; it keeps state while it runs.
        """
        ...

    def add_model(self, model: Model) -> object:
        """Add a model step.

        Args:
            model: The model.
        """
        ...

    def output(self, name: str, component: Chained) -> object:
        """Add an output.

        Args:
            name: The output's name.
            component: A component the run owns.
        """
        ...


class PipelineStep(ABC):
    """One entry of a pipeline's `steps:`.

    Attributes:
        model: The model it calls, or None for a component step.
        component: The component, or None for a model step, whose options
            live in its model file.
    """

    model: Model | None
    component: Chained | None

    @property
    @abstractmethod
    def label(self) -> str:
        """How errors name the step, e.g. "`normalize`" or "model `virchow2`"."""

    @abstractmethod
    def link(self, path: YamlPath, incoming: Value) -> chain.Link:
        """The step as a link of the chain check, after the value `incoming`.

        Args:
            path: Where it is in the file.
            incoming: The value at the end of the chain so far.

        Returns:
            The link, with what it takes and gives there.
        """

    @abstractmethod
    def spelled_out(self) -> dict[str, Any]:
        """The step as a run's document records it.

        Returns:
            A catalog value with every option written out.
        """

    @abstractmethod
    def tuned(self, tune: Callable[[Chained], Chained]) -> PipelineStep:
        """The step with its component rebuilt for new options.

        Args:
            tune: Rebuilds a component.

        Returns:
            The tuned step; a model step is returned as it is.
        """

    @abstractmethod
    def geometry(self) -> TileGeometryOptions | None:
        """The tile geometry options of the step, if it cuts tiles.

        Returns:
            The options, or None for a step that does not.
        """

    @abstractmethod
    def takes_tiles(self) -> tuple[int, float] | None:
        """The tile size and resolution a tiling step right before it could take.

        Returns:
            `(edge, mpp)` when the step takes square tiles of fixed size at a
            known resolution, else None.
        """

    @abstractmethod
    def apply(self, target: PlanTarget) -> None:
        """Add the step to a plan, as a fresh instance the run owns.

        Args:
            target: The plan builder.
        """


@dataclass(frozen=True)
class ComponentStep(PipelineStep):
    """A component the runner calls in its own process, `{use: <name>, …}`.

    Attributes:
        component: The component: a step, a split or a gather.
    """

    component: Chained
    model: None = None

    @property
    def label(self) -> str:
        """The component's name in backticks."""
        return f"`{self.component.name}`"

    def link(self, path: YamlPath, incoming: Value) -> chain.Link:
        """The component's contract after `incoming`.

        Args:
            path: Where it is in the file.
            incoming: The value at the end of the chain so far.

        Returns:
            The link.
        """
        contract = self.component.link(incoming)
        return chain.Link(
            path,
            self.label,
            contract.takes,
            contract.gives,
            self.component,
            contract.refusal,
        )

    def spelled_out(self) -> dict[str, Any]:
        """`use` and every option.

        Returns:
            The component as a catalog value.
        """
        return self.component.spelled_out()

    def tuned(self, tune: Callable[[Chained], Chained]) -> ComponentStep:
        """The step with its component tuned.

        Args:
            tune: Rebuilds the component.

        Returns:
            A new step.
        """
        return ComponentStep(tune(self.component))

    def geometry(self) -> TileGeometryOptions | None:
        """The component's options, if they are tile geometry options.

        Returns:
            The options, or None.
        """
        options = self.component.options
        return options if isinstance(options, TileGeometryOptions) else None

    def takes_tiles(self) -> None:
        """A component step takes no tiles from a tiling step's geometry.

        Returns:
            None.
        """
        return None

    def apply(self, target: PlanTarget) -> None:
        """Add a new instance of the component.

        Args:
            target: The plan builder.
        """
        target.add(self.component.fresh())


@dataclass(frozen=True)
class ModelStep(PipelineStep):
    """A request to a model's Serve application per item, `{model: <id>}`.

    It takes `model.takes` and gives `model.gives`; any step that gives the
    value `model.takes` can come before it.

    Attributes:
        model: The model.
    """

    model: Model
    component: None = None

    @property
    def label(self) -> str:
        """`model` and the model's ID."""
        return f"model `{self.model.id}`"

    def link(self, path: YamlPath, incoming: Value) -> chain.Link:
        """The model's contract after `incoming`.

        Args:
            path: Where it is in the file.
            incoming: The value at the end of the chain so far.

        Returns:
            The link.
        """
        contract = self.model.link(incoming)
        return chain.Link(
            path,
            self.label,
            contract.takes,
            contract.gives,
            refusal=contract.refusal,
        )

    def spelled_out(self) -> dict[str, Any]:
        """The reference; the model's declaration is recorded beside it.

        Returns:
            `{model: <id>}`.
        """
        return {"model": self.model.id}

    def tuned(self, tune: Callable[[Chained], Chained]) -> ModelStep:
        """The step as it is: a model has no parameters.

        Args:
            tune: Unused.

        Returns:
            This step.
        """
        return self

    def geometry(self) -> None:
        """A model cuts no tiles.

        Returns:
            None.
        """
        return None

    def takes_tiles(self) -> tuple[int, float] | None:
        """The geometry of the tiles the model takes.

        Returns:
            What the model's input declares, if it is square, fixed and at a
            known resolution.
        """
        return self.model.input.tile_geometry()

    def apply(self, target: PlanTarget) -> None:
        """Add the model.

        Args:
            target: The plan builder.
        """
        target.add_model(self.model)
