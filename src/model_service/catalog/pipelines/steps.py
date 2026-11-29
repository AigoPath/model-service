"""A pipeline's steps: a component the runner calls, or a model it asks.

Both take a value and give one, and the catalog checks them the same way.
They differ in where they run. A component step (`{use: <name>, …}`) is code
the runner calls in its own process: a map, a split or a gather, with options
a pipeline parameter may set. A model step (`{model: <id>}`) is a request to
the model's own Serve application, which batches items across runs on its own
hardware and is pinned by its digest. Each class answers for its kind, so
nothing but the runner's compiler asks which kind a step is.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable

    from components import Chained, Contract, Problem, TileGeometryOptions, Value
    from model_service.catalog.models import Model


class PipelineStep(ABC):
    """One entry of a pipeline's `steps:`; it fits `chain.Linkable`."""

    @property
    @abstractmethod
    def label(self) -> str:
        """How errors name the step, e.g. "`normalize`" or "model `virchow2`"."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The component's name, or the model's ID."""

    @abstractmethod
    def link(self, incoming: Value) -> Contract:
        """What the step takes and gives after the value `incoming`.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """

    @abstractmethod
    def spelled_out(self) -> dict[str, Any]:
        """The step as a run's document records it.

        Returns:
            A catalog value with every option written out.
        """

    def hint(self, problem: Problem) -> str | None:
        """How to fix a problem with the step's use, if it has a hint of its own.

        Args:
            problem: The failed check.

        Returns:
            The hint, or None to keep the generic one.
        """
        return None

    def inputs(self) -> dict[str, bool]:
        """The run inputs the step reads beside the slide.

        Returns:
            Input name to whether it is required.
        """
        return {}

    def components(self) -> tuple[Chained, ...]:
        """The components the step runs in the runner's process.

        Returns:
            One for a component step, none for a model step.
        """
        return ()

    def models(self) -> tuple[Model, ...]:
        """The models the step calls.

        Returns:
            One for a model step, none for a component step.
        """
        return ()

    def tuned(self, tune: Callable[[Chained], Chained]) -> PipelineStep:
        """The step with its component rebuilt for new options.

        Args:
            tune: Rebuilds a component.

        Returns:
            The tuned step; a model step is returned as it is.
        """
        return self

    def tile_geometry(self) -> TileGeometryOptions | None:
        """The tile geometry options of the step, if it cuts tiles.

        Returns:
            The options, or None for a step that does not.
        """
        return None

    def takes_tiles(self) -> tuple[int, float] | None:
        """The tile size and resolution a tiling step right before it could take.

        Returns:
            `(edge, mpp)` when the step takes square tiles of fixed size at a
            known resolution, else None.
        """
        return None

    def with_geometry(self, values: dict[str, Any]) -> PipelineStep:
        """The step with its tile geometry options set.

        Args:
            values: The options, `tile_size` and `mpp` included.

        Returns:
            The new step; one that cuts no tiles is returned as it is.
        """
        return self


@dataclass(frozen=True)
class ComponentStep(PipelineStep):
    """A component the runner calls in its own process, `{use: <name>, …}`.

    Attributes:
        component: The component: a step, a split or a gather.
    """

    component: Chained

    @property
    def label(self) -> str:
        """The component's name in backticks."""
        return self.component.label

    @property
    def name(self) -> str:
        """The component's name."""
        return self.component.name

    def link(self, incoming: Value) -> Contract:
        """The component's contract after `incoming`.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """
        return self.component.link(incoming)

    def spelled_out(self) -> dict[str, Any]:
        """`use` and every option.

        Returns:
            The component as a catalog value.
        """
        return self.component.spelled_out()

    def hint(self, problem: Problem) -> str | None:
        """The component's own hint for a problem.

        Args:
            problem: The failed check.

        Returns:
            The hint, or None.
        """
        return self.component.hint(problem)

    def inputs(self) -> dict[str, bool]:
        """The inputs the component reads.

        Returns:
            Input name to whether it is required.
        """
        return self.component.inputs()

    def components(self) -> tuple[Chained, ...]:
        """The component.

        Returns:
            A tuple of the one component.
        """
        return (self.component,)

    def tuned(self, tune: Callable[[Chained], Chained]) -> ComponentStep:
        """The step with its component tuned.

        Args:
            tune: Rebuilds the component.

        Returns:
            A new step.
        """
        return ComponentStep(tune(self.component))

    def tile_geometry(self) -> TileGeometryOptions | None:
        """The component's tile geometry options, if it cuts tiles.

        Returns:
            The options, or None.
        """
        return self.component.tile_geometry()

    def with_geometry(self, values: dict[str, Any]) -> ComponentStep:
        """The step with its component rebuilt for the geometry.

        Args:
            values: The component's options, geometry filled in.

        Returns:
            A new step.
        """
        return ComponentStep(self.component.from_options(values))


@dataclass(frozen=True)
class ModelStep(PipelineStep):
    """A request to a model's Serve application per item, `{model: <id>}`.

    It takes `model.takes` and gives `model.gives`; any step that gives the
    value `model.takes` can come before it.

    Attributes:
        model: The model.
    """

    model: Model

    @property
    def label(self) -> str:
        """`model` and the model's ID."""
        return f"model `{self.model.id}`"

    @property
    def name(self) -> str:
        """The model's ID."""
        return self.model.id

    def link(self, incoming: Value) -> Contract:
        """The model's contract after `incoming`.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """
        return self.model.link(incoming)

    def spelled_out(self) -> dict[str, Any]:
        """The reference; the model's declaration is recorded beside it.

        Returns:
            `{model: <id>}`.
        """
        return {"model": self.model.id}

    def models(self) -> tuple[Model, ...]:
        """The model.

        Returns:
            A tuple of the one model.
        """
        return (self.model,)

    def takes_tiles(self) -> tuple[int, float] | None:
        """The geometry of the tiles the model takes.

        Returns:
            What the model's input declares, if it is square, fixed and at a
            known resolution.
        """
        return self.model.input.tile_geometry()
