"""A pipeline's steps: a component the runner calls, or a model it asks.

Both take a value and give one, and the catalog checks them the same way.
They differ in where they run. A component step (`{use: <name>, …}`) is code
the runner calls in its own process: a map, a split or a gather, with options
a pipeline parameter may set. The component itself is the step. A model step
(`{model: <id>}`) is a request to the model's own Serve application, which
batches items across runs on its own hardware and is pinned by its digest.
Each answers for its kind, so nothing but the runner's compiler asks which
kind a step is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from model_service.catalog.chain import Linkable


if TYPE_CHECKING:
    from components import Chained, Contract, TileGeometryOptions, Value
    from model_service.catalog.models import Model


class PipelineStep(Linkable, Protocol):
    """One entry of a pipeline's `steps:`: a `Chained` component or a `ModelStep`."""

    def spelled_out(self) -> dict[str, Any]:
        """The step as a run's document records it.

        Returns:
            A catalog value with every option written out.
        """
        ...

    def inputs(self) -> dict[str, bool]:
        """The run inputs the step reads beside the slide.

        Returns:
            Input name to whether it is required.
        """
        ...

    def components(self) -> tuple[Chained, ...]:
        """The components the step runs in the runner's process.

        Returns:
            The component itself for a component step, none for a model step.
        """
        ...

    def models(self) -> tuple[Model, ...]:
        """The models the step calls.

        Returns:
            One for a model step, none for a component step.
        """
        ...

    def tile_geometry(self) -> TileGeometryOptions | None:
        """The tile geometry options of the step, if it cuts tiles.

        Returns:
            The options, or None for a step that does not.
        """
        ...

    def with_geometry(self, values: dict[str, Any]) -> PipelineStep:
        """The step with its tile geometry options set.

        Args:
            values: The options, `tile_size` and `mpp` included.

        Returns:
            The new step.
        """
        ...


@dataclass(frozen=True)
class ModelStep:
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

    def inputs(self) -> dict[str, bool]:
        """A model reads no run inputs.

        Returns:
            Nothing.
        """
        return {}

    def components(self) -> tuple[()]:
        """A model step runs no component in the runner's process.

        Returns:
            Nothing.
        """
        return ()

    def models(self) -> tuple[Model]:
        """The model.

        Returns:
            A tuple of the one model.
        """
        return (self.model,)

    def tile_geometry(self) -> None:
        """A model cuts no tiles.

        Returns:
            None.
        """
        return None

    def with_geometry(self, values: dict[str, Any]) -> ModelStep:
        """A model step has no tile geometry to set.

        Args:
            values: Unused.

        Returns:
            The step as it is.
        """
        return self
