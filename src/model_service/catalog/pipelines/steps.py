"""A pipeline's steps: a component the runner calls, or a model it asks.

Both kinds take a value and give one, and the catalog checks them the same way.
They differ in where they run. A component step (`{use: <step>, …}`) is
code the runner calls in its own process, with options a caller may tune per
run. A model step (`{model: <id>}`) is a request to the model's own Serve
application, which batches tiles across runs on its own hardware and is
pinned by its digest. Each class answers for its kind, so nothing else asks
which kind a step is.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from model_service.catalog import chain


if TYPE_CHECKING:
    from collections.abc import Callable

    from components import Step
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.models import Model


class PipelineStep(ABC):
    """One entry of a pipeline's `steps:`.

    Attributes:
        model: The model it calls, or None for a component step.
        component: The component whose per-run options are settings, or None
            for a model step, whose options live in its model file.
    """

    model: Model | None
    component: Step | None

    @abstractmethod
    def link(self, path: YamlPath) -> chain.Link:
        """The step as a link of the chain check.

        Args:
            path: Where it is in the file.

        Returns:
            The link, with what it takes and gives.
        """

    @abstractmethod
    def spelled_out(self) -> dict[str, Any]:
        """The step as a run's document records it.

        Returns:
            A catalog value with every option written out.
        """

    @abstractmethod
    def tuned(self, tune: Callable[[Step], Step]) -> PipelineStep:
        """The step with a caller's per-run settings applied.

        Args:
            tune: Applies the settings to a component.

        Returns:
            The tuned step; a model step is returned as it is.
        """

    @abstractmethod
    def bind[F](
        self, call_model: Callable[[Model], F], run_step: Callable[[Step], F]
    ) -> F:
        """What runs this step, built by whichever of the two fits it.

        Args:
            call_model: Builds the call of a model.
            run_step: Builds the call of a component step.

        Returns:
            What the chosen builder returns.
        """


@dataclass(frozen=True)
class ComponentStep(PipelineStep):
    """A component the runner calls in its own process, `{use: <step>, …}`.

    Attributes:
        component: The component; its per-run options are pipeline settings.
    """

    component: Step
    model: None = None

    def link(self, path: YamlPath) -> chain.Link:
        """The component's declared values, its options filled in.

        Args:
            path: Where it is in the file.

        Returns:
            The link.
        """
        step = self.component
        return chain.Link(
            path,
            f"`{step.name}`",
            step.takes.resolve(step.options),
            step.gives.resolve(step.options),
            step,
        )

    def spelled_out(self) -> dict[str, Any]:
        """`use` and every option.

        Returns:
            The component as a catalog value.
        """
        return self.component.spelled_out()

    def tuned(self, tune: Callable[[Step], Step]) -> ComponentStep:
        """The step with its component tuned.

        Args:
            tune: Applies the settings to the component.

        Returns:
            A new step.
        """
        return ComponentStep(tune(self.component))

    def bind[F](
        self, call_model: Callable[[Model], F], run_step: Callable[[Step], F]
    ) -> F:
        """Built by `run_step`.

        Args:
            call_model: Unused.
            run_step: Builds the call of the component.

        Returns:
            What `run_step` returns.
        """
        return run_step(self.component)


@dataclass(frozen=True)
class ModelStep(PipelineStep):
    """A request to a model's Serve application per tile, `{model: <id>}`.

    It takes `model.takes` and gives `model.gives`; a head must come right
    after the model it takes from.

    Attributes:
        model: The model.
    """

    model: Model
    component: None = None

    def link(self, path: YamlPath) -> chain.Link:
        """The model's values, and the model a head must follow.

        Args:
            path: Where it is in the file.

        Returns:
            The link.
        """
        model = self.model
        return chain.Link(
            path,
            f"model `{model.id}`",
            model.takes,
            model.gives,
            model=model,
            after=model.input.takes_from,
        )

    def spelled_out(self) -> dict[str, Any]:
        """The reference; the model's declaration is recorded beside it.

        Returns:
            `{model: <id>}`.
        """
        return {"model": self.model.id}

    def tuned(self, tune: Callable[[Step], Step]) -> ModelStep:
        """The step as it is: a model has no per-run settings.

        Args:
            tune: Unused.

        Returns:
            This step.
        """
        return self

    def bind[F](
        self, call_model: Callable[[Model], F], run_step: Callable[[Step], F]
    ) -> F:
        """Built by `call_model`.

        Args:
            call_model: Builds the call of the model.
            run_step: Unused.

        Returns:
            What `call_model` returns.
        """
        return call_model(self.model)
