"""Step: maps a batch to a batch, row for row."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from components._kinds.component import Component
from components._kinds.slots import POST, PRE, STEPS


if TYPE_CHECKING:
    from pathlib import Path

    from components._kinds.columns import Batch
    from components._kinds.loader import Loader
    from components._kinds.options import Options
    from components._kinds.slots import Slot


class Step(Component):
    """Transforms data, row for row.

    The same step can be a model's `pre:` or `post:` or a pipeline
    step; the catalog file decides where it runs.

    A step that sets `loads_weights` carries a small model of its own, e.g. a
    linear head over a model's embeddings. It is a pipeline step only (its
    `slots` leave out `pre:` and `post:`): the file gives it a `loader:`, and the pipeline runner fetches the weights and
    calls `load` before the first batch.

    Attributes:
        loads_weights: Whether the step needs a `loader:` and a `load` call.
        loader: The loader the pipeline file gave, for a step that loads weights.
    """

    kind: ClassVar[str] = "step"
    folder: ClassVar[str] = "steps"
    slots: ClassVar[tuple[Slot, ...]] = (PRE, POST, STEPS)
    loads_weights: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Keep a step with weights out of models' `pre:` and `post:`.

        A model's steps use the model's loader, and nothing would load theirs.
        """
        super().__init_subclass__(**kwargs)
        if cls.loads_weights:
            cls.slots = (STEPS,)

    def __init__(self, options: Options) -> None:
        """Hold validated options; the catalog sets `loader` afterwards.

        Args:
            options: An instance of the step's `Options`.
        """
        super().__init__(options)
        self.loader: Loader | None = None

    def replaced(self, options: Options) -> Step:
        """The step with other options and the same loader.

        Args:
            options: The new options.

        Returns:
            A new step.
        """
        copy = type(self)(options)
        copy.loader = self.loader
        return copy

    def spelled_out(self) -> dict[str, Any]:
        """The step as a catalog value, its `loader:` included.

        Returns:
            `use`, every option and, when set, the loader spelled out.
        """
        value = super().spelled_out()
        if self.loader is not None:
            value["loader"] = self.loader.spelled_out()
        return value

    def load(self, weights: Path) -> None:
        """Load the weights the step's loader fetched, before the first batch.

        Only a step that sets `loads_weights` overrides it.

        Args:
            weights: The fetched file or folder.

        Raises:
            NotImplementedError: For a step that loads no weights.
        """
        raise NotImplementedError(f"step `{self.name}` loads no weights")

    @abstractmethod
    def __call__(self, batch: Batch) -> Batch:
        """Return the batch with this step's columns added.

        Args:
            batch: Columns keyed by name; row i of each belongs to item i.

        Returns:
            A batch with the same number of rows and the declared `adds`.
        """
