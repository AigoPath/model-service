"""A `{model: <id>}` step: one model called on every tile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from components import Col
from model_service.catalog.models.fields import ModelInput, ScoresOutput


if TYPE_CHECKING:
    from model_service.catalog.models import Model


@dataclass(frozen=True)
class ModelStep:
    """Calls a model on each row's `tile`, or a head on its encoder's column.

    It adds a column named after the model, shaped by its `output.kind`:
    scores as float32 `(channels, size, size)`, or features as float32 `(dim,)`
    for one summary and `(summaries, dim)` for several. A sink names the model
    whose column it writes.

    Attributes:
        model: The model.
    """

    model: Model

    @property
    def label(self) -> str:
        """How errors name the step."""
        return f"model step `{self.model.id}`"

    @property
    def column(self) -> str:
        """The column the step adds: the model's ID."""
        return self.model.id

    def columns(self) -> tuple[dict[str, Col], dict[str, Col]]:
        """The column read and the column added, with the model's dimensions.

        Returns:
            `tile`, or a head's encoder column, read; the model's column added.
        """
        origin = f"model {self.model.id}"
        given = self.model.input
        if isinstance(given, ModelInput):
            reads = {given.model: Col("float32", None, origin)}
        else:
            size = given.tile_size
            reads = {"tile": Col("uint8", (3, size, size), origin)}
        output = self.model.output
        if isinstance(output, ScoresOutput):
            shape: tuple[int | None, ...] = (output.channels, output.size, output.size)
        else:
            count = len(output.summaries)
            shape = (None,) if count == 1 else (count, None)
        return reads, {self.column: Col("float32", shape, origin)}
