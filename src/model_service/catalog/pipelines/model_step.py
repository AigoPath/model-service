"""A `{model: <id>}` step: one model called on every tile's value."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from model_service.catalog.models import Model


@dataclass(frozen=True)
class ModelStep:
    """Calls a model on each tile's value: it takes `model.takes`, gives `model.gives`.

    Attributes:
        model: The model.
    """

    model: Model

    @property
    def label(self) -> str:
        """How errors name the step."""
        return f"model `{self.model.id}`"
