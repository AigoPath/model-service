"""Slots: the places in catalog files where a component can be named."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from components._kinds.component import Component
    from components._kinds.converter import InputConverter
    from components._kinds.loader import Loader
    from components._kinds.publisher import Publisher
    from components._kinds.runtime import Runtime
    from components._kinds.sink import Sink
    from components._kinds.source import Source
    from components._kinds.step import Step


@dataclass(frozen=True)
class Slot[K: Component]:
    """One key of a catalog document that takes components of kind `K`.

    `K` exists for the type checker alone: a lookup in `PRE` gives a `Step`,
    in `SINKS` a `Sink`, without a cast at each caller.

    Attributes:
        document: The kind of document, e.g. `model` or `pipeline`.
        key: The YAML key, e.g. `runtime` or `steps`.
    """

    document: str
    key: str

    def __str__(self) -> str:
        """Render as the YAML key a reader would look for, e.g. `post:`."""
        return f"`{self.key}:`"


LOADER: Slot[Loader] = Slot("model", "loader")
RUNTIME: Slot[Runtime] = Slot("model", "runtime")
PRE: Slot[Step] = Slot("model", "pre")
POST: Slot[Step] = Slot("model", "post")
SOURCE: Slot[Source] = Slot("pipeline", "source")
STEPS: Slot[Step] = Slot("pipeline", "steps")
STEP_LOADER: Slot[Loader] = Slot("pipeline step", "loader")
SINKS: Slot[Sink] = Slot("pipeline", "sinks")
EMPAIA_INPUTS: Slot[InputConverter] = Slot("EMPAIA provider settings", "inputs")
EMPAIA_OUTPUTS: Slot[Publisher] = Slot("EMPAIA provider settings", "outputs")
