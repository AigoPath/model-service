"""What a source or sink is told about the run it takes part in."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path

    from components._kinds.values import Value
    from model_service.catalog.models.declaration import Model


@dataclass(frozen=True)
class Run:
    """The run context sources and sinks receive.

    Attributes:
        work_dir: Where a sink writes its artifact. Each sink gets its own
            directory; the runner moves the artifact to its destination only
            when the whole run succeeded.
        model: The model that produced the value reaching the sinks, or
            None when no model step did.
        value: The value reaching the sinks, with every size the catalog
            knows, e.g. `float32[1,1,1]`; None for a source.
    """

    work_dir: Path
    model: Model | None = None
    value: Value | None = None
