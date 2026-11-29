from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from pydantic import Field

from components import Options, Output, Value


if TYPE_CHECKING:
    from pathlib import Path

    from components import Destination, Grid, Items, RunContext


class ScoreTableOptions(Options):
    fail_on_close: bool = Field(
        False, description="Raise instead of writing, like a full disk."
    )


class ScoreTable(Output):
    """Test output: every item's scores in one .npz file."""

    name = "score_table"
    Options = ScoreTableOptions
    takes: ClassVar[Value] = Value("scores", "float32", (None, 1, 1))
    gives: ClassVar[Value] = Value("scores", "float32", (None, 1, 1))
    example_options: ClassVar[dict[str, Any]] = {}
    options: ScoreTableOptions

    def open(
        self, destination: Destination, value: Value, run: RunContext, grid: Grid | None
    ) -> None:
        self.path: Path = destination.path("npz")
        self.parts: list[np.ndarray] = []

    def add(self, items: Items) -> None:
        if len(items):
            self.parts.append(np.asarray(items.values).reshape(len(items), -1))

    def close(self) -> Path:
        if self.options.fail_on_close:
            raise OSError("no space left on device")
        scores = np.concatenate(self.parts) if self.parts else np.empty((0, 0))
        np.savez(self.path, scores=scores)
        return self.path
