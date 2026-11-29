from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from components import Output, Value


if TYPE_CHECKING:
    from pathlib import Path

    from components import Destination, Grid, Items, RunContext


class KeyLog(Output):
    """Test output that needs items in key order: the tile positions as they came."""

    name = "key_log"
    ordered = True
    takes: ClassVar[Value] = Value("scores", "float32", None)
    gives: ClassVar[Value] = Value("scores", "float32", None)

    def open(
        self, destination: Destination, value: Value, run: RunContext, grid: Grid | None
    ) -> None:
        self.path: Path = destination.path("npy")
        self.rows: list[tuple[int, int]] = []

    def add(self, items: Items) -> None:
        self.rows += [(int(k[-1]), int(k[-2])) for k in items.keys]

    def close(self) -> Path:
        np.save(self.path, np.array(self.rows, np.int64).reshape(-1, 2))
        return self.path
