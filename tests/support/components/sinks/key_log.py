from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from components import Sink, Value


if TYPE_CHECKING:
    from pathlib import Path

    from components import Batch


class KeyLog(Sink):
    """Test sink that needs rows in key order: the tile positions as they came."""

    name = "key_log"
    format = "test_key_log"
    ordered = True
    takes: ClassVar[Value] = Value("scores", "float32", None)
    context_reads = frozenset({"tile_x", "tile_y"})
    example_options: ClassVar[dict[str, Any]] = {"output": "keys"}

    def open(self, frame: dict[str, Any], run: Any) -> None:
        """Start an empty log."""
        self.path: Path = run.work_dir / f"{self.options.output}.npy"
        self.rows: list[tuple[int, int]] = []

    def add(self, batch: Batch) -> None:
        """Log each item's (x, y)."""
        self.rows += zip(
            batch.context["tile_x"].tolist(),
            batch.context["tile_y"].tolist(),
            strict=True,
        )

    def close(self) -> Path:
        """Write the log as an (n, 2) array."""
        np.save(self.path, np.array(self.rows, np.int64).reshape(-1, 2))
        return self.path
