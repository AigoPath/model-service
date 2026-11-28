from pathlib import Path
from typing import Any, ClassVar

from components import Batch, Sink, Value


class StraySink(Sink):
    """Test sink placed in the steps folder."""

    name = "stray_sink"
    format = "none"
    takes: ClassVar[Value] = Value("scores", "float32", None)

    def open(self, frame: dict[str, Any], run: Any) -> None:
        """Do nothing."""

    def add(self, batch: Batch) -> None:
        """Do nothing."""

    def close(self) -> Path:
        """Return no real file."""
        return Path()
