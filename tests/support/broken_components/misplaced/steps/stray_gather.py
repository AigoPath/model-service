from typing import Any, ClassVar

from components import Gather, Items, Value


class StrayGather(Gather):
    """Test gather placed in the steps folder."""

    name = "stray_gather"
    takes: ClassVar[Value] = Value("scores", "float32", None)
    gives: ClassVar[Value] = Value("scores", "float32", None, "one")

    def open(self, grid: Any, value: Value, producer: Any, run: Any) -> None:
        """Do nothing."""

    def add(self, items: Items) -> None:
        """Do nothing."""

    def close(self) -> Items:
        """Return no real item."""
        raise NotImplementedError
