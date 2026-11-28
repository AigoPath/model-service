"""The `my_component` output: <what file it writes from the final value>.

Copy to `src/components/outputs/<name>.py` and replace
`my_component`, `MyComponent` and the placeholders in <angle brackets>. A new
file layout also needs a module in `src/model_service/formats/`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import Output, Value
from model_service.formats import value as value_format


if TYPE_CHECKING:
    from pathlib import Path

    from components import Destination, Grid, Items, RunContext


class MyComponent(Output):
    """<One sentence: what it writes, in which data format>.

    `outputs: {<name>: {use: my_component}}`. Writes `<name>.json` in the
    `value` format: <what the value means>.
    """

    name = "my_component"
    takes: ClassVar[Value] = Value("scores", "float32", (None, None, None), "one")
    gives: ClassVar[Value] = Value("value", "float64", (), "one")

    def open(
        self, destination: Destination, value: Value, run: RunContext, grid: Grid | None
    ) -> None:
        """Start collecting; called once, before any batch.

        Args:
            destination: Where to write.
            value: The value taken, with every size known.
            run: The run's artifacts.
            grid: How the last split cut the slide; None for one item.
        """
        self._path = destination.path(value_format.FORMAT.extension)
        self._total = 0.0
        self._count = 0

    def add(self, items: Items) -> None:
        """Collect one batch.

        Args:
            items: The items' data and placements.
        """
        self._total += float(
            items.values.mean(axis=tuple(range(1, items.values.ndim))).sum()
        )
        self._count += len(items)

    def close(self) -> Path:
        """Write the file; called once, even when no batch came.

        Returns:
            The written file.
        """
        value_format.write(
            self._path, self._total / self._count if self._count else 0.0
        )
        return self._path
