"""`write`: writes a one-item final value in its value type's format."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from components import Contract, Output, Value
from model_service.value_types import VALUE_TYPES, get


if TYPE_CHECKING:
    from pathlib import Path

    from components import Destination, Grid, Items, RunContext


class Write(Output):
    """Writes the final value, which must be one item, in its value type's format.

    `outputs: {heatmap: {use: write}}` after a `stitch` writes a `score_grid`
    file, after a `stack` an `embedding_table`, and the same for a value, region
    values or regions. The value type owns the layout, so adding a type with a
    file format adds an output for it. A gather named under `outputs:` is
    written the same way.
    """

    name = "write"
    takes: ClassVar[Value] = Value("scores", "float32", (None, None, None), "one")
    gives: ClassVar[Value] = Value(None, "float32", None, "one")

    def link(self, incoming: Value) -> Contract:
        """Take one item of the value before, and write it as that type.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract; it refuses a value type with no file format.
        """
        takes = replace(incoming, count="one")
        kind = VALUE_TYPES.get(incoming.type or "")
        refusal = None
        if kind is None or kind.format is None:
            writable = ", ".join(sorted(n for n, t in VALUE_TYPES.items() if t.format))
            refusal = (
                f"the value type `{incoming.type}` has no file format to write; "
                f"values of {writable} do"
            )
        return Contract(takes, takes, refusal)

    def open(
        self, destination: Destination, value: Value, run: RunContext, grid: Grid | None
    ) -> None:
        """Pick the file from the value's type.

        Args:
            destination: Where to write.
            value: The value taken, which names the type.
            run: The run's artifacts; unused.
            grid: How the last split cut the slide; unused.

        Raises:
            ValueTypeError: If the value's type is unknown or has no file format.
        """
        self._kind = get(value.type or "")
        self._path = destination.path(self._kind.file_format().extension)
        self._item: Items | None = None

    def add(self, items: Items) -> None:
        """Hold the one item.

        Args:
            items: The final value's one item.

        Raises:
            ValueError: If more than one item comes.
        """
        if self._item is not None or len(items) != 1:
            raise ValueError("write takes a value of one item")
        self._item = items

    def close(self) -> Path:
        """Write the item in its type's format.

        Returns:
            The written file.

        Raises:
            ValueError: If no item came, or the item lacks metadata the format needs.
        """
        if self._item is None:
            raise ValueError("write got no item to write")
        self._kind.write(self._path, self._item)
        return self._path
