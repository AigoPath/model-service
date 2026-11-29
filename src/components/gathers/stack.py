"""`stack`: stacks per-tile embeddings into one table, in key order.

The table's rows are the tiles' features; the corners of the tiles are its
`coordinates`, and the split's grid and the producing model's ID and summary
names ride beside it, so writing it as an `embedding_table` file needs nothing
else. Rows are spooled to a temporary file as batches arrive and the table is
mapped from it, so a large slide never sits in memory twice.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from components import Contract, Gather, Items, Key, Placement, Problem, Value
from model_service.contracts.failures import FailureCode, RunFailure


if TYPE_CHECKING:
    from typing import BinaryIO

    from components import Grid, RunContext


def row_shape_fits(summaries: int, shape: tuple[int, ...]) -> bool:
    """Whether features of this shape are one vector per summary.

    Args:
        summaries: How many summaries the model gives.
        shape: One tile's features.

    Returns:
        True for `(dim,)` with one summary, `(summaries, dim)` otherwise.
    """
    if summaries == 1:
        return len(shape) == 1
    return len(shape) == 2 and shape[0] == summaries


class Stack(Gather):
    """Stacks each tile's embedding as a row of one table.

    `steps: [tiles, <encoder>, stack]`, or as an output: `outputs: {embeddings:
    {use: stack}}`, which writes the `embedding_table` format. Tiles must
    arrive in key order, which the runner does for a component that says it is
    `ordered`; the rows then follow the grid row by row, and tiles the split
    skipped have no row. A table with no tile is empty.
    """

    name = "stack"
    ordered = True
    takes: ClassVar[Value] = Value("embedding", "float32", None)
    gives: ClassVar[Value] = Value("table", "float32", None, "one")
    _file: BinaryIO | None = None
    _path: Path | None = None

    @classmethod
    def hint(cls, problem: Problem) -> str | None:
        """Point a value that is not an embedding at the model that gives one.

        Args:
            problem: The failed check.

        Returns:
            How to get an embedding, or None.
        """
        if problem.code == "value_mismatch":
            return "put a model step with `output: {type: embedding, …}` before it"
        return None

    def link(self, incoming: Value) -> Contract:
        """The embeddings taken and the table given, one row axis longer.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """
        contract = super().link(incoming)
        if incoming.shape is None:
            return contract
        gives = replace(contract.gives, shape=(None, *incoming.shape))
        return Contract(contract.takes, gives)

    def open(self, grid: Grid, value: Value, run: RunContext) -> None:
        """Start the spool file the rows go to.

        Args:
            grid: How the split before cut the item.
            value: The embeddings taken, with the sizes the catalog knows.
            run: The run's artifacts; unused.
        """
        self._grid = grid
        self._row_dims = tuple(
            d if isinstance(d, int) else 0 for d in (value.shape or (0,))
        )
        self._row_shape: tuple[int, ...] | None = None
        self._rows = 0
        self._coordinates: list[np.ndarray] = []
        self._last: Key | None = None
        self._meta: dict[str, Any] = {}
        handle, name = tempfile.mkstemp(suffix=".rows")
        self._path = Path(name)
        self._file = os.fdopen(handle, "wb")

    def add(self, items: Items) -> None:
        """Append a batch of tiles' features as rows.

        Args:
            items: Each tile's features, in key order after the tiles before,
                with the producing model's `model_id` and `summary_names`
                (an empty batch with them is enough).

        Raises:
            ValueError: If a tile's key is before one added earlier.
            RunFailure: `invalid_model_output` if the features change shape
                between tiles or are not one vector per summary.
        """
        assert self._file is not None
        self._meta.update(
            {k: items.meta[k] for k in ("model_id", "summary_names") if k in items.meta}
        )
        if len(items) == 0:
            return
        keys = list(items.keys)
        if keys != sorted(keys) or (self._last is not None and keys[0] < self._last):
            raise ValueError(
                "stack takes tiles in key order, but a batch came out of order"
            )
        self._last = keys[-1]
        shape = tuple(items.values.shape[1:])
        if self._row_shape is None:
            summaries = len(self._meta.get("summary_names", ()))
            if summaries and not row_shape_fits(summaries, shape):
                raise _changed_shape()
            self._row_shape = shape
        elif shape != self._row_shape:
            raise _changed_shape()
        self._file.write(np.ascontiguousarray(items.values, dtype=np.float32).tobytes())
        self._rows += len(items)
        self._coordinates.append(
            np.array([(p.x, p.y) for p in items.placements], dtype=np.int64)
        )

    def close(self) -> Items:
        """Map the spooled rows as the table.

        Returns:
            One item keyed like the item that was cut, whose data is the
            table, placed over the level, with `grid`, `coordinates`,
            `model_id` and `summary_names`.

        Raises:
            ValueError: If no batch came with the producing model's metadata.
        """
        assert self._file is not None
        self._file.close()
        if "model_id" not in self._meta:
            raise ValueError(
                "stack never got the producing model's `model_id` and "
                "`summary_names`, which an embedding table's header needs"
            )
        assert self._path is not None
        if self._rows:
            assert self._row_shape is not None
            table: np.ndarray = np.memmap(
                self._path,
                dtype=np.float32,
                mode="r",
                shape=(self._rows, *self._row_shape),
            )
            coordinates = np.concatenate(self._coordinates)
        else:
            table = np.empty((0, *self._row_dims), np.float32)
            coordinates = np.empty((0, 2), np.int64)
        grid = self._grid
        width, height = grid.in_level(grid.extent)
        placement = Placement(grid.level, 0, 0, width, height, grid.downsample)
        meta = {**self._meta, "coordinates": coordinates, "grid": grid}
        return Items.one(table, placement, key=grid.parent, meta=meta)

    def release(self) -> None:
        """Delete the spool file the table is mapped from."""
        if self._file is not None:
            self._file.close()
        if self._path is not None:
            self._path.unlink(missing_ok=True)

    def abort(self) -> None:
        """Delete the spool file of a failed run."""
        self.release()


def _changed_shape() -> RunFailure:
    """The failure for features that do not fit the table's rows.

    Returns:
        A non-retryable `invalid_model_output`.
    """
    return RunFailure(
        code=FailureCode.INVALID_MODEL_OUTPUT,
        safe_message="embedding feature dimensions changed between tiles",
        retryable=False,
    )
