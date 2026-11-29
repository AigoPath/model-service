"""Cells: some rows and columns of a map laid over a window of a slide level.

A band answers for a map's pixels at their centres; each layer and the regions
read the same cells, so the rows and columns asked for are worked out here once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from components._kinds.items import Placement


@dataclass(frozen=True)
class Cells:
    """Some cells of a map that spans a window.

    Attributes:
        window: Where the whole map sits, on a slide level.
        shape: The whole map's rows and columns.
        rows: The rows asked for.
        columns: The columns asked for.
    """

    window: Placement
    shape: tuple[int, int]
    rows: range
    columns: range

    @classmethod
    def of(
        cls,
        window: Placement,
        shape: tuple[int, int],
        rows: slice = slice(None),
        columns: slice = slice(None),
    ) -> Cells:
        """The cells of a map at some rows and columns.

        Args:
            window: Where the map sits.
            shape: The map's rows and columns.
            rows: Which rows; all by default.
            columns: Which columns; all by default.

        Returns:
            The cells.
        """
        return cls(
            window,
            shape,
            range(*rows.indices(shape[0])),
            range(*columns.indices(shape[1])),
        )

    @property
    def counts(self) -> tuple[int, int]:
        """How many rows and columns were asked for."""
        return (len(self.rows), len(self.columns))

    @property
    def size(self) -> tuple[float, float]:
        """A cell's width and height in level pixels."""
        return (self.window.width / self.shape[1], self.window.height / self.shape[0])

    def centres(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The centres of the columns and rows asked for, in level pixels.

        Returns:
            The x of each column's centre and the y of each row's.
        """
        width, height = self.size
        x = self.window.x + (np.asarray(self.columns) + 0.5) * width
        y = self.window.y + (np.asarray(self.rows) + 0.5) * height
        return x, y
