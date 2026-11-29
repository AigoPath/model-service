"""A yes/no raster on a slide level: one layer of a validity band."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from components._kinds.items import Placement


@dataclass(frozen=True, eq=False)
class RasterLayer:
    """A boolean raster laid over part of a slide level, at its own scale.

    The raster spans the placement's extent, so its scale is its shape over
    that extent; `Placement.scale` is not consulted. Other layers and the
    windows asked about may sit on other levels and have other scales; each
    layer answers on its own and is never resampled into another.

    Attributes:
        pixels: `(rows, columns)`, True where the spot is valid.
        placement: The part of a slide level the raster spans.
    """

    pixels: NDArray[np.bool_]
    placement: Placement

    def passes(self, window: Placement, min_fraction: float) -> bool:
        """Whether more than `min_fraction` of the window's pixels are valid.

        The window is mapped into the raster with its origin and size scaled
        and truncated separately, the way the original service cut a tissue
        mask for a tile. A window with no pixel in the raster does not pass.

        Args:
            window: A tile, on the level it is read from.
            min_fraction: The share that must be exceeded; 0 passes any
                window with a valid pixel.

        Returns:
            True when the window's valid share is above the minimum.
        """
        rows, columns = self.pixels.shape
        own = self.placement
        ratio = own.downsample / window.downsample
        scale_x = columns / (own.width * ratio)
        scale_y = rows / (own.height * ratio)
        left = int((window.x - own.x * ratio) * scale_x)
        top = int((window.y - own.y * ratio) * scale_y)
        width = int(window.width * scale_x)
        height = int(window.height * scale_y)
        seen = self.pixels[
            max(top, 0) : max(top + height, 0), max(left, 0) : max(left + width, 0)
        ]
        return seen.size > 0 and float(seen.mean()) > min_fraction

    def sample(self, window: Placement, shape: tuple[int, int]) -> NDArray[np.bool_]:
        """The raster at the centres of a map's pixels.

        Args:
            window: Where the map sits, on a slide level.
            shape: The map's rows and columns.

        Returns:
            True where the raster says valid; False where the raster does not reach.
        """
        rows, columns = self.pixels.shape
        own = self.placement
        ratio = own.downsample / window.downsample
        out_rows, out_columns = shape
        x = (np.arange(out_columns) + 0.5) * (window.width / out_columns)
        y = (np.arange(out_rows) + 0.5) * (window.height / out_rows)
        column = np.floor(
            (window.x + x - own.x * ratio) * (columns / (own.width * ratio))
        )
        row = np.floor((window.y + y - own.y * ratio) * (rows / (own.height * ratio)))
        inside_x = (column >= 0) & (column < columns)
        inside_y = (row >= 0) & (row < rows)
        picked = self.pixels[
            row.clip(0, rows - 1).astype(np.intp)[:, None],
            column.clip(0, columns - 1).astype(np.intp)[None, :],
        ]
        return picked & inside_y[:, None] & inside_x[None, :]
