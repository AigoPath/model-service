"""Where regions in level-0 pixels meet a window of a slide level.

Ratiopath's `tile_annotations` cuts the regions to a tile, and rasterio's
`geometry_mask`, as ratiopath's overlays use it, tells which pixels of a map
over a window have their centre inside.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import NDArray
    from shapely.geometry.base import BaseGeometry

    from components._kinds.cells import Cells
    from components._kinds.items import Placement


def window_part(regions: Sequence[BaseGeometry], placement: Placement) -> BaseGeometry:
    """The part of the regions a window covers.

    Args:
        regions: Regions in level-0 pixels.
        placement: The window, on the level it is read from.

    Returns:
        The covered part in the level's pixels; empty, or without area, when
        the window only touches the regions.
    """
    import numpy as np
    from ratiopath.tiling.annotations import tile_annotations
    from shapely import box

    return next(
        tile_annotations(
            regions,
            box(0, 0, placement.width, placement.height),
            [np.array([placement.x, placement.y])],
            placement.downsample,
        )
    )


def overlaps(regions: Sequence[BaseGeometry], placement: Placement) -> bool:
    """Whether the window and the regions share some area; touching is not enough.

    Args:
        regions: Regions in level-0 pixels.
        placement: The window, on the level it is read from.

    Returns:
        True when they share area.
    """
    return window_part(regions, placement).area > 0


def covered_pixels(regions: Sequence[BaseGeometry], cells: Cells) -> NDArray[np.bool_]:
    """Which cells of a map have their centre in the regions.

    Args:
        regions: Regions in level-0 pixels.
        cells: The cells asked about.

    Returns:
        True for each cell inside, over the cells asked for.
    """
    import numpy as np
    import rasterio.features
    from rasterio.transform import Affine
    from shapely import get_parts

    areas = [p for p in get_parts(list(regions)) if not p.is_empty]
    if not areas or 0 in cells.counts:
        return np.zeros(cells.counts, bool)
    window = cells.window
    width, height = cells.size
    step_x, step_y = width * window.downsample, height * window.downsample
    outside = rasterio.features.geometry_mask(
        geometries=areas,
        out_shape=cells.counts,
        transform=Affine.translation(
            window.x * window.downsample + cells.columns.start * step_x,
            window.y * window.downsample + cells.rows.start * step_y,
        )
        * Affine.scale(step_x, step_y),
    )
    return ~outside
