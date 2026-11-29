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


def covered_pixels(
    regions: Sequence[BaseGeometry],
    placement: Placement,
    shape: tuple[int, int],
    rows: slice = slice(None),
    columns: slice = slice(None),
) -> NDArray[np.bool_]:
    """Which pixels of a map over the window have their centre in the regions.

    Args:
        regions: Regions in level-0 pixels.
        placement: Where the map sits, on a slide level.
        shape: The map's rows and columns.
        rows: Which rows of the map to answer for.
        columns: Which columns of the map to answer for.

    Returns:
        True for each pixel inside, over the rows and columns asked for.
    """
    import numpy as np
    import rasterio.features
    from rasterio.transform import Affine
    from shapely import get_parts

    first_row, last_row, _ = rows.indices(shape[0])
    first_column, last_column, _ = columns.indices(shape[1])
    out_shape = (max(last_row - first_row, 0), max(last_column - first_column, 0))
    areas = [p for p in get_parts(list(regions)) if not p.is_empty]
    if not areas or 0 in out_shape:
        return np.zeros(out_shape, bool)
    step_x = placement.width * placement.downsample / shape[1]
    step_y = placement.height * placement.downsample / shape[0]
    outside = rasterio.features.geometry_mask(
        geometries=areas,
        out_shape=out_shape,
        transform=Affine.translation(
            placement.x * placement.downsample + first_column * step_x,
            placement.y * placement.downsample + first_row * step_y,
        )
        * Affine.scale(step_x, step_y),
    )
    return ~outside
