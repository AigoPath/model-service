"""Where regions in level-0 pixels meet a window of a slide level.

Ratiopath's `tile_annotations` cuts the regions to a tile.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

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
