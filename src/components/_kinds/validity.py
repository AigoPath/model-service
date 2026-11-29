"""Validity: the places where a flowing value means anything.

A band is a list of yes/no rasters, each with its placement on a slide level,
and optionally regions (polygons in level-0 pixels). A spot is valid only
where every raster and the regions say yes. A band only narrows: a step adds a
raster or regions, none removes one. The default band, with neither, has
everything valid.

A window is asked layer by layer at each layer's own scale, and a map's pixels
likewise; layers are never resampled into each other.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from components._kinds.raster_layer import RasterLayer
from components._kinds.region_overlap import covered_pixels, overlaps


if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import NDArray
    from shapely.geometry.base import BaseGeometry

    from components._kinds.items import Placement


@dataclass(frozen=True, eq=False)
class Validity:
    """Where an item's value is valid.

    Attributes:
        layers: The rasters; every one must say yes.
        regions: Polygons in level-0 pixels that a valid spot must lie in;
            None puts no limit. An empty tuple leaves nothing valid.
    """

    layers: tuple[RasterLayer, ...] = ()
    regions: tuple[BaseGeometry, ...] | None = None

    def narrow_raster(
        self, pixels: NDArray[np.bool_], placement: Placement
    ) -> Validity:
        """Add a raster layer.

        Args:
            pixels: `(rows, columns)` booleans, True where valid.
            placement: The part of a slide level the raster spans.

        Returns:
            The band with the layer added.
        """
        return replace(self, layers=(*self.layers, RasterLayer(pixels, placement)))

    def narrow_regions(self, regions: Iterable[BaseGeometry]) -> Validity:
        """Limit the band to regions; existing regions are intersected with them.

        Args:
            regions: Polygons in level-0 pixels.

        Returns:
            The band limited to the regions, and to the earlier ones if any.
        """
        added = tuple(regions)
        if self.regions is None:
            return replace(self, regions=added)
        from shapely import unary_union

        shared = unary_union(self.regions).intersection(unary_union(added))
        return replace(self, regions=(shared,))

    def passes(self, window: Placement, min_fraction: float = 0.0) -> bool:
        """Whether a tile is valid enough to work on.

        Every raster layer must have more than `min_fraction` of the window
        valid (any valid pixel at 0), and the window must share some area with
        the regions, if there are any.

        Args:
            window: The tile, on the level it is read from.
            min_fraction: The share of the window each raster must exceed.

        Returns:
            True when every layer and the regions let the window through.
        """
        if not all(layer.passes(window, min_fraction) for layer in self.layers):
            return False
        return self.regions is None or overlaps(self.regions, window)

    def pixels(
        self,
        placement: Placement,
        shape: tuple[int, int],
        rows: slice = slice(None),
        columns: slice = slice(None),
    ) -> NDArray[np.bool_]:
        """Which pixels of a map are valid.

        A pixel counts when its centre is valid in every layer, and inside
        the regions if there are any.

        Args:
            placement: Where the map sits, on a slide level.
            shape: The map's rows and columns.
            rows: Which rows of the map to answer for; all by default.
            columns: Which columns of the map to answer for; all by default.

        Returns:
            True for each valid pixel, over the rows and columns asked for.
        """
        counts = (
            len(range(*rows.indices(shape[0]))),
            len(range(*columns.indices(shape[1]))),
        )
        valid = np.ones(counts, bool)
        for layer in self.layers:
            valid &= layer.sample(placement, shape, rows, columns)
        if self.regions is not None:
            valid &= covered_pixels(self.regions, placement, shape, rows, columns)
        return valid

    def finest(self) -> tuple[float, float] | None:
        """The smallest raster pixel of any layer, in level-0 pixels.

        Returns:
            Width and height of the finest layer's pixels along each axis, or
            None when the band has no raster layer.
        """
        sizes = [layer.pixel_size() for layer in self.layers]
        if not sizes:
            return None
        return min(w for w, _ in sizes), min(h for _, h in sizes)
