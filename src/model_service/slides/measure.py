"""Measure regions on a score map against the tissue under them.

A score map and the tissue mask sit on the same slide at different
resolutions, and a region is a polygon in level-0 pixels. Everything is
compared on the finer of the two grids, in bands of rows so a map the size of
a slide level is never held whole: a pixel of that grid counts for a region
when its centre is inside the polygon, as rasterio's `geometry_mask` decides,
the same rule `slides.regions.tile_pixels` uses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from shapely.geometry.base import BaseGeometry


# Cells of the comparison grid handled at once.
BAND_CELLS = 16_000_000


@dataclass(frozen=True)
class ScoreMap:
    """A score map placed on the slide.

    Attributes:
        scores: One channel of scores `(rows, columns)`; may be a memory map.
        scored: Which cells any tile scored, or None for every cell.
        cell: Level-0 pixels per cell along each axis.
        origin: Level-0 position `(x, y)` of the map's top-left corner.
    """

    scores: NDArray[np.floating]
    scored: NDArray[np.bool_] | None
    cell: float
    origin: tuple[float, float] = (0.0, 0.0)


def tissue_share(
    positive: ScoreMap,
    threshold: float,
    tissue: NDArray[np.bool_],
    extent: tuple[int, int],
    regions: Sequence[BaseGeometry | None],
) -> list[float | None]:
    """For each region, the share of its tissue that the map scores at the threshold.

    A pixel is tissue when the mask says so and positive when its map cell is
    scored and at least `threshold`. A positive pixel off the tissue is not
    counted, so the share never passes 1 and glass inside a region lowers
    nothing.

    Args:
        positive: The score map.
        threshold: The score at or above which a cell is positive.
        tissue: The tissue mask `(rows, columns)`, which spans the whole slide.
        extent: The slide's level-0 width and height.
        regions: Polygons in level-0 pixels; None is the whole slide.

    Returns:
        Positive tissue pixels over tissue pixels per region, in order; None
        for a region with no tissue pixel.
    """
    width, height = extent
    tissue_rows, tissue_columns = tissue.shape
    map_rows, map_columns = positive.scores.shape
    step_x = min(positive.cell, width / tissue_columns)
    step_y = min(positive.cell, height / tissue_rows)
    columns = math.ceil(width / step_x)
    rows = math.ceil(height / step_y)

    centre_x = (np.arange(columns) + 0.5) * step_x
    cell_x = np.floor((centre_x - positive.origin[0]) / positive.cell).astype(np.int64)
    inside_x = (cell_x >= 0) & (cell_x < map_columns)
    cell_x = cell_x.clip(0, map_columns - 1)
    tissue_x = np.floor(centre_x / (width / tissue_columns)).astype(np.int64)
    tissue_x = tissue_x.clip(0, tissue_columns - 1)

    inside = [0] * len(regions)
    hits = [0] * len(regions)
    band = max(1, BAND_CELLS // columns)
    for first in range(0, rows, band):
        last = min(first + band, rows)
        centre_y = (np.arange(first, last) + 0.5) * step_y
        cell_y = np.floor((centre_y - positive.origin[1]) / positive.cell)
        cell_y = cell_y.astype(np.int64)
        inside_y = (cell_y >= 0) & (cell_y < map_rows)
        cell_y = cell_y.clip(0, map_rows - 1)
        tissue_y = np.floor(centre_y / (height / tissue_rows)).astype(np.int64)
        tissue_y = tissue_y.clip(0, tissue_rows - 1)

        on_tissue = tissue[tissue_y][:, tissue_x]
        covered = inside_y[:, None] & inside_x[None, :]
        scores = positive.scores[cell_y][:, cell_x] >= threshold
        if positive.scored is not None:
            scores &= positive.scored[cell_y][:, cell_x]
        scores &= covered
        for index, region in enumerate(regions):
            mask = _mask(region, (first, last), (rows, columns), (step_x, step_y))
            if mask is None:
                continue
            mask &= on_tissue
            inside[index] += int(mask.sum())
            hits[index] += int((mask & scores).sum())
    return [h / n if n else None for h, n in zip(hits, inside, strict=True)]


def _mask(
    region: BaseGeometry | None,
    band: tuple[int, int],
    shape: tuple[int, int],
    step: tuple[float, float],
) -> NDArray[np.bool_] | None:
    """The pixels of a band of rows whose centre is in a region.

    Args:
        region: A polygon in level-0 pixels; None is the whole slide.
        band: The first and one past the last row of the band.
        shape: Rows and columns of the whole grid.
        step: Level-0 pixels per grid pixel, x then y.

    Returns:
        A bool array `(band rows, columns)`, or None when the region cannot
        reach the band.
    """
    first, last = band
    columns = shape[1]
    if region is None:
        return np.ones((last - first, columns), bool)
    _, min_y, _, max_y = region.bounds
    if region.is_empty or max_y < first * step[1] or min_y > last * step[1]:
        return None
    import rasterio.features
    from rasterio.transform import Affine

    outside = rasterio.features.geometry_mask(
        geometries=[region],
        out_shape=(last - first, columns),
        transform=Affine.translation(0, first * step[1])
        * Affine.scale(step[0], step[1]),
    )
    return ~outside
