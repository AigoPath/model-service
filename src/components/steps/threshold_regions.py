"""The `threshold_regions` step: the polygons where a score map reaches a threshold."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, ClassVar

import numpy as np
from pydantic import Field

from components import Contract, Items, Options, Step, Value


if TYPE_CHECKING:
    from rasterio.transform import Affine

    from components import RunContext
    from model_service.formats.regions import Region


class ThresholdRegionsOptions(Options):
    """Options of `threshold_regions`.

    Attributes:
        threshold: The score at or above which a cell is inside a region.
    """

    threshold: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            allow_inf_nan=False,
            description=(
                "The score at or above which a cell is inside a region, from 0 "
                "to 1. Cells no tile scored are never inside."
            ),
        ),
    ] = 0.5


class ThresholdRegions(Step):
    """Turns a score map into the regions where it reaches a threshold.

    `steps: [tiles, <segmenter>, stitch, threshold_regions, tiles, <grader>]`
    cuts the slide again only where the first model found something: each
    region is a connected run of cells (edges, not corners, connect), with
    holes where cells fall below the threshold, in level-0 pixels. The map
    keeps its channel count of one; a map with no cell at the threshold gives
    no regions, so the `tiles` after it cut nothing.
    """

    name = "threshold_regions"
    Options = ThresholdRegionsOptions
    takes: ClassVar[Value] = Value("scores", "float32", (1, None, None))
    gives: ClassVar[Value] = Value("regions", "object", ())
    options: ThresholdRegionsOptions

    def link(self, incoming: Value) -> Contract:
        """One map taken, one set of regions given.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract; it refuses many maps, which have no shared `scored` mask.
        """
        contract = super().link(incoming)
        if incoming.count == "one":
            return contract
        return replace(
            contract,
            refusal=(
                "it reads one stitched map; put a gather (`stitch`) before it "
                "to make one"
            ),
        )

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Find the regions of each map, in the map's own cells.

        Args:
            values: Score maps `(items, 1, rows, columns)`.

        Returns:
            One tuple of `Region` per map, as an object array; their
            coordinates count cells from the map's corner. `map` places them
            on the slide.
        """
        return self._found(values, None, None)

    def map(self, items: Items, run: RunContext) -> Items:
        """Find the regions of the one map and place them on the slide.

        Args:
            items: The one map, with its placement and `scored` mask.
            run: The run's artifacts; unused.

        Returns:
            One item with the map's key, placement and band whose data is a tuple
            of `Region` in level-0 pixels.

        Raises:
            ValueError: If there is not exactly one map.
        """
        from rasterio.transform import Affine

        if len(items) != 1:
            raise ValueError("threshold_regions reads one stitched map")
        placement = items.placements[0]
        pixels = placement.downsample / placement.scale
        # Cell (column, row) is at (column / scale + x) level pixels, which
        # are `downsample` level-0 pixels each.
        transform = Affine.translation(
            placement.x * placement.downsample, placement.y * placement.downsample
        ) * Affine.scale(pixels)
        found = self._found(items.values, items.meta.get("scored"), transform)
        return Items(items.keys, found, items.placements, validity=items.validity)

    def _found(
        self, maps: np.ndarray, scored: np.ndarray | None, transform: Affine | None
    ) -> np.ndarray:
        """The regions of each map.

        Args:
            maps: Score maps `(items, 1, rows, columns)`.
            scored: The cells that hold a score, or None for every cell.
            transform: Cell coordinates to the regions', or None to keep cells.

        Returns:
            An object array with a tuple of regions per map.
        """
        import rasterio.features
        from rasterio.transform import IDENTITY
        from shapely.geometry import shape

        from model_service.formats.regions import Region

        found = np.empty(len(maps), dtype=object)
        for i, scores in enumerate(maps):
            inside = scores[0] >= self.options.threshold
            if scored is not None:
                inside &= scored
            shapes = rasterio.features.shapes(
                inside.astype(np.uint8),
                mask=inside,
                connectivity=4,
                transform=IDENTITY if transform is None else transform,
            )
            regions: tuple[Region, ...] = tuple(
                Region(f"region-{n}", shape(geometry))
                for n, (geometry, _) in enumerate(shapes)
            )
            found[i] = regions
        return found
