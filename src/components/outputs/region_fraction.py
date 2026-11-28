"""`region_fraction`: per region, the share of its tissue that scores at or above a threshold.

`model_service.slides.measure` compares the stitched score map with the run's
tissue mask under each region, with ratiopath's and rasterio's geometry. The
denominator is the tissue pixels of the region, so glass inside a drawn polygon
does not lower the share.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from pydantic import Field

from components import Options, Output, Value
from components._kinds.run_context import REGION_OF_INTEREST, TISSUE
from model_service.formats import region_values


if TYPE_CHECKING:
    from pathlib import Path

    from components import Destination, Grid, Items, RunContext


WHOLE_SLIDE = "slide"


class RegionFractionOptions(Options):
    """Options of `region_fraction`.

    Attributes:
        threshold: The score at or above which a pixel counts.
    """

    threshold: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            allow_inf_nan=False,
            description="The score at or above which a pixel counts, from 0 to 1.",
        ),
    ] = 0.5


class RegionFraction(Output):
    """The share of each region's tissue whose score reaches the threshold.

    `outputs: {purity: {use: region_fraction}}` after a `stitch`. Writes
    `<name>.json` in the `region_values` format, one value per region of the
    run's `region_of_interest` in its order, or one value, `slide`, for the
    whole slide when the run has none. A pixel is tissue by the run's tissue
    mask and positive when the score map's cell under it was scored by some
    tile and is at or above the threshold; a region with no tissue pixel has no
    value. The map and the mask are compared on the finer of their grids, and a
    pixel belongs to a region when its centre is inside the polygon.
    """

    name = "region_fraction"
    Options = RegionFractionOptions
    example_options: ClassVar[dict[str, Any]] = {}
    takes: ClassVar[Value] = Value("scores", "float32", (1, None, None), "one")
    gives: ClassVar[Value] = Value("region_values", "object", (), "one")
    options: RegionFractionOptions

    def inputs(self) -> dict[str, bool]:
        """The regions to measure; without them the whole slide is measured.

        Returns:
            Input name to whether it is required.
        """
        return {REGION_OF_INTEREST: False}

    def reads(self) -> frozenset[str]:
        """The tissue mask, whose pixels are the denominator.

        Returns:
            Names of the run artifacts read.
        """
        return frozenset({TISSUE})

    def open(
        self, destination: Destination, value: Value, run: RunContext, grid: Grid | None
    ) -> None:
        """Hold the run for its regions and tissue mask.

        Args:
            destination: Where to write.
            value: The map taken; unused.
            run: The run's artifacts.
            grid: How the last split cut the slide; unused.
        """
        self._run = run
        self._path: Path = destination.path(region_values.FORMAT.extension)
        self._item: Items | None = None

    def add(self, items: Items) -> None:
        """Hold the one score map.

        Args:
            items: The stitched map, with its placement and `scored` mask.

        Raises:
            ValueError: If more than one item comes.
        """
        if self._item is not None or len(items) != 1:
            raise ValueError("region_fraction measures one stitched score map")
        self._item = items

    def close(self) -> Path:
        """Measure each region and write its share.

        Returns:
            The written file.

        Raises:
            ValueError: If no map came.
            InvalidInvocation: The regions are unreadable, or tissue detection
                cannot run on the slide.
        """
        from model_service.slides.measure import ScoreMap, tissue_share

        if self._item is None:
            raise ValueError("region_fraction got no score map to measure")
        item, run = self._item, self._run
        placement = item.placements[0]
        regions = run.regions()
        shares = tissue_share(
            ScoreMap(
                scores=item.values[0][0],
                scored=item.meta.get("scored"),
                cell=placement.downsample / placement.scale,
                origin=placement.origin_level0,
            ),
            self.options.threshold,
            run.tissue().pixels,
            run.slide().level_dimensions[0],
            [None] if regions is None else [r.geometry for r in regions],
        )
        ids = [WHOLE_SLIDE] if regions is None else [r.id for r in regions]
        region_values.write(
            self._path,
            tuple(
                region_values.RegionValue(region_id, share)
                for region_id, share in zip(ids, shares, strict=True)
            ),
        )
        return self._path
