"""`tiles`: cuts a slide, regions or a map into model-sized tiles.

The geometry is the team's code: `ratiopath.tiling.grid_tiles` places the
tiles, and `model_service.slides.tile_reader.TileReader` picks the level and
drops tiles outside the tissue or the regions. What `tiles` cuts is decided
by the value before it, one mode each (see `_tile_modes.py`):

- the slide: tiles of the level closest to `mpp`, without background and
  outside the region of interest;
- regions: tiles of the run's slide inside them, and inside the region of
  interest too if the run has one;
- an image or scores map: its windows, in the map's cells; `mpp` must be the
  map's resolution, tiles with no scored cell are skipped and `skip_background`
  is refused.

Each tile is channels-first, as models take it. Its key is `(*parent, y, x)`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import Field

from components import Contract, Problem, Split, Value
from components._kinds.run_context import REGION_OF_INTEREST, TISSUE
from components._kinds.tiling import (
    SkipBackground,
    StrideFraction,
    TileGeometryOptions,
    TissueFraction,
)
from components.splits._tile_modes import mode_for


if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from components import Cut, Items, RunContext


class TilesOptions(TileGeometryOptions):
    """Options of `tiles`."""

    region_of_interest: Literal["required", "optional", "ignored"] = Field(
        "optional",
        description=(
            "Whether a run must give regions of interest (`required`), may "
            "(`optional`) or may not (`ignored`), as a `regions` file; only "
            "tiles of a slide that overlap a region are read. A map's tiles "
            "do not follow it."
        ),
    )
    stride_fraction: StrideFraction = 0.5
    skip_background: SkipBackground = True
    min_tissue_fraction: TissueFraction = 0.0


class Tiles(Split):
    """Grid tiles of a slide level or a map, without background or tiles outside the regions.

    Every grid position is a key, so skipped tiles still count toward
    progress. The grid covers at least one tile, even over an item smaller
    than a tile.
    """

    name = "tiles"
    Options = TilesOptions
    example_options: ClassVar[dict[str, Any]] = {
        "tile_size": 64,
        "mpp": 0.5,
        "skip_background": False,
    }
    takes: ClassVar[Value] = Value("slide", "object", (), "one")
    gives: ClassVar[Value] = Value("image", "uint8", (3, "tile_size", "tile_size"))
    options: TilesOptions

    def inputs(self) -> dict[str, bool]:
        """The region of interest, unless it is ignored.

        Returns:
            Input name to whether it is required.
        """
        roi = self.options.region_of_interest
        if roi == "ignored":
            return {}
        return {REGION_OF_INTEREST: roi == "required"}

    def reads(self) -> frozenset[str]:
        """The tissue mask, when background is skipped.

        Returns:
            Names of the run artifacts read.
        """
        return frozenset({TISSUE}) if self.options.skip_background else frozenset()

    @classmethod
    def hint(cls, problem: Problem) -> str | None:
        """Teach the geometry options.

        Args:
            problem: The failed check.

        Returns:
            How to fix a geometry mistake, or None.
        """
        if problem.detail.get("option") in {"tile_size", "mpp"}:
            return (
                "leave `tile_size` and `mpp` out so the model after `tiles` sets "
                "them; with a step in between, or no model, set both"
            )
        return None

    def link(self, incoming: Value) -> Contract:
        """What `tiles` takes and gives after the value that decides its mode.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract of the slide, regions or map mode.
        """
        return mode_for(incoming).contract(self.options, incoming)

    def cut(
        self, item: Items, value: Value, run: RunContext
    ) -> AbstractContextManager[Cut]:
        """Lay out the grid over the item and read tiles from it.

        Args:
            item: The slide, regions or map to cut.
            value: What `item` is declared as, which picks the mode.
            run: The run's artifacts.

        Returns:
            A context manager giving the open cut.

        Raises:
            InvalidInvocation: The slide or regions file is unreadable, or
                tissue detection cannot run on the slide.
            ValueError: If `tile_size` or `mpp` was never filled in.
        """
        return mode_for(value).cut(self.options, item, run)
