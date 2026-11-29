"""`tiles`: cuts a slide or a map into model-sized tiles.

The geometry is the team's code: `ratiopath.tiling.grid_tiles` places the
tiles, and `model_service.slides.tile_reader.TileReader` picks the level and
reads them. Which tiles are cut is the item's validity band's call, and
`tiles` leaves out what it rules out. What `tiles` cuts is decided by the
value before it, one mode each (see `_tile_modes.py`):

- the slide: tiles of the level closest to `mpp`, kept when the band lets
  them through;
- an image or scores map: its windows, in the map's cells; `mpp` must be the
  map's resolution, and tiles with no cell that is both scored and valid are
  skipped.

Each tile is channels-first, as models take it. Its key is `(*parent, y, x)`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from components import Contract, Problem, Split, Value
from components._kinds.tiling import (
    StrideFraction,
    TileGeometryOptions,
    ValidFraction,
)
from components.splits._tile_modes import mode_for


if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from components import Cut, Items, RunContext


class TilesOptions(TileGeometryOptions):
    """Options of `tiles`."""

    stride_fraction: StrideFraction = 0.5
    min_valid_fraction: ValidFraction = 0.0


class Tiles(Split):
    """Grid tiles of a slide level or a map, where the validity band lets them through.

    Every grid position is a key, so skipped tiles still count toward
    progress. A pipeline that wants no background, or only drawn regions,
    puts the steps that narrow the band (`tissue_otsu`, `roi`) before it. The
    grid covers at least one tile, even over an item smaller than a tile.
    """

    name = "tiles"
    Options = TilesOptions
    example_options: ClassVar[dict[str, Any]] = {"tile_size": 64, "mpp": 0.5}
    takes: ClassVar[Value] = Value("slide", "object", (), "one")
    gives: ClassVar[Value] = Value("image", "uint8", (3, "tile_size", "tile_size"))
    options: TilesOptions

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

    def tile_geometry(self) -> TilesOptions:
        """The options, whose `tile_size` and `mpp` the model after `tiles` may fill in.

        Returns:
            The options.
        """
        return self.options

    def link(self, incoming: Value) -> Contract:
        """What `tiles` takes and gives after the value that decides its mode.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract of the slide or map mode; one that refuses a value
            of another type.
        """
        mode = mode_for(incoming)
        if mode is None:
            return Contract(
                incoming,
                self.gives.resolve(self.options),
                refusal=f"it cuts the slide, an image map or a scores map, not {incoming}",
            )
        return mode.contract(self.options, incoming)

    def cut(
        self, item: Items, value: Value, run: RunContext
    ) -> AbstractContextManager[Cut]:
        """Lay out the grid over the item and read tiles from it.

        Args:
            item: The slide or map to cut.
            value: What `item` is declared as, which picks the mode.
            run: The run's artifacts.

        Returns:
            A context manager giving the open cut.

        Raises:
            InvalidInvocation: The slide is unreadable.
            ValueError: If `tile_size` or `mpp` was never filled in, or
                `value` is of a type `tiles` cannot cut.
        """
        mode = mode_for(value)
        if mode is None:
            raise ValueError(f"tiles cannot cut {value}")
        return mode.cut(self.options, item, run)
