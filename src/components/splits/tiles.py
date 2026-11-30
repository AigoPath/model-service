"""`tiles`: cuts the slide into model-sized tiles.

The geometry is the team's code: `ratiopath.tiling.grid_tiles` places the
tiles, and `components.slides.tile_reader.TileReader` picks the level
closest to `mpp` and reads them. Which tiles are cut is the slide's validity
band's call, and `tiles` leaves out what it rules out.

Each tile is channels-first, as models take it. Its key is `(y, x)`.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

from components import (
    Contract,
    Cut,
    Grid,
    Items,
    Split,
    StrideFraction,
    TileGeometryOptions,
    ValidFraction,
    Value,
)


if TYPE_CHECKING:
    from collections.abc import Iterator

    from components import Key, RunContext


class TilesOptions(TileGeometryOptions):
    """Options of `tiles`."""

    stride_fraction: StrideFraction = 0.5
    min_valid_fraction: ValidFraction = 0.0


# Overlapping tiles line up on cells of gcd(tile, stride) pixels, and a gather
# that averages them holds one value per cell: a stride of 169 px under 512 px
# tiles would make 1 px cells, a map the size of the level. A stride keeps at
# least this share of the tile as their common divisor.
CELLS_PER_TILE = 16


def aligned_stride(tile_size: int, stride_fraction: float) -> int:
    """The stride closest to the share asked for that lines up with the tile.

    Args:
        tile_size: Tile edge in pixels.
        stride_fraction: The stride asked for, as a share of the tile.

    Returns:
        The stride in pixels closest to `stride_fraction * tile_size`, at
        least 1, whose common divisor with the tile is at least a sixteenth
        of the tile; the larger of two equally close.
    """
    wanted = max(1, round(stride_fraction * tile_size))
    aligned = (
        stride
        for stride in range(1, tile_size + 1)
        if math.gcd(stride, tile_size) * CELLS_PER_TILE >= tile_size
    )
    return min(aligned, key=lambda stride: (abs(stride - wanted), -stride))


def geometry(options: TilesOptions) -> tuple[int, float, int]:
    """The tile size, resolution and stride the options settle on.

    Args:
        options: The options of `tiles`.

    Returns:
        Tile edge in pixels, microns per pixel, and the stride in pixels
        (`aligned_stride`).

    Raises:
        ValueError: If `tile_size` or `mpp` was never filled in.
    """
    tile_size, mpp = options.tile_size, options.mpp
    if tile_size is None or mpp is None:
        raise ValueError("tiles needs tile_size and mpp before it cuts")
    return tile_size, mpp, aligned_stride(tile_size, options.stride_fraction)


def grid_keys(extent: tuple[int, int], tile_size: int, stride: int) -> list[Key]:
    """The keys of a grid of tiles over a level, row by row.

    The grid covers at least one tile, even over a level smaller than a tile.

    Args:
        extent: The level's width and height.
        tile_size: Tile edge.
        stride: Distance between tiles.

    Returns:
        `(y, x)` for each tile corner, which sorts in grid order.
    """
    from ratiopath.tiling import grid_tiles

    return [
        (int(y), int(x))
        for x, y in grid_tiles(
            slide_extent=(max(extent[0], tile_size), max(extent[1], tile_size)),
            tile_extent=(tile_size, tile_size),
            stride=(stride, stride),
        )
    ]


class Tiles(Split):
    """Grid tiles of a slide level, where the validity band lets them through.

    Every grid position is a key, so skipped tiles still count toward
    progress. A pipeline that wants no background, or only drawn regions,
    puts the steps that narrow the band (`tissue_otsu`, `roi`) before it. A
    tile is read when every raster of the band says more than
    `min_valid_fraction` of it is valid, and the regions, if any, share some
    area with it. The grid covers at least one tile, even over a level
    smaller than a tile.
    """

    name = "tiles"
    Options = TilesOptions
    example_options: ClassVar[dict[str, Any]] = {"tile_size": 64, "mpp": 0.5}
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = Value(
        type="image", dtype="uint8", shape=(3, "tile_size", "tile_size")
    )
    options: TilesOptions

    def tile_geometry(self) -> TilesOptions:
        """The options, whose `tile_size` and `mpp` the model after `tiles` may fill in.

        Returns:
            The options.
        """
        return self.options

    def link(self, incoming: Value) -> Contract:
        """The slide taken, RGB tiles given at the resolution `mpp` names.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """
        contract = super().link(incoming)
        return replace(
            contract, gives=replace(contract.gives, resolution=self.options.mpp)
        )

    @contextmanager
    def cut(self, item: Items, run: RunContext) -> Iterator[Cut]:
        """Lay out the grid over the slide level and read tiles from it.

        Args:
            item: The slide item.
            run: The run's artifacts.

        Yields:
            The open cut.

        Raises:
            InvalidInvocation: The slide is unreadable.
            ValueError: If `tile_size` or `mpp` was never filled in.
        """
        import numpy as np

        from components.slides.tile_reader import TileReader

        tile_size, mpp, stride = geometry(self.options)
        reader = TileReader(run.slide(), mpp)
        level = run.level_placement(reader.level)
        grid = Grid(
            source=level,
            tile_extent=(tile_size, tile_size),
            stride=(stride, stride),
            mpp=float(mpp),
        )
        min_fraction = self.options.min_valid_fraction

        def load(key: Key) -> Items:
            """Read the tile at a key, unless the band rules it out.

            Args:
                key: A tile key `(y, x)`.

            Returns:
                The tile with its placement, or no item.
            """
            placement = grid.tile(key)
            if not item.validity.passes(placement, min_fraction):
                empty = np.empty((0, 3, tile_size, tile_size), np.uint8)
                return Items((), empty, (), item.validity)
            y, x = key
            return Items.one(
                reader.read(x, y, tile_size), placement, key, item.validity
            )

        yield Cut(grid, grid_keys((level.width, level.height), tile_size, stride), load)
