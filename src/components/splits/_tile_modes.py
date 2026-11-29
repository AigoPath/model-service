"""What `tiles` does with each kind of value it can cut.

A mode answers for one kind of incoming value: the contract it makes with the
chain (what it takes, gives and refuses) and how it cuts the item. `tiles`
picks the mode by the incoming value's type and asks it; nothing else asks
which mode is at work. The slide and regions modes read tiles of the run's
slide through the team's `TileReader`; the map mode cuts an array a gather
made, in the cells of the map.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

from components._kinds.chained import Contract
from components._kinds.items import Grid, Items, Key, Placement
from components._kinds.split import Cut
from components._kinds.values import Value


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from contextlib import AbstractContextManager

    from components._kinds.run_context import RunContext
    from components._kinds.validity import Validity
    from components.splits.tiles import TilesOptions
    from model_service.formats.regions import Region


SLIDE_TAKES = Value("slide", "object", (), "one")
REGIONS_TAKES = Value("regions", "object", (), "one")
TILE_IMAGE = Value("image", "uint8", (3, "tile_size", "tile_size"))


def geometry(options: TilesOptions) -> tuple[int, float, int]:
    """The tile size, resolution and stride the options settle on.

    Args:
        options: The options of `tiles`.

    Returns:
        Tile edge in pixels, microns per pixel, and the stride in pixels:
        `max(1, round(stride_fraction * tile_size))`.

    Raises:
        ValueError: If `tile_size` or `mpp` was never filled in.
    """
    tile_size, mpp = options.tile_size, options.mpp
    if tile_size is None or mpp is None:
        raise ValueError("tiles needs tile_size and mpp before it cuts")
    return tile_size, mpp, max(1, round(options.stride_fraction * tile_size))


def grid_keys(
    parent: Key, extent: tuple[int, int], tile_size: int, stride: int
) -> list[Key]:
    """The keys of a grid of tiles over an item, row by row.

    The grid covers at least one tile, even over an item smaller than a tile.

    Args:
        parent: The key of the item cut.
        extent: The item's width and height.
        tile_size: Tile edge.
        stride: Distance between tiles.

    Returns:
        `(*parent, y, x)` for each tile corner, which sorts in grid order.
    """
    from ratiopath.tiling import grid_tiles

    return [
        (*parent, int(y), int(x))
        for x, y in grid_tiles(
            slide_extent=(max(extent[0], tile_size), max(extent[1], tile_size)),
            tile_extent=(tile_size, tile_size),
            stride=(stride, stride),
        )
    ]


class TileMode(ABC):
    """How `tiles` cuts one kind of incoming value."""

    @abstractmethod
    def contract(self, options: TilesOptions, incoming: Value) -> Contract:
        """What `tiles` takes and gives after `incoming`, and whether it can work on it.

        Args:
            options: The options of `tiles`.
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """

    @abstractmethod
    def cut(
        self, options: TilesOptions, item: Items, run: RunContext
    ) -> AbstractContextManager[Cut]:
        """Open the cut of one item.

        Args:
            options: The options of `tiles`.
            item: The one item to cut.
            run: The run's artifacts.

        Returns:
            A context manager giving the open cut.
        """


def tiles_of(options: TilesOptions) -> Value:
    """The value of tiles at the options' size and resolution.

    Args:
        options: The options of `tiles`.

    Returns:
        RGB tiles, many items.
    """
    return replace(TILE_IMAGE.resolve(options), resolution=options.mpp)


class SlideMode(TileMode):
    """Tiles of the run's slide at the level closest to `mpp`.

    A tile is read when the item's band lets it through, together with the
    tissue when background is skipped and the region of interest when the run
    gave one. Each tile carries the item's band, not that narrowing.
    """

    def contract(self, options: TilesOptions, incoming: Value) -> Contract:
        """Take the slide, give RGB tiles.

        Args:
            options: The options of `tiles`.
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """
        return Contract(SLIDE_TAKES, tiles_of(options))

    def gate(self, options: TilesOptions, item: Items, run: RunContext) -> Validity:
        """Where a tile may be read: the item's band, limited to the region of interest.

        Args:
            options: The options of `tiles`.
            item: The item cut.
            run: The run's artifacts.

        Returns:
            The band a tile must pass.
        """
        regions = run.regions() if options.region_of_interest != "ignored" else None
        if regions is None:
            return item.validity
        return item.validity.narrow_regions(r.geometry for r in regions)

    @contextmanager
    def cut(self, options: TilesOptions, item: Items, run: RunContext) -> Iterator[Cut]:
        """Lay out the grid over the slide level and read tiles from it.

        Args:
            options: The options of `tiles`.
            item: The slide item.
            run: The run's artifacts.

        Yields:
            The open cut.

        Raises:
            InvalidInvocation: The slide or regions file is unreadable, or
                tissue detection cannot run on the slide.
        """
        import numpy as np

        from model_service.slides.tile_reader import TileReader

        tile_size, mpp, stride = geometry(options)
        slide = run.slide()
        reader = TileReader(slide, mpp)
        extent_x, extent_y = slide.level_dimensions[reader.level]
        gate = self.gate(options, item, run)
        if options.skip_background:
            gate = gate.narrow_raster(
                run.tissue().pixels,
                Placement(reader.level, 0, 0, extent_x, extent_y, reader.downsample),
            )
        mpp_x, mpp_y = slide.slide_resolution(reader.level)
        parent = item.keys[0]
        grid = Grid(
            level=reader.level,
            extent=(extent_x, extent_y),
            tile_extent=(tile_size, tile_size),
            stride=(stride, stride),
            mpp=float(mpp),
            downsample=reader.downsample,
            level_mpp=(float(mpp_x), float(mpp_y)),
            parent=parent,
        )

        def load(chosen: Sequence[Key]) -> Items:
            """Read the chosen tiles, dropping the ones the reader skips.

            Args:
                chosen: Tile keys `(*parent, y, x)`.

            Returns:
                The tiles kept, with their placements.
            """
            placed = [
                (
                    key,
                    Placement(
                        reader.level,
                        key[-1],
                        key[-2],
                        tile_size,
                        tile_size,
                        reader.downsample,
                    ),
                )
                for key in chosen
            ]
            kept = [
                (key, placement)
                for key, placement in placed
                if gate.passes(placement, options.min_tissue_fraction)
            ]
            tiles: np.ndarray = (
                np.stack([reader.read(key[-1], key[-2], tile_size) for key, _ in kept])
                if kept
                else np.empty((0, 3, tile_size, tile_size), np.uint8)
            )
            return Items(
                tuple(key for key, _ in kept),
                tiles,
                tuple(placement for _, placement in kept),
                validity=item.validity,
            )

        yield Cut(grid, grid_keys(parent, grid.extent, tile_size, stride), load)


class RegionsMode(SlideMode):
    """Tiles of the run's slide inside the regions the value holds.

    When the run also has a region of interest, a tile must overlap what the
    two share, not each of them apart.
    """

    def contract(self, options: TilesOptions, incoming: Value) -> Contract:
        """Take regions, give RGB tiles of the slide.

        Args:
            options: The options of `tiles`.
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """
        return Contract(REGIONS_TAKES, tiles_of(options))

    def gate(self, options: TilesOptions, item: Items, run: RunContext) -> Validity:
        """The band limited to the regions the item holds, then to the region of interest.

        Args:
            options: The options of `tiles`.
            item: The item whose data is a tuple of regions.
            run: The run's artifacts.

        Returns:
            The band a tile must pass.
        """
        held: tuple[Region, ...] = item.values[0]
        within = item.with_validity(
            item.validity.narrow_regions(r.geometry for r in held)
        )
        return super().gate(options, within, run)


class MapMode(TileMode):
    """Tiles of a map a gather made, cut in its cells.

    Which cells hold data is the map's own: a tile with no scored cell is
    skipped. A map has no tissue, so `skip_background` is refused.

    Attributes:
        takes: The map it cuts, one item at the resolution `mpp` names.
    """

    def __init__(self, takes: Value) -> None:
        """Hold the kind of map this mode cuts.

        Args:
            takes: The map's declaration; a name in its shape is a size the
                tiles keep.
        """
        self.takes = takes

    def contract(self, options: TilesOptions, incoming: Value) -> Contract:
        """Take the map at `mpp`, give tiles of the same type.

        Args:
            options: The options of `tiles`.
            incoming: The value at the end of the chain so far.

        Returns:
            The contract; it refuses `skip_background`.
        """
        takes = replace(self.takes, resolution=options.mpp)
        gives = replace(
            takes,
            shape=(*(self.takes.shape or ())[:1], "tile_size", "tile_size"),
            count="many",
        ).resolve(options)
        refusal = (
            "`skip_background` looks for tissue on the slide, and a map has none; "
            "set `skip_background: false`; tiles with no scored cell are skipped anyway"
            if options.skip_background
            else None
        )
        return Contract(takes, gives, refusal)

    @contextmanager
    def cut(self, options: TilesOptions, item: Items, run: RunContext) -> Iterator[Cut]:
        """Lay out the grid over the map's cells.

        Args:
            options: The options of `tiles`.
            item: The map item; its `scored` metadata marks the cells with data.
            run: The run's artifacts, for the level's resolution.

        Yields:
            The open cut.
        """
        import numpy as np

        tile_size, mpp, stride = geometry(options)
        cells: np.ndarray = item.values[0]
        placement = item.placements[0]
        scored = item.meta.get("scored")
        channels, height, width = cells.shape
        mpp_x, mpp_y = run.slide().slide_resolution(placement.level)
        parent = item.keys[0]
        grid = Grid(
            level=placement.level,
            extent=(width, height),
            tile_extent=(tile_size, tile_size),
            stride=(stride, stride),
            mpp=float(mpp),
            downsample=placement.downsample,
            level_mpp=(float(mpp_x), float(mpp_y)),
            scale=placement.scale,
            parent=parent,
        )
        # White, as a slide read past its edge is; scores outside the map are 0.
        pad = 255 if cells.dtype == np.uint8 else 0

        def load(chosen: Sequence[Key]) -> Items:
            """Cut the chosen windows, dropping the ones with no scored cell.

            Args:
                chosen: Tile keys `(*parent, y, x)` in cells.

            Returns:
                The tiles kept, with their placements in level pixels.
            """
            kept: list[Key] = []
            tiles: list[np.ndarray] = []
            for key in chosen:
                y, x = key[-2], key[-1]
                if (
                    scored is not None
                    and not scored[y : y + tile_size, x : x + tile_size].any()
                ):
                    continue
                tile = np.full((channels, tile_size, tile_size), pad, cells.dtype)
                window = cells[:, y : y + tile_size, x : x + tile_size]
                tile[:, : window.shape[1], : window.shape[2]] = window
                kept.append(key)
                tiles.append(tile)
            return Items(
                tuple(kept),
                np.stack(tiles)
                if tiles
                else np.empty((0, channels, tile_size, tile_size), cells.dtype),
                tuple(
                    Placement(
                        placement.level,
                        placement.x + round(key[-1] / placement.scale),
                        placement.y + round(key[-2] / placement.scale),
                        round(tile_size / placement.scale),
                        round(tile_size / placement.scale),
                        placement.downsample,
                        placement.scale,
                    )
                    for key in kept
                ),
                validity=item.validity,
            )

        yield Cut(grid, grid_keys(parent, grid.extent, tile_size, stride), load)


MODES: dict[str, TileMode] = {
    "slide": SlideMode(),
    "regions": RegionsMode(),
    "image": MapMode(Value("image", "uint8", (3, None, None), "one")),
    "scores": MapMode(Value("scores", "float32", ("c", None, None), "one")),
}


def mode_for(incoming: Value) -> TileMode:
    """The mode that cuts a value; a value of another type gets the slide's, which refuses it.

    Args:
        incoming: The value at the end of the chain so far.

    Returns:
        The mode.
    """
    return MODES.get(incoming.type or "", MODES["slide"])
