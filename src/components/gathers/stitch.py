"""`stitch`: averages per-tile score maps into one map placed over a slide level.

Ratiopath's memory-mapped `MaskBuilder` averages overlapping scores, with the
same arguments `score_grid` gave it, but from the split's `Grid`, so it works
on the tiles of a slide and on the tiles of a map alike. The result is one
item backed by a temporary file, which the runner releases once the next step
has read it, or after writing it when `stitch` ends the pipeline.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, ClassVar

import numpy as np
from pydantic import Field

from components import Contract, Gather, Items, Options, Placement, Value


if TYPE_CHECKING:
    from ratiopath.masks.mask_builders import MaskBuilder

    from components import Grid, RunContext


class StitchOptions(Options):
    """Options of `stitch`.

    Attributes:
        mpp: Microns per pixel of the stitched map.
    """

    mpp: Annotated[
        float | None,
        Field(
            gt=0,
            allow_inf_nan=False,
            description=(
                "Microns per pixel of the stitched map, to store one that is only "
                "a mask small; it must be a whole multiple of the tiles' scores' "
                "resolution, and each score map is averaged in blocks to reach "
                "it. Left out, the map keeps the scores' resolution."
            ),
        ),
    ] = None


def pooling(
    mpp: float, resolution: float | None, size: tuple[int | None, int | None]
) -> int:
    """The block size that turns scores at `resolution` into scores at `mpp`.

    Args:
        mpp: The resolution asked for, microns per pixel.
        resolution: The resolution of the scores, if known.
        size: The score map's height and width; `None` where not known.

    Returns:
        The edge of the blocks to average, 1 for none.

    Raises:
        ValueError: With a sentence saying why `mpp` cannot be made.
    """
    if resolution is None:
        raise ValueError(
            "the resolution of the scores is not known, so `mpp` cannot be checked; "
            "a model's output resolution follows from its input's `mpp`"
        )
    ratio = mpp / resolution
    if ratio < 1 - 1e-6:
        raise ValueError(
            f"`mpp: {mpp:g}` is finer than the scores' {resolution:g}; "
            "a map can only be made coarser"
        )
    factor = round(ratio)
    if not math.isclose(ratio, factor, rel_tol=1e-6):
        raise ValueError(
            f"`mpp: {mpp:g}` is not a whole number of times the scores' "
            f"{resolution:g} µm/px"
        )
    if any(d is not None and d % factor for d in size):
        raise ValueError(
            f"blocks of {factor} px do not divide the score maps' "
            f"{size[0]} x {size[1]} px"
        )
    return factor


class Stitch(Gather):
    """Places each tile's score map on one map, averaging where tiles overlap.

    `steps: [tiles, <model>, stitch]`. The map covers the grid of tiles, so it
    reaches past the level's edge when the last tile does; a `scored` mask
    marks the cells any tile covered, so a cell scored 0 differs from one never
    scored. The result is placed over the level the tiles were cut from, with
    the scale of its cells in `Placement.scale`; tiles cut from a map put the
    map back on the level that map sits on.
    """

    name = "stitch"
    Options = StitchOptions
    takes: ClassVar[Value] = Value("scores", "float32", ("c", None, None))
    gives: ClassVar[Value] = Value("scores", "float32", ("c", None, None), "one")
    options: StitchOptions
    _mask: MaskBuilder[np.float32, dict[str, np.ndarray]] | None = None

    def link(self, incoming: Value) -> Contract:
        """The scores taken and the map given, at the resolution asked for if any.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract; it refuses a resolution pooling cannot reach.
        """
        contract = super().link(incoming)
        mpp = self.options.mpp
        if mpp is None:
            return contract
        gives = replace(contract.gives, resolution=mpp)
        tail = [
            d if isinstance(d, int) else None
            for d in (None, None, *(incoming.shape or ()))[-2:]
        ]
        try:
            pooling(mpp, incoming.resolution, (tail[0], tail[1]))
        except ValueError as error:
            return Contract(contract.takes, gives, str(error))
        return Contract(contract.takes, gives)

    def open(self, grid: Grid, value: Value, run: RunContext) -> None:
        """Size the map from the grid and the shape of the scores.

        Args:
            grid: How the split before cut the item.
            value: The scores taken, with every size known.
            run: The run's artifacts; unused.

        Raises:
            ValueError: If the scores' shape is not fully known, or the
                resolution asked for cannot be made from them.
        """
        from ratiopath.masks.mask_builders import MaskBuilder

        shape = value.shape
        if shape is None or len(shape) != 3:
            raise ValueError(f"stitch needs scores shaped (c, h, w), got {value}")
        channels, height, width = shape
        if not (
            isinstance(channels, int)
            and isinstance(height, int)
            and isinstance(width, int)
        ):
            raise ValueError(f"stitch needs a known scores shape, got {value}")
        mpp = self.options.mpp
        self._factor = (
            1 if mpp is None else pooling(mpp, value.resolution, (height, width))
        )
        self._grid = grid
        self._mask = MaskBuilder(
            source_extents=(grid.extent[1], grid.extent[0]),
            source_tile_extent=(grid.tile_extent[1], grid.tile_extent[0]),
            output_tile_extent=(height // self._factor, width // self._factor),
            stride=(grid.stride[1], grid.stride[0]),
            n_channels=channels,
            storage="memmap",
        )

    def add(self, items: Items) -> None:
        """Add a batch of tiles' scores at their positions.

        Args:
            items: Each tile's score map, keyed `(*parent, y, x)` by its
                corner in the pixels of the item that was cut.
        """
        assert self._mask is not None
        if len(items) == 0:
            return
        values = items.values
        if self._factor > 1:
            n, c, h, w = values.shape
            f = self._factor
            values = values.reshape(n, c, h // f, f, w // f, f).mean(axis=(3, 5))
        coords = np.array([key[-2:] for key in items.keys], dtype=np.int64)
        self._mask.update_batch(batch=values, coords=coords)

    def close(self) -> Items:
        """Average the tiles and place the map over the level.

        Returns:
            One item keyed like the item that was cut: the map, backed by a
            temporary file, with its `scored` mask, `cell_size` in level
            pixels and the level's `level_mpp`.
        """
        assert self._mask is not None
        finalized = self._mask.finalize()
        values = finalized["mask"]
        counts = np.asarray(finalized["overlap_counter"])
        # The map covers the padded span, so a cell is span / cells pixels of
        # the cut item along each axis.
        scale_y, scale_x = self._mask.span / np.asarray(values.shape[1:])
        cell = float(min(scale_x, scale_y))
        grid = self._grid
        width, height = grid.in_level(grid.extent)
        placement = Placement(
            grid.level, 0, 0, width, height, grid.downsample, grid.scale / cell
        )
        meta = {
            "scored": counts.reshape(values.shape[1:]) > 0,
            "cell_size": cell / grid.scale,
            "level_mpp": grid.level_mpp,
        }
        return Items.one(values, placement, key=grid.parent, meta=meta)

    def release(self) -> None:
        """Remove the memory maps backing the result."""
        if self._mask is not None:
            self._mask.cleanup()

    def abort(self) -> None:
        """Remove the memory maps of a failed run."""
        self.release()
