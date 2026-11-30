"""`stitch`: averages per-tile score maps into one map placed over a slide level.

Ratiopath's memory-mapped `MaskBuilder` averages overlapping scores, with the
same arguments `score_grid` gave it, but from the split's `Grid`. The result
is one item backed by a temporary file, which the runner releases once the
next step has read it, or after writing it when `stitch` ends the pipeline.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from components import Gather, Items, Problem, Value


if TYPE_CHECKING:
    from ratiopath.masks.mask_builders import MaskBuilder

    from components import Grid, Producer, Spacing


# MaskBuilder averages on cells of gcd(tile, stride * out) / out level pixels,
# `out` being a score map's edge: a 512 px tile cut 169 px apart with one
# score each gives 1 px cells, a map as large as the level. A score pixel may
# span at most this many cells along an axis.
MAX_CELLS_PER_SCORE = 16


class Stitch(Gather):
    """Places each tile's score map on one map, averaging where tiles overlap.

    `steps: [tiles, <model>, stitch]`. The map covers the grid of tiles, so it
    reaches past the level's edge when the last tile does; a `scored` mask
    marks the cells any tile covered, so a cell scored 0 differs from one never
    scored. The result is placed over the level the tiles were cut from, with
    the scale of its cells in `Placement.scale`. A pipeline whose stride
    would split each score pixel into more than 16 cells along an axis fails
    to load. Tiles arrive in key order, so overlapping scores sum in the same
    order on every run and the map is the same to the bit.
    """

    name = "stitch"
    ordered = True
    takes: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=("c", None, None)
    )
    gives: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=("c", None, None), count="one"
    )
    _mask: MaskBuilder[np.float32, dict[str, np.ndarray]] | None = None

    def check_spacing(self, spacing: Spacing, value: Value) -> Problem | None:
        """Refuse tiles whose stride would split each score into too many cells.

        Args:
            spacing: The tiles the split before it cuts.
            value: The scores taken, `(c, h, w)`.

        Returns:
            The problem, or None when every score pixel spans at most
            `MAX_CELLS_PER_SCORE` cells along each axis, or the scores' size
            is not known.
        """
        shape = value.shape
        if shape is None or len(shape) != 3:
            return None
        tile, stride = spacing.tile, spacing.stride
        for edge in shape[1:]:
            if not isinstance(edge, int):
                return None
            common = math.gcd(tile, stride * edge)
            cells = tile // common
            if cells > MAX_CELLS_PER_SCORE:
                return Problem(
                    "stride",
                    f"a stride of {stride} px under tile_size {tile} would make "
                    f"{self.label} average on cells of {common / edge:g} px, "
                    f"{cells} to a score pixel of {tile / edge:g} px along an "
                    f"axis; at most {MAX_CELLS_PER_SCORE}",
                    f"A stride for which gcd({tile}, stride * {edge}) is at "
                    f"least {tile / MAX_CELLS_PER_SCORE:g}",
                )
        return None

    def open(self, grid: Grid, value: Value, producer: Producer | None) -> None:
        """Size the map from the grid and the shape of the scores.

        Args:
            grid: How the split before cut the item.
            value: The scores taken, with every size known.
            producer: The model that makes the items; unused.

        Raises:
            ValueError: If the scores' shape is not fully known.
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
        self._grid = grid
        self._mask = MaskBuilder(
            source_extents=(grid.extent[1], grid.extent[0]),
            source_tile_extent=(grid.tile_extent[1], grid.tile_extent[0]),
            output_tile_extent=(height, width),
            stride=(grid.stride[1], grid.stride[0]),
            n_channels=channels,
            storage="memmap",
        )

    def add(self, items: Items) -> None:
        """Add a batch of tiles' scores at their positions.

        Args:
            items: Each tile's score map, keyed `(y, x)` by its corner in
                level pixels.
        """
        assert self._mask is not None
        if len(items) == 0:
            return
        coords = np.array(items.keys, dtype=np.int64)
        self._mask.update_batch(batch=items.values, coords=coords)

    def close(self) -> Items:
        """Average the tiles and place the map over the level.

        Returns:
            One item keyed `()`: the map, backed by a temporary file, with its
            `scored` mask, placed over the level at the scale of its cells.
        """
        assert self._mask is not None
        finalized = self._mask.finalize()
        values = finalized["mask"]
        counts = np.asarray(finalized["overlap_counter"])
        # The map covers the padded span, so a cell is span / cells level
        # pixels along each axis.
        scale_y, scale_x = self._mask.span / np.asarray(values.shape[1:])
        cell = float(min(scale_x, scale_y))
        return Items.one(
            values,
            replace(self._grid.source, scale=1 / cell),
            scored=counts.reshape(values.shape[1:]) > 0,
        )

    def release(self) -> None:
        """Remove the memory maps backing the result."""
        if self._mask is not None:
            self._mask.cleanup()
