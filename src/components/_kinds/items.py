"""Items: what flows through a pipeline, placed on a slide.

A value is a set of items placed on a slide: the slide itself, many tiles, or
one stitched map. `Items` is some of them, with their keys, data and
`Placement`s; a split also describes the grid it cut as a `Grid`, which
gathers read to put pieces back. What an item carries beside its data is
typed: the `scored` mask of a stitched map, the `Producer` of a model's
outputs and the `Rows` of a table.

Integer coordinates on a real slide level are the ground truth of where an
item is; positions at level 0 are derived from them and never stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from components._kinds.validity import Validity


if TYPE_CHECKING:
    from numpy.typing import NDArray


type Key = tuple[int, ...]


@dataclass(frozen=True)
class Placement:
    """Where one item's data sits on a slide level.

    Attributes:
        level: The slide level the coordinates count in.
        x: Left edge, in pixels of that level.
        y: Top edge, in pixels of that level.
        width: Width, in pixels of that level.
        height: Height, in pixels of that level.
        downsample: The level's downsample from level 0.
        level_size: The level's whole width and height. Levels of a slide
            file have their own sizes, so a downsample alone does not map a
            window of one level onto another exactly; a raster layer maps
            through these sizes.
        level_mpp: The level's microns per pixel, `(x, y)`.
        scale: The resolution of the data: data pixels per pixel of the
            level. 1 for a tile read from the level; a map with one cell per
            8 level pixels has 0.125.
    """

    level: int
    x: int
    y: int
    width: int
    height: int
    downsample: float
    level_size: tuple[int, int]
    level_mpp: tuple[float, float]
    scale: float = 1.0

    @property
    def origin_level0(self) -> tuple[float, float]:
        """The top-left corner in level-0 pixels, derived from the level's."""
        return (self.x * self.downsample, self.y * self.downsample)

    def over(self, rows: int, columns: int) -> Placement:
        """The placement of a map of `rows` x `columns` cells at this scale.

        A gathered map can cover more than the level it was cut from, because
        its grid is padded to whole tiles; its cells, not its extent, say how
        far it reaches.

        Args:
            rows: The map's height in cells.
            columns: The map's width in cells.

        Returns:
            This placement with the extent the cells cover.
        """
        return replace(
            self, width=round(columns / self.scale), height=round(rows / self.scale)
        )


@dataclass(frozen=True)
class Grid:
    """How a split cut one item into tiles, for what puts them back.

    Sizes are in the pixels of the item that was cut: a slide level's for a
    slide, a map's cells for a map, whose `scale` says how many that is per
    level pixel.

    Attributes:
        source: The part of a slide level the cut item covers: the whole level
            for a slide, the map's own placement for a map. Its width and
            height are the real extent in level pixels, even when a map's
            cells reach past it; what a gather makes is placed over it.
        extent: Width and height of the item's data, `(x, y)`.
        tile_extent: Tile width and height, `(x, y)`.
        stride: Distance between neighbouring tiles, `(x, y)`.
        mpp: The microns per pixel the split was asked for, which picked the level.
        parent: The key of the item that was cut, which prefixes every tile's key.
    """

    source: Placement
    extent: tuple[int, int]
    tile_extent: tuple[int, int]
    stride: tuple[int, int]
    mpp: float
    parent: Key = ()

    @property
    def scale(self) -> float:
        """Data pixels per level pixel of the item cut; 1 for a slide."""
        return self.source.scale

    def in_level(self, size: tuple[int, int]) -> tuple[int, int]:
        """A size in the cut item's pixels, as pixels of the slide level.

        Args:
            size: Width and height in the cut item's pixels, e.g. `tile_extent`.

        Returns:
            The size in level pixels; the same numbers for a slide, whose
            `scale` is 1.
        """
        return (round(size[0] / self.scale), round(size[1] / self.scale))

    def placement(self, scale: float = 1.0) -> Placement:
        """Where the one item a gather makes sits: over what was cut.

        Args:
            scale: Data pixels per level pixel of the result.

        Returns:
            The cut item's placement, with the result's scale.
        """
        return replace(self.source, scale=scale)

    def tile(self, key: Key) -> Placement:
        """Where the tile with this key sits, in level pixels.

        Args:
            key: A tile key `(*parent, y, x)`, in the cut item's pixels.

        Returns:
            The tile's window over the level, at the cut item's scale.
        """
        width, height = self.in_level(self.tile_extent)
        return replace(
            self.source,
            x=self.source.x + round(key[-1] / self.scale),
            y=self.source.y + round(key[-2] / self.scale),
            width=width,
            height=height,
        )


def summary_shape(summaries: int) -> tuple[int | None, ...]:
    """The shape of one tile's embedding: one vector per summary.

    Args:
        summaries: How many summaries the model gives.

    Returns:
        `(dim,)` for one summary, `(summaries, dim)` for several, with `None`
        for the vector length.
    """
    return (None,) if summaries == 1 else (summaries, None)


def fits_summaries(summaries: int, shape: tuple[int | None, ...]) -> bool:
    """Whether an embedding of this shape is one vector per summary.

    Args:
        summaries: How many summaries the model gives.
        shape: One tile's embedding, without the batch axis.

    Returns:
        True when `shape` has the rank of `summary_shape(summaries)` and the
        number of vectors it fixes.
    """
    wanted = summary_shape(summaries)
    return len(shape) == len(wanted) and all(
        w is None or w == got for w, got in zip(wanted, shape, strict=True)
    )


@dataclass(frozen=True)
class Producer:
    """The model that made an item's data.

    Attributes:
        model_id: The model's ID.
        summary_names: The names of the vectors it gives per tile.
    """

    model_id: str
    summary_names: tuple[str, ...]

    def fits(self, shape: tuple[int, ...]) -> bool:
        """Whether one tile's embedding is one vector per summary of this model.

        Args:
            shape: One tile's embedding, without the batch axis.

        Returns:
            True when it fits `summary_shape`.
        """
        return fits_summaries(len(self.summary_names), shape)


@dataclass(frozen=True, eq=False)
class Rows:
    """What a table's rows came from.

    Attributes:
        grid: How the rows' tiles were cut.
        coordinates: Each row's tile corner `(x, y)` in pixels of the
            slide level, `(rows, 2)`.
    """

    grid: Grid
    coordinates: NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class Items:
    """Some items of a value: their keys, data and placements.

    A key is a tuple of the keys of an item's ancestors and its own, so items
    of nested splits have one total order; the tiles of a grid are keyed
    `(*parent, y, x)` by their corner, which sorts row-major.

    Attributes:
        keys: One key per item.
        values: The data, `(items, *shape)`; an object array for the types
            that are not arrays, such as `slide` and `regions`.
        placements: One placement per item.
        validity: Where the data means anything. A split gives every tile its
            parent's, a model step keeps it, and a gather's one item keeps the
            band of the item that was cut.
        scored: For one score map, which cells any tile covered, `(rows,
            columns)`; None when every cell counts.
        producer: The model that made the data, when one did.
        rows: For one table, where its rows came from.
    """

    keys: tuple[Key, ...]
    values: np.ndarray
    placements: tuple[Placement, ...]
    validity: Validity = field(default_factory=Validity)
    scored: NDArray[np.bool_] | None = None
    producer: Producer | None = None
    rows: Rows | None = None

    def __post_init__(self) -> None:
        """Check every item has a key, data and a placement, and `scored` fits its map.

        Raises:
            ValueError: If the counts differ, or `scored` is not one mask the
                shape of the one map's cells.
        """
        if not len(self.keys) == len(self.values) == len(self.placements):
            raise ValueError(
                f"{len(self.keys)} keys, {len(self.values)} values and "
                f"{len(self.placements)} placements must be one each per item"
            )
        if self.scored is not None and (
            len(self) != 1 or self.scored.shape != self.values.shape[-2:]
        ):
            raise ValueError(
                f"`scored` {self.scored.shape} must be the rows and columns "
                f"of one map, got {len(self)} items of {self.values.shape[1:]}"
            )

    def __len__(self) -> int:
        """The number of items."""
        return len(self.keys)

    @classmethod
    def one(
        cls,
        value: object,
        placement: Placement,
        key: Key = (),
        validity: Validity | None = None,
        scored: NDArray[np.bool_] | None = None,
        producer: Producer | None = None,
        rows: Rows | None = None,
    ) -> Items:
        """A single item.

        Args:
            value: Its data. An array is viewed, not copied, so a memory map
                stays one; anything else is held in an object array.
            placement: Where it sits.
            key: Its key.
            validity: Where it is valid; everywhere by default.
            scored: The cells of a score map that any tile covered.
            producer: The model that made the data.
            rows: Where a table's rows came from.

        Returns:
            The items.
        """
        if isinstance(value, np.ndarray):
            values = value[np.newaxis]
        else:
            values = np.empty(1, dtype=object)
            values[0] = value
        return cls(
            (key,), values, (placement,), validity or Validity(), scored, producer, rows
        )

    def with_values(self, values: np.ndarray) -> Items:
        """The same items with new data, as a step gives them.

        A `scored` mask that no longer fits the map's cells is dropped: the
        cells are new, and the step knows nothing of which were scored.

        Args:
            values: One value per item.

        Returns:
            Items with `values`, and these items' keys, placements and
            metadata.

        Raises:
            ValueError: If `values` is not one value per item.
        """
        scored = self.scored
        if scored is not None and scored.shape != values.shape[-2:]:
            scored = None
        return replace(self, values=values, scored=scored)

    def with_validity(self, validity: Validity) -> Items:
        """The same items with another band, as a step that narrows it gives them.

        Args:
            validity: The band the items now have.

        Returns:
            Items with `validity`, and these items' keys, data, placements and metadata.
        """
        return replace(self, validity=validity)

    def scored_cells(
        self, rows: slice = slice(None), columns: slice = slice(None)
    ) -> NDArray[np.bool_]:
        """Which cells of the one map were scored.

        Args:
            rows: Which rows of the map to answer for; all by default.
            columns: Which columns of the map to answer for; all by default.

        Returns:
            True for each scored cell over the rows and columns asked for;
            every cell when the map has no `scored` mask. Read-only.
        """
        scored = self.scored
        if scored is None:
            scored = np.broadcast_to(np.True_, self.values.shape[-2:])
        return scored[rows, columns]
