"""Items: what flows through a pipeline, placed on a slide.

A value is a set of items placed on a slide: the slide itself, many tiles, or
one stitched map. `Items` is some of them, with their keys, data and
`Placement`s; a split also describes the grid it cut as a `Grid`, which
gathers and outputs read to put pieces back.

Integer coordinates on a real slide level are the ground truth of where an
item is; positions at level 0 are derived from them and never stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from components._kinds.validity import Validity


if TYPE_CHECKING:
    from collections.abc import Mapping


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
        scale: The resolution of the data: data pixels per pixel of the
            level. 1 for a tile read from the level; a map with one cell per
            8 level pixels has 0.125.
        level_size: The level's whole width and height, when known. Levels of a
            slide file have their own sizes, so a downsample alone does not
            map a window of one level onto another exactly; a raster layer
            uses these sizes where both are given.
    """

    level: int
    x: int
    y: int
    width: int
    height: int
    downsample: float
    scale: float = 1.0
    level_size: tuple[int, int] | None = None

    @property
    def origin_level0(self) -> tuple[float, float]:
        """The top-left corner in level-0 pixels, derived from the level's."""
        return (self.x * self.downsample, self.y * self.downsample)

    @property
    def extent_level0(self) -> tuple[float, float]:
        """The width and height in level-0 pixels, derived from the level's."""
        return (self.width * self.downsample, self.height * self.downsample)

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
        level: The slide level the item sits on.
        extent: Width and height of the item, `(x, y)`.
        tile_extent: Tile width and height, `(x, y)`.
        stride: Distance between neighbouring tiles, `(x, y)`.
        mpp: The microns per pixel the split was asked for, which picked the level.
        downsample: The level's downsample from level 0.
        level_mpp: The level's microns per pixel, `(x, y)`.
        scale: Data pixels per level pixel of the item cut; 1 for a slide.
        parent: The key of the item that was cut, which prefixes every tile's key.
    """

    level: int
    extent: tuple[int, int]
    tile_extent: tuple[int, int]
    stride: tuple[int, int]
    mpp: float
    downsample: float
    level_mpp: tuple[float, float]
    scale: float = 1.0
    parent: Key = ()

    def in_level(self, size: tuple[int, int]) -> tuple[int, int]:
        """A size in the cut item's pixels, as pixels of the slide level.

        Args:
            size: Width and height in the cut item's pixels, e.g. `extent`.

        Returns:
            The size in level pixels; the same numbers for a slide, whose
            `scale` is 1.
        """
        return (round(size[0] / self.scale), round(size[1] / self.scale))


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
        meta: What the value type declares beside the data and the producer
            adds, e.g. a model's `model_id` or a gathered map's `scored` mask.
        validity: Where the data means anything. A split gives every tile its
            parent's, a model step keeps it, and a gather's one item keeps the
            band of the item that was cut.
    """

    keys: tuple[Key, ...]
    values: np.ndarray
    placements: tuple[Placement, ...]
    meta: Mapping[str, Any] = field(default_factory=dict)
    validity: Validity = field(default_factory=Validity)

    def __post_init__(self) -> None:
        """Check every item has a key, data and a placement.

        Raises:
            ValueError: If the counts differ.
        """
        if not len(self.keys) == len(self.values) == len(self.placements):
            raise ValueError(
                f"{len(self.keys)} keys, {len(self.values)} values and "
                f"{len(self.placements)} placements must be one each per item"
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
        meta: Mapping[str, Any] | None = None,
        validity: Validity | None = None,
    ) -> Items:
        """A single item.

        Args:
            value: Its data. An array is viewed, not copied, so a memory map
                stays one; anything else is held in an object array.
            placement: Where it sits.
            key: Its key.
            meta: Its metadata.
            validity: Where it is valid; everywhere by default.

        Returns:
            The items.
        """
        if isinstance(value, np.ndarray):
            values = value[np.newaxis]
        else:
            values = np.empty(1, dtype=object)
            values[0] = value
        return cls((key,), values, (placement,), meta or {}, validity or Validity())

    def with_values(self, values: np.ndarray) -> Items:
        """The same items with new data, as a step gives them.

        Args:
            values: One value per item.

        Returns:
            Items with `values`, and these items' keys, placements and metadata.

        Raises:
            ValueError: If `values` is not one value per item.
        """
        return replace(self, values=values)

    def with_validity(self, validity: Validity) -> Items:
        """The same items with another band, as a step that narrows it gives them.

        Args:
            validity: The band the items now have.

        Returns:
            Items with `validity`, and these items' keys, data, placements and metadata.
        """
        return replace(self, validity=validity)
