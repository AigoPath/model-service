"""The `my_component` split: <what pieces it cuts one item into>.

Copy to `src/components/splits/<name>.py` and replace
`my_component`, `MyComponent` and the placeholders in <angle brackets>.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from pydantic import Field

from components import Cut, Grid, Items, Options, Placement, Split, Value


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from components import Key, RunContext


class MyComponentOptions(Options):
    """Options of the `my_component` split.

    Attributes:
        tile_size: Tile edge in pixels.
    """

    tile_size: int = Field(64, ge=1, description="Tile edge in pixels.", strict=True)


class MyComponent(Split):
    """<One sentence: which pieces it cuts the slide into>.

    `steps: [{use: my_component}, …]`. It takes one item and gives many; a
    key is `(*parent, y, x)` of the piece's corner, which sorts row by row.
    """

    name = "my_component"
    Options = MyComponentOptions
    options: MyComponentOptions
    takes: ClassVar[Value] = Value("slide", "object", (), "one")
    gives: ClassVar[Value] = Value("image", "uint8", (3, "tile_size", "tile_size"))

    @contextmanager
    def cut(self, item: Items, value: Value, run: RunContext) -> Iterator[Cut]:
        """List the non-overlapping tiles of level 0.

        Args:
            item: The slide item.
            value: What the item is declared as.
            run: The run's artifacts; `run.slide()` is the open slide.

        Yields:
            The open cut: how the slide was cut, every key, and the function
            loading tiles.
        """
        size = self.options.tile_size
        slide = run.slide()
        width, height = slide.level_dimensions[0]
        mpp_x, mpp_y = slide.slide_resolution(0)
        parent = item.keys[0]
        grid = Grid(
            level=0,
            extent=(width, height),
            tile_extent=(size, size),
            stride=(size, size),
            mpp=float(mpp_x),
            downsample=1.0,
            level_mpp=(float(mpp_x), float(mpp_y)),
            parent=parent,
        )
        keys = [
            (*parent, y, x)
            for y in range(0, max(height - size, 0) + 1, size)
            for x in range(0, max(width - size, 0) + 1, size)
        ]

        def load(chosen: Sequence[Key]) -> Items:
            tiles = [
                slide.read_tile(
                    x=key[-1], y=key[-2], extent_x=size, extent_y=size, level=0
                ).transpose(2, 0, 1)
                for key in chosen
            ]
            return Items(
                tuple(chosen),
                np.stack(tiles) if tiles else np.empty((0, 3, size, size), np.uint8),
                tuple(
                    Placement(0, key[-1], key[-2], size, size, 1.0) for key in chosen
                ),
                validity=item.validity,
            )

        yield Cut(grid, keys, load)
