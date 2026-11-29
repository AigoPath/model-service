"""The options tiling components share: tile geometry and how tiles are chosen.

`tiles` cuts a slide level or a map into a grid of model-sized tiles. Its
option types live here so any tiling component describes them in the same words; those
descriptions are what users read in a pipeline's parameter schema when a
parameter is bound to the option, and in EMPAIA's job form when an app offers it.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from components._kinds.options import Options


# The run time grows with 1 / stride_fraction**2: 0.05 already reads 400 times
# the tiles of a side-by-side grid, and anything finer is a typo, not a request.
MIN_STRIDE_FRACTION = 0.05
StrideFraction = Annotated[
    float,
    Field(
        ge=MIN_STRIDE_FRACTION,
        le=1,
        allow_inf_nan=False,
        description=(
            "How far apart tiles are, as a share of the tile size: from 0.05 "
            "up to 1. 1 places tiles side by side; 0.5 overlaps them by half, "
            "for a finer result that takes about four times as long."
        ),
    ),
]
SkipBackground = Annotated[
    bool,
    Field(
        description=(
            "Whether tiles without tissue are skipped; they get no result. "
            "Skipping is faster and leaves empty glass out. On by default."
        )
    ),
]
TissueFraction = Annotated[
    float,
    Field(
        ge=0,
        lt=1,
        allow_inf_nan=False,
        description=(
            "How much of a tile must be tissue for it to be analysed, when "
            "background is skipped: from 0 up to but not including 1. 0 "
            "analyses every tile with any tissue; 0.5 needs at least half."
        ),
    ),
]


class TileGeometryOptions(Options):
    """Options of a component that reads tiles at a model's geometry.

    A component whose `Options` derive from this takes `tile_size` and `mpp`
    from the model directly after it wherever the file leaves them out; the
    catalog fills them in when the pipeline loads and refuses a value that
    differs from the model's. With another step in between, or no model after
    it, the file must give both.

    Attributes:
        tile_size: Tile edge in pixels.
        mpp: Microns per pixel to read at.
    """

    tile_size: int | None = Field(
        None,
        gt=0,
        description="Tile edge in pixels; the model directly after it takes when left out.",
        strict=True,
    )
    mpp: float | None = Field(
        None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Microns per pixel to read at (the closest slide level); the model "
            "directly after it takes when left out."
        ),
    )
