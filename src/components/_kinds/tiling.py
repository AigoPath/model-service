"""The options tiling components share: how far apart tiles are and which are cut.

`tiles` cuts a slide level into a grid of model-sized tiles. Its
option types live here so any tiling component describes them in the same words; those
descriptions are what users read in a pipeline's parameter schema when a
parameter is bound to the option, and in EMPAIA's job form when an app offers it.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field


StrideFraction = Annotated[
    float,
    Field(
        ge=1 / 16,
        le=1,
        multiple_of=1 / 16,
        allow_inf_nan=False,
        description=(
            "How far apart tiles are, as a share of the tile size: a multiple "
            "of 1/16 (0.0625) from 0.0625 up to 1. 1 places tiles side by "
            "side; 0.5 overlaps them by half, for a finer result that takes "
            "about four times as long."
        ),
    ),
]
ValidFraction = Annotated[
    float,
    Field(
        ge=0,
        lt=1,
        allow_inf_nan=False,
        description=(
            "How much of a tile each mask before `tiles` must say is valid for "
            "the tile to be analysed: from 0 up to but not including 1. 0 "
            "analyses every tile with any valid pixel; 0.5 needs more than "
            "half. Drawn regions only need to share some area with the tile."
        ),
    ),
]
