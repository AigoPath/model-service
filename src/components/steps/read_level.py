"""The `read_level` step: the slide as one image at a chosen resolution."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

import numpy as np
from pydantic import Field

from components import Contract, Items, Options, Placement, Step, Value


if TYPE_CHECKING:
    from ratiopath.openslide import OpenSlide

    from components import RunContext


class ReadLevelOptions(Options):
    """Options of `read_level`.

    Attributes:
        mpp: Microns per pixel of the level to read.
    """

    mpp: Annotated[
        float,
        Field(
            gt=0,
            allow_inf_nan=False,
            description=(
                "Microns per pixel to read the slide at: the closest slide level "
                "is read whole, so choose a coarse one for a whole-slide model."
            ),
        ),
    ]


class ReadLevel(Step):
    """Reads the slide level closest to `mpp` as one RGB image.

    `steps: [read_level, <whole-slide model>]` gives a model the whole level
    instead of tiles. The image is held in memory, so the level must fit: a
    level above the size tissue detection allows is refused. The item is
    placed over that level at scale 1 with the level's `level_mpp`.
    """

    name = "read_level"
    Options = ReadLevelOptions
    example_options: ClassVar[dict[str, Any]] = {"mpp": 0.5}
    takes: ClassVar[Value] = Value("slide", "object", (), "one")
    gives: ClassVar[Value] = Value("image", "uint8", (3, None, None), "one")
    options: ReadLevelOptions

    def link(self, incoming: Value) -> Contract:
        """The slide taken, and the image given at the resolution asked for.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """
        contract = super().link(incoming)
        gives = replace(contract.gives, resolution=self.options.mpp)
        return replace(contract, gives=gives)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Read each slide's level.

        Args:
            values: Open slides, one per item.

        Returns:
            Images `(items, 3, height, width)`, uint8.

        Raises:
            InvalidInvocation: A level is too large to read whole.
        """
        return np.stack([self._read(slide)[1] for slide in values])

    def map(self, items: Items, run: RunContext) -> Items:
        """Read the slide's level and place the image over it.

        Args:
            items: The one item whose data is the open slide.
            run: The run's artifacts; unused.

        Returns:
            One item with the slide's key and band, the image, its placement on
            the level read and the level's `level_mpp`.

        Raises:
            InvalidInvocation: The level is too large to read whole.
        """
        slide = items.values[0]
        level, image = self._read(slide)
        width, height = slide.level_dimensions[level]
        placement = Placement(
            level, 0, 0, width, height, float(slide.level_downsamples[level])
        )
        mpp_x, mpp_y = slide.slide_resolution(level)
        meta = {"level_mpp": (float(mpp_x), float(mpp_y))}
        return Items.one(
            image, placement, key=items.keys[0], meta=meta, validity=items.validity
        )

    def _read(self, slide: OpenSlide) -> tuple[int, np.ndarray]:
        """Read the level closest to `mpp`.

        Args:
            slide: The open slide.

        Returns:
            The level and its pixels, channels first.

        Raises:
            InvalidInvocation: If the level has more pixels than tissue
                detection reads.
        """
        from model_service.contracts.failures import InvalidInvocation
        from model_service.slides.tissue import MAX_PIXELS

        level = slide.closest_level(self.options.mpp)
        width, height = slide.level_dimensions[level]
        if width * height > MAX_PIXELS:
            raise InvalidInvocation(
                f"the slide's level closest to {self.options.mpp:g} µm/px is "
                f"{width}x{height} px, more than can be read whole; ask for a "
                "coarser `mpp`"
            )
        rgb = slide.read_tile(0, 0, width, height, level)
        return level, np.ascontiguousarray(rgb.transpose(2, 0, 1))
