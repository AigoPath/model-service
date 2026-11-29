"""RunContext: the run's own artifacts, which any component may read.

The flowing value stays one thing; the slide and the inputs the run was given,
such as the regions a user drew, belong to the run. A component declares the
inputs it reads (`inputs()` on `Component`), and the run opens each on first
use.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, Self

from components._kinds.items import Items, Placement


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path
    from types import TracebackType

    from ratiopath.openslide import OpenSlide

    from model_service.formats.regions import Region


SLIDE = "slide"
REGION_OF_INTEREST = "region_of_interest"
TISSUE_MASK = "tissue_mask"


class RunContext:
    """What a run holds for the components that read it.

    Use it as a context manager: leaving it closes the slide.

    Attributes:
        work_dir: A directory for what the run writes before it is moved to
            its destination.
        inputs: Local paths of the run's inputs by name: `slide` always, and
            e.g. `region_of_interest`.
    """

    def __init__(self, work_dir: Path, inputs: Mapping[str, Path]) -> None:
        """Hold the run's directory and inputs; nothing is opened yet.

        Args:
            work_dir: Where the run writes.
            inputs: Local paths of the run's inputs by name.
        """
        self.work_dir = work_dir
        self.inputs = dict(inputs)
        self._stack = ExitStack()
        self._slide: OpenSlide | None = None
        self._regions_read = False
        self._regions: tuple[Region, ...] | None = None

    def __enter__(self) -> Self:
        """Start the run's lifetime."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Close the slide if it was opened."""
        self._stack.close()

    def slide(self) -> OpenSlide:
        """The run's slide, opened on first use and closed with the run.

        Returns:
            The open slide.

        Raises:
            InvalidInvocation: The input is not a readable slide.
        """
        if self._slide is None:
            from model_service.slides.tile_reader import open_slide

            self._slide = self._stack.enter_context(
                open_slide(self.inputs[SLIDE], SLIDE)
            )
        return self._slide

    def level_placement(self, level: int) -> Placement:
        """The whole of a slide level, as a placement.

        Args:
            level: The slide level.

        Returns:
            A placement over the level at scale 1, with the level's real size,
            downsample and resolution.
        """
        slide = self.slide()
        width, height = slide.level_dimensions[level]
        mpp_x, mpp_y = slide.slide_resolution(level)
        return Placement(
            level,
            0,
            0,
            width,
            height,
            float(slide.level_downsamples[level]),
            (width, height),
            (float(mpp_x), float(mpp_y)),
        )

    def slide_item(self) -> Items:
        """The slide as the one item a pipeline starts from.

        Returns:
            One item whose data is the open slide, placed over level 0.
        """
        return Items.one(self.slide(), self.level_placement(0))

    def regions(self) -> tuple[Region, ...] | None:
        """The regions of interest the run was given, read on first use.

        Returns:
            The regions in level-0 pixels, or None when the run gave none.

        Raises:
            InvalidInvocation: The input is not readable regions.
        """
        if not self._regions_read:
            path = self.inputs.get(REGION_OF_INTEREST)
            if path is not None:
                from model_service.slides.tile_reader import read_regions

                self._regions = read_regions(path)
            self._regions_read = True
        return self._regions
