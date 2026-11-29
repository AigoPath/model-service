"""The `mask_input` step: narrows the slide's band to a mask the run was given."""

from __future__ import annotations

from typing import TYPE_CHECKING

from components import Placement
from components._kinds.run_context import TISSUE_MASK
from components.steps._narrowing import SlideNarrowing


if TYPE_CHECKING:
    from components import RunContext, Validity


class MaskInput(SlideNarrowing):
    """Narrows the band to a mask given as the run input `tissue_mask`.

    `steps: [mask_input, tiles, <model>]` tiles the slide only where a mask
    made elsewhere (by QC, by an earlier job, by hand) says yes. The input is
    a pyramidal image over the whole slide, and any non-zero pixel means
    keep. The level read is the one closest in size to the slide's coarse
    tissue level, the level `tissue_otsu` works on, so a mask of any
    resolution can be used. The run must give the input.
    """

    name = "mask_input"

    def inputs(self) -> dict[str, bool]:
        """The mask, which the run must give.

        Returns:
            Input name to whether it is required.
        """
        return {TISSUE_MASK: True}

    def narrowed(self, band: Validity, run: RunContext) -> Validity:
        """Add the mask file as a layer over the whole slide.

        Args:
            band: Where the slide is valid so far.
            run: The run's artifacts.

        Returns:
            The band with the mask's layer added.

        Raises:
            InvalidInvocation: The input is not a readable image, or has no
                level small enough to read whole.
        """
        from model_service.slides.mask_file import read_mask

        slide = run.slide()
        level, pixels = read_mask(run.inputs[TISSUE_MASK], TISSUE_MASK, slide)
        width, height = slide.level_dimensions[level]
        placement = Placement(
            level,
            0,
            0,
            width,
            height,
            float(slide.level_downsamples[level]),
            level_size=(width, height),
        )
        return band.narrow_raster(pixels, placement)
