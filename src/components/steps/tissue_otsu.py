"""The `tissue_otsu` step: narrows the slide's band to the tissue multi-Otsu finds."""

from __future__ import annotations

from typing import TYPE_CHECKING

from components import Placement
from components.steps._narrowing import SlideNarrowing


if TYPE_CHECKING:
    from components import RunContext, Validity


class TissueOtsu(SlideNarrowing):
    """Finds tissue on the slide's coarse level and narrows the band to it.

    Put it before `tiles` to leave empty glass out: `steps: [tissue_otsu,
    tiles, <model>]`. Detection is ratiopath's `tissue_mask` (grayscale,
    multi-Otsu, closing and opening) on the level closest to 8 µm/px, with
    transparent regions counted as white. Multi-Otsu treats only the
    brightest class as glass, so on a slide with little tissue and a large
    white fill real glass can come out as tissue: filtering then skips less,
    it never drops tissue. A slide with no level coarse enough, or too
    uniform to threshold, is refused; use a pipeline without this step.
    """

    name = "tissue_otsu"

    def narrowed(self, band: Validity, run: RunContext) -> Validity:
        """Add the tissue mask as a layer over the level it was found on.

        Args:
            band: Where the slide is valid so far.
            run: The run's artifacts.

        Returns:
            The band with the tissue layer added.

        Raises:
            InvalidInvocation: The slide has no level coarse enough for
                tissue detection or is too uniform for it.
        """
        from model_service.slides.tissue import find_tissue

        slide = run.slide()
        tissue = find_tissue(slide)
        width, height = slide.level_dimensions[tissue.level]
        placement = Placement(
            tissue.level,
            0,
            0,
            width,
            height,
            float(slide.level_downsamples[tissue.level]),
            level_size=(width, height),
        )
        return band.narrow_raster(tissue.pixels, placement)
