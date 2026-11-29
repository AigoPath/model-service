"""The `score_threshold` step: narrows the slide's band to where a stitched score map is high."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, ClassVar

import numpy as np
from pydantic import Field

from components import Contract, Items, Options, Step, Value


if TYPE_CHECKING:
    from components import RunContext


# Rows of the map compared with the threshold at once, so a map the size of a
# slide level is never held as floats beside its boolean result.
ROWS_AT_ONCE = 1024


class ScoreThresholdOptions(Options):
    """Options of `score_threshold`.

    Attributes:
        threshold: The score at or above which a cell is valid.
    """

    threshold: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            allow_inf_nan=False,
            description=(
                "The score at or above which a cell stays valid, from 0 to 1. "
                "Cells no tile scored are never valid."
            ),
        ),
    ] = 0.5


class ScoreThreshold(Step):
    """Turns a stitched score map into a limit on where later steps work.

    `steps: [tissue_otsu, tiles, <segmenter>, stitch, score_threshold, tiles,
    <grader>]` cuts the slide again only where the first model found
    something. The step gives back the run's slide; its band is the map's own
    band, which holds every earlier narrowing, with a layer added that is
    valid where the map reaches the threshold and some tile scored it. A map
    with no such cell leaves nothing valid, so the `tiles` after it cut
    nothing.
    """

    name = "score_threshold"
    Options = ScoreThresholdOptions
    takes: ClassVar[Value] = Value("scores", "float32", (1, None, None))
    gives: ClassVar[Value] = Value("slide", "object", (), "one")
    options: ScoreThresholdOptions

    def link(self, incoming: Value) -> Contract:
        """One map taken, the slide given.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract; it refuses many maps, which have no shared `scored` mask.
        """
        contract = super().link(incoming)
        contract = replace(contract, gives=replace(contract.gives, count="one"))
        if incoming.count == "one":
            return contract
        return replace(
            contract,
            refusal=(
                "it reads one stitched map; put a gather (`stitch`) before it "
                "to make one"
            ),
        )

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Refuse: the slide this step gives is the run's, which only `map` has.

        Args:
            values: Score maps; unused.

        Raises:
            TypeError: Always.
        """
        raise TypeError(
            "score_threshold gives the run's slide; use it as a pipeline step"
        )

    def map(self, items: Items, run: RunContext) -> Items:
        """Give the slide, limited to the cells of the map at the threshold.

        Args:
            items: The one map, with its placement, `scored` mask and band.
            run: The run's artifacts, for the slide.

        Returns:
            The run's slide, under the map's key, whose band is the map's with
            the new layer added.

        Raises:
            ValueError: If there is not exactly one map.
        """
        if len(items) != 1:
            raise ValueError("score_threshold reads one stitched map")
        scores = items.values[0][0]
        scored = items.meta.get("scored")
        positive = np.empty(scores.shape, bool)
        for first in range(0, len(scores), ROWS_AT_ONCE):
            rows = slice(first, first + ROWS_AT_ONCE)
            positive[rows] = scores[rows] >= self.options.threshold
            if scored is not None:
                positive[rows] &= scored[rows]
        placement = items.placements[0].over(*positive.shape)
        band = items.validity.narrow_raster(positive, placement)
        return replace(run.slide_item(), keys=items.keys, validity=band)
