from __future__ import annotations

from typing import ClassVar

import numpy as np
from pydantic import Field

from components import Options, PerRun, Problem, Step, Value


class MeanIntensityOptions(Options):
    channels: int = Field(1, ge=1, le=3, description="Colour channels to score.")
    scale: PerRun[float] = Field(1.0, gt=0, description="Multiplies every score.")


class MeanIntensity(Step):
    """Test step: the mean of each colour channel of a tile, scaled."""

    name = "mean_intensity"
    Options = MeanIntensityOptions
    takes: ClassVar[Value] = Value("image", "uint8", (3, None, None))
    gives: ClassVar[Value] = Value("scores", "float32", ("channels", 1, 1))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Score each tile: one value per channel."""
        assert isinstance(self.options, MeanIntensityOptions)
        tiles = values[:, : self.options.channels].astype(np.float32)
        scores = tiles.mean(axis=(2, 3), keepdims=True) / 255 * self.options.scale
        return scores.astype(np.float32)

    @classmethod
    def hint(cls, problem: Problem) -> str | None:
        """Explain that a tile has at most three channels."""
        if problem.detail.get("option") == "channels":
            return "tiles are RGB, so pick 1, 2 or 3 channels"
        return None
