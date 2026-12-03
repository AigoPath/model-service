from __future__ import annotations

from typing import ClassVar

import numpy as np

from components import Transform, Value


class ColourHistogram(Transform):
    """Test transform: an embedding no model makes, one mean per colour channel."""

    name = "colour_histogram"
    takes: ClassVar[Value] = Value(type="image", dtype="uint8", shape=(3, None, None))
    gives: ClassVar[Value] = Value(type="embedding", dtype="float32", shape=(1, 3))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """One vector per tile: the channel means."""
        return values.mean(axis=(2, 3))[:, None, :].astype(np.float32)
