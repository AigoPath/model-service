"""`image`: uint8 RGB pixels, channel first."""

from __future__ import annotations

import numpy as np

from model_service.value_types.declaration import ValueType
from model_service.value_types.raw import RawEncoding


class ImageEncoding(RawEncoding):
    """A request body of pixels channels last, as clients send tiles."""

    def decode(self, data: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
        """Read `(height, width, 3)` pixels as `(3, height, width)`.

        Args:
            data: The decompressed body.
            dtype: The pixels' NumPy dtype.
            shape: `(3, height, width)`; a size may be -1.

        Returns:
            The pixels channels first.
        """
        _, height, width = shape
        pixels = np.frombuffer(data, dtype=dtype).reshape(height, width, 3)
        return pixels.transpose(2, 0, 1)


VALUE_TYPE = ValueType(
    name="image",
    description=("uint8 RGB pixels, shaped (3, height, width)."),
    raw_encoding=ImageEncoding(),
)
