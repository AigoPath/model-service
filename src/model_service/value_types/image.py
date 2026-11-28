"""`image`: uint8 RGB pixels, channel first."""

from __future__ import annotations

import numpy as np

from model_service.value_types.declaration import ValueType, array_problem
from model_service.value_types.raw import RawEncoding


def check(data: object) -> str | None:
    """Check one item is a uint8 array of 3 channels, height and width.

    Args:
        data: One item's data.

    Returns:
        A sentence, or None.
    """
    return array_problem(data, "image", "uint8", (3,), channels=3)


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
    description=(
        "uint8 RGB pixels, shaped (3, height, width); an image read from a "
        "slide level has that level's `level_mpp`."
    ),
    check=check,
    fields=("level_mpp",),
    raw_encoding=ImageEncoding(),
)
