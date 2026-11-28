"""`slide`: the slide itself, a lazy handle on its pyramid that is never loaded whole."""

from __future__ import annotations

import numpy as np

from model_service.value_types.declaration import ValueType


def check(data: object) -> str | None:
    """Refuse an array, which would mean the slide was read whole.

    Args:
        data: One item's data.

    Returns:
        A sentence, or None.
    """
    if isinstance(data, np.ndarray):
        return "slide data is a lazy handle on the pyramid, not a loaded array"
    return None


VALUE_TYPE = ValueType(
    name="slide",
    description="A lazy handle on the slide's pyramid, never loaded whole.",
    check=check,
)
