"""`image`: uint8 RGB pixels, channel first."""

from __future__ import annotations

from model_service.value_types.declaration import ValueType, array_problem


def check(data: object) -> str | None:
    """Check one item is a uint8 array of 3 channels, height and width.

    Args:
        data: One item's data.

    Returns:
        A sentence, or None.
    """
    return array_problem(data, "image", "uint8", (3,), channels=3)


VALUE_TYPE = ValueType(
    name="image",
    description="uint8 RGB pixels, shaped (3, height, width).",
    check=check,
)
