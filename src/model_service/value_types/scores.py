"""`scores`: float score maps, shaped (channels, height, width)."""

from __future__ import annotations

from model_service.value_types.declaration import ValueType, array_problem


def check(data: object) -> str | None:
    """Check one item is a floating-point array of channels, height and width.

    Args:
        data: One item's data.

    Returns:
        A sentence, or None.
    """
    return array_problem(data, "scores", "floating", (3,))


VALUE_TYPE = ValueType(
    name="scores",
    description=(
        "Float score maps, shaped (channels, height, width); a gathered map "
        "also has a `scored` mask of the cells any tile covered."
    ),
    check=check,
    fields=("scored",),
    format="score_grid",
    raw_encoding="lz4",
)
