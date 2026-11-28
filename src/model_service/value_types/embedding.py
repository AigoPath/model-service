"""`embedding`: one feature vector per summary of a model."""

from __future__ import annotations

from model_service.value_types.declaration import ValueType, array_problem


def check(data: object) -> str | None:
    """Check one item is a floating-point vector, or one vector per summary.

    Args:
        data: One item's data.

    Returns:
        A sentence, or None.
    """
    return array_problem(data, "embedding", "floating", (1, 2))


VALUE_TYPE = ValueType(
    name="embedding",
    description=(
        "A feature vector, or one vector per summary; it carries the "
        "producing model's ID and summary names."
    ),
    check=check,
    fields=("model_id", "summary_names"),
    raw_encoding="lz4_with_headers",
)
