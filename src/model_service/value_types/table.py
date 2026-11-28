"""`table`: stacked rows with their placements, in a total order."""

from __future__ import annotations

from model_service.value_types.declaration import ValueType, array_problem
from model_service.value_types.raw import RawEncoding


def check(data: object) -> str | None:
    """Check the table is a floating-point array with rows first.

    Args:
        data: The table's data.

    Returns:
        A sentence, or None.
    """
    return array_problem(data, "table", "floating", (2, 3))


VALUE_TYPE = ValueType(
    name="table",
    description=(
        "Stacked rows (rows, dim) or (rows, summaries, dim), each with its "
        "placement, in key order."
    ),
    check=check,
    fields=("model_id", "summary_names"),
    format="embedding_table",
    raw_encoding=RawEncoding(),
)
