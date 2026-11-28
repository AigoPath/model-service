"""`regions`: named areas on a slide."""

from __future__ import annotations

from model_service.formats.regions import Region
from model_service.value_types.declaration import ValueType


def check(data: object) -> str | None:
    """Check the data is a tuple of `Region`.

    Args:
        data: The regions.

    Returns:
        A sentence, or None.
    """
    if not isinstance(data, tuple):
        return f"regions data is a tuple of Region, got {type(data).__name__}"
    if not all(isinstance(item, Region) for item in data):
        return "regions data is a tuple of Region"
    return None


VALUE_TYPE = ValueType(
    name="regions",
    description="Named polygons in level-0 slide pixels.",
    check=check,
    format="regions",
)
