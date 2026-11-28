"""`region_values`: one number per region."""

from __future__ import annotations

from model_service.formats.region_values import RegionValue
from model_service.value_types.declaration import ValueType


def check(data: object) -> str | None:
    """Check the data is a tuple of `RegionValue`.

    Args:
        data: The values.

    Returns:
        A sentence, or None.
    """
    if not isinstance(data, tuple):
        return (
            f"region_values data is a tuple of RegionValue, got {type(data).__name__}"
        )
    if not all(isinstance(item, RegionValue) for item in data):
        return "region_values data is a tuple of RegionValue"
    return None


VALUE_TYPE = ValueType(
    name="region_values",
    description="One number, or none, per region.",
    check=check,
    format="region_values",
)
