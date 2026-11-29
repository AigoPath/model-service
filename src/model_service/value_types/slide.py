"""`slide`: the slide itself, a lazy handle on its pyramid that is never loaded whole."""

from __future__ import annotations

from model_service.value_types.declaration import ValueType


VALUE_TYPE = ValueType(
    name="slide",
    description="A lazy handle on the slide's pyramid, never loaded whole.",
)
