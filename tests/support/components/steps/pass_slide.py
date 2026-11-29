from __future__ import annotations

from typing import ClassVar, Literal

import numpy as np
from pydantic import Field

from components import Options, Step, Value


class PassSlideOptions(Options):
    flag: bool = Field(True, description="A boolean option that changes nothing.")
    mode: Literal["a", "b"] = Field(
        "a", description="An enumeration option that changes nothing."
    )


class PassSlide(Step):
    """Test step: gives the slide back; its options are there to be bound to parameters."""

    name = "pass_slide"
    Options = PassSlideOptions
    takes: ClassVar[Value] = Value("slide", "object", (), "one")
    gives: ClassVar[Value] = Value("slide", "object", (), "one")

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values
