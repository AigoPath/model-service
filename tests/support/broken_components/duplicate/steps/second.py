from typing import ClassVar

import numpy as np

from components import Step, Value


class Second(Step):
    """Test step whose name another module already uses."""

    name = "twin"
    takes: ClassVar[Value] = Value(None, "float32", None)
    gives: ClassVar[Value] = Value(None, "float32", None)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Pass the values through."""
        return values
