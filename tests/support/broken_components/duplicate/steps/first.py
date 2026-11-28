from typing import ClassVar

import numpy as np

from components import Step, Value


class First(Step):
    """Test step registered under a name another module also uses."""

    name = "twin"
    takes: ClassVar[Value] = Value(None, "float32", None)
    gives: ClassVar[Value] = Value(None, "float32", None)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Pass the values through."""
        return values
