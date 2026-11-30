from typing import ClassVar

import numpy as np

from components import Step, Value


class LooseStep(Step):
    """Test step placed beside the kind folders instead of in `steps/`."""

    name = "loose_step"
    takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)
    gives: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Pass the values through."""
        return values
