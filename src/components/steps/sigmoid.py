"""The `sigmoid` step: logits into independent probabilities."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from components import Step, Value


class Sigmoid(Step):
    """Maps each logit to a probability on its own.

    `post: [{use: sigmoid}]` for a binary or multi-label classifier exported without
    its sigmoid.
    """

    name = "sigmoid"
    takes: ClassVar[Value] = Value(None, "float32", None)
    gives: ClassVar[Value] = Value(None, "float32", None)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Replace each logit with its sigmoid.

        Args:
            values: Logits of any shape per item.

        Returns:
            Probabilities, in the same shape.
        """
        return (1 / (1 + np.exp(-values))).astype(np.float32)
