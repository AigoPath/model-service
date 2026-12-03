"""The `softmax` transform: logits into class probabilities."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from components import Transform, Value


class Softmax(Transform):
    """Turns each item's logits into probabilities that sum to 1.

    `post: [{use: softmax}]` for a classifier exported without its softmax,
    e.g. a linear classifier over embeddings. The softmax spans every value of an
    item, so a `(channels, 1, 1)` score map works as well as `(channels,)`.
    """

    name = "softmax"
    takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)
    gives: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Replace each item's logits with its probabilities.

        Args:
            values: Logits of any shape per item.

        Returns:
            Probabilities, in the same shape.
        """
        flat = values.reshape(len(values), -1)
        exp = np.exp(flat - flat.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        return probabilities.reshape(values.shape)
