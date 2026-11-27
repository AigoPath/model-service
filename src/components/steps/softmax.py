"""The `softmax` step: a head's logits into class probabilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from components import Col, Step


if TYPE_CHECKING:
    from components import Batch


class Softmax(Step):
    """Turns each row's logits into probabilities that sum to 1.

    `post: [{use: softmax}]` for a classifier exported without its softmax,
    e.g. a linear head over embeddings. The softmax spans every value of a
    row, so a `(channels, 1, 1)` score map works as well as `(channels,)`.
    """

    name = "softmax"
    reads: ClassVar[dict[str, Col]] = {"output": Col("float32", None)}
    adds: ClassVar[dict[str, Col]] = {"output": Col("float32", None)}

    def __call__(self, batch: Batch) -> Batch:
        """Replace each row's logits with its probabilities.

        Args:
            batch: `output`, logits of any shape per row.

        Returns:
            The batch with `output` as probabilities, in the same shape.
        """
        logits = batch["output"]
        flat = logits.reshape(len(logits), -1)
        exp = np.exp(flat - flat.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        return batch | {"output": probabilities.reshape(logits.shape)}
