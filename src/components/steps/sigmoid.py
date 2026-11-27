"""The `sigmoid` step: logits into independent probabilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from components import Col, Step


if TYPE_CHECKING:
    from components import Batch


class Sigmoid(Step):
    """Maps each logit to a probability on its own.

    `post: [{use: sigmoid}]` for a binary or multi-label head exported without
    its sigmoid.
    """

    name = "sigmoid"
    reads: ClassVar[dict[str, Col]] = {"output": Col("float32", None)}
    adds: ClassVar[dict[str, Col]] = {"output": Col("float32", None)}

    def __call__(self, batch: Batch) -> Batch:
        """Replace each logit with its sigmoid.

        Args:
            batch: `output`, logits of any shape per row.

        Returns:
            The batch with `output` as probabilities, in the same shape.
        """
        logits = batch["output"]
        return batch | {"output": (1 / (1 + np.exp(-logits))).astype(np.float32)}
