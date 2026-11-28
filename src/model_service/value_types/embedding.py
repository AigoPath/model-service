"""`embedding`: one feature vector per summary of a model."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from model_service.value_types.declaration import ValueType, array_problem
from model_service.value_types.raw import RawEncoding, RawReply


if TYPE_CHECKING:
    from collections.abc import Mapping


def check(data: object) -> str | None:
    """Check one item is a floating-point vector, or one vector per summary.

    Args:
        data: One item's data.

    Returns:
        A sentence, or None.
    """
    return array_problem(data, "embedding", "floating", (1, 2))


class EmbeddingEncoding(RawEncoding):
    """Features as LZ4 bytes with their shape in `x-output-shape`.

    `x-output-dtype` casts the features (float32 by default). `x-pool-tokens:
    false` asks for the runtime's output before the `post:` steps.
    """

    def runs_post(self, headers: Mapping[str, str]) -> bool:
        """Whether `x-pool-tokens` leaves the `post:` steps on.

        Args:
            headers: The request headers, lowercase names.

        Returns:
            False only for `x-pool-tokens: false`.
        """
        return headers.get("x-pool-tokens", "true").lower() == "true"

    def reply(self, output: np.ndarray, headers: Mapping[str, str]) -> RawReply:
        """Write the features cast to the asked dtype, with their shape.

        Args:
            output: One item's features.
            headers: The request headers, lowercase names.

        Returns:
            The LZ4 bytes and `x-output-shape`.
        """
        dtype = np.dtype(headers.get("x-output-dtype", "float32").lower())
        features = output.astype(dtype, copy=False)
        return replace(
            super().reply(features, headers),
            headers={"x-output-shape": str(features.shape)},
        )


VALUE_TYPE = ValueType(
    name="embedding",
    description=(
        "A feature vector, or one vector per summary; it carries the "
        "producing model's ID and summary names."
    ),
    check=check,
    fields=("model_id", "summary_names"),
    raw_encoding=EmbeddingEncoding(),
)
