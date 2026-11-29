"""How a value type crosses the raw-inference route.

A type's `RawEncoding` reads a request body into the array a model takes and
writes the array a model gives as a reply, so the route holds no per-type
code. The base class is the plain form: the array's bytes in its dtype and
shape in, LZ4-compressed bytes out. A type overrides only where it differs.

Only numpy is imported at load; LZ4 and pydantic's JSON writer are imported
when a reply is built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Mapping


JSON = "application/json"
BYTES = "application/octet-stream"


@dataclass(frozen=True)
class RawReply:
    """An HTTP reply of the raw-inference route.

    Attributes:
        content: The body.
        media_type: Its content type.
        headers: Extra headers.
    """

    content: bytes
    media_type: str
    headers: dict[str, str] = field(default_factory=dict)


class RawEncoding:
    """The plain raw form of a value type: bytes in the array's dtype and shape.

    Override `decode` where the body is laid out differently from the array,
    `reply` where the reply is not the compressed bytes, and `runs_post` where
    a caller may ask for the runtime's output before `post:` steps.
    """

    def decode(self, data: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
        """Read a decompressed request body.

        Args:
            data: The body.
            dtype: The input's NumPy dtype.
            shape: The input's shape as the model takes it; one size may be -1,
                to be inferred from the body.

        Returns:
            The array in `shape`.

        Raises:
            ValueError: If the body does not fit `shape`.
        """
        return np.frombuffer(data, dtype=dtype).reshape(shape)

    def runs_post(self, headers: Mapping[str, str]) -> bool:
        """Whether the request wants the model's `post:` steps to run.

        Args:
            headers: The request headers, lowercase names.

        Returns:
            True unless the type lets a caller ask for the unreduced output.
        """
        return True

    def reply(self, output: np.ndarray, headers: Mapping[str, str]) -> RawReply:
        """Write one item's output as a reply.

        Args:
            output: The output after `post:` (or unreduced, see `runs_post`).
            headers: The request headers, lowercase names.

        Returns:
            The array's bytes, LZ4-compressed.
        """
        import lz4.frame

        return RawReply(lz4.frame.compress(output.tobytes()), BYTES)


class JsonEncoding(RawEncoding):
    """A single number or flag, answered as a JSON scalar."""

    def reply(self, output: np.ndarray, headers: Mapping[str, str]) -> RawReply:
        """Write the output's one element as JSON.

        Args:
            output: An array or NumPy scalar holding one element.
            headers: Unused.

        Returns:
            The element as a JSON number or boolean.
        """
        from pydantic_core import to_json

        return RawReply(to_json(output.item()), JSON)
