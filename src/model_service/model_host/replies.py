"""The raw-inference route: an LZ4 body in, a reply in the output type's format out.

Both ends come from the value types, with no per-model code:

- the body is read by the input type's `RawEncoding`: an image is
  `(height, width, 3)` (channels last), any other input is its bytes in its
  dtype and shape. A body that decompresses to more than the declared
  input's size is refused while it is being decompressed;
- the reply is written by the output type's `RawEncoding`: one score as a
  JSON float, a score map as LZ4 bytes, an embedding as LZ4 bytes with
  `x-output-shape`. For an embedding, `x-pool-tokens: false` skips `post:`
  and replies with the runtime's output as each `post:` step's `unreduced`
  leaves it, and `x-output-dtype` casts the features (float32 by default).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import numpy as np

from model_service.model_host.guards import ModelInputError
from model_service.value_types import RawEncoding, RawReply, get


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from model_service.catalog.models import Model

    type Infer = Callable[[np.ndarray, bool], Awaitable[np.ndarray]]

__all__ = ["RawReply", "raw_reply"]


async def raw_reply(
    model: Model, body: bytes, headers: Mapping[str, str], infer: Infer
) -> RawReply:
    """Answer one raw-inference request.

    Args:
        model: The model.
        body: The LZ4-compressed input.
        headers: The request headers, lowercase names.
        infer: Infers one value (e.g. a CHW tile), with or without `post:`.

    Returns:
        The reply.

    Raises:
        ModelInputError: For a body that is not a whole LZ4 frame or does
            not decompress to the declared input.
    """
    data = await asyncio.to_thread(_decompress, model, body)
    value = _read(model, data)
    encoding = _encoding(model.output.type)
    post = encoding.runs_post(headers)
    output = await infer(value, post)
    if not post:
        output = unreduced(model, output)
    return encoding.reply(output, headers)


def unreduced(model: Model, output: np.ndarray) -> np.ndarray:
    """What an unreduced reply holds: the runtime's output, as each post step leaves it.

    Args:
        model: The model.
        output: The runtime's output for one item.

    Returns:
        The output after the `unreduced` hook of each `post:` step, in order.
    """
    for step in model.post:
        output = step.unreduced(output)
    return output


def _encoding(type_name: str) -> RawEncoding:
    """The raw encoding of a value type.

    Args:
        type_name: The type's name.

    Returns:
        Its encoding.

    Raises:
        ModelInputError: If the type never crosses the raw route.
    """
    encoding = get(type_name).raw_encoding
    if encoding is None:
        raise ModelInputError(f"{type_name} values do not go over the raw route")
    return encoding


def _decompress(model: Model, body: bytes) -> bytes:
    """Decompress a body, stopping at the size of the input.

    Args:
        model: The model.
        body: The LZ4-compressed input.

    Returns:
        The input's bytes.

    Raises:
        ModelInputError: If the body is not a whole LZ4 frame, or holds more
            bytes than the declared input.
    """
    import lz4.frame

    declared = model.input
    largest = np.dtype(declared.dtype).itemsize * int(np.prod(declared.shape))
    decompressor = lz4.frame.LZ4FrameDecompressor()
    try:
        data = decompressor.decompress(body, max_length=largest + 1)
    except RuntimeError as error:
        raise ModelInputError(f"{model.id}: the body is not an LZ4 frame") from error
    if len(data) > largest:
        raise ModelInputError(
            f"{model.id}: the body decompresses to more than {largest} bytes, "
            "the largest input it takes"
        )
    if not decompressor.eof:
        raise ModelInputError(f"{model.id}: the body is an incomplete LZ4 frame")
    return data


def _read(model: Model, data: bytes) -> np.ndarray:
    """Read a decompressed body as the model's input.

    Args:
        model: The model.
        data: The body.

    Returns:
        The input, as the model declares it.

    Raises:
        ModelInputError: If the body does not fit the shape.
    """
    declared = model.input
    try:
        return _encoding(declared.type).decode(data, declared.dtype, declared.shape)
    except ValueError as error:
        raise ModelInputError(
            f"{model.id}: the body holds {len(data)} bytes, which do not fit "
            f"{declared.dtype} shape {declared.shape}"
        ) from error
