"""The raw-inference route: an LZ4 body in, a reply in the output type's format out.

Both ends come from the value types, with no per-model code:

- the body is read by the input type's `RawEncoding`: an image is
  `(height, width, 3)` (channels last), any other input is its bytes in its
  dtype and shape. One unknown size is inferred from the body's length; an
  input with several varying sizes sends its whole shape in `x-input-shape`
  (`(3, 480, 640)`, as the model declares it, even for an image). A body
  that decompresses to more than the declared input's largest size
  (`max_shape`, else `shape`) is refused while it is being decompressed;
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
        ModelInputError: For a body that is not a whole LZ4 frame or
            decompresses past the declared input's largest size, or an
            `x-input-shape` that does not fit the declared input.
    """
    data = await asyncio.to_thread(_decompress, model, body)
    value = _read(model, data, headers)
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
    """Decompress a body, stopping at the largest size the input can have.

    Args:
        model: The model.
        body: The LZ4-compressed input.

    Returns:
        The input's bytes.

    Raises:
        ModelInputError: If the body is not a whole LZ4 frame, or holds more
            bytes than the declared input's largest size.
    """
    import lz4.frame

    largest = _largest_body(model)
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


def _largest_body(model: Model) -> int:
    """The most bytes one input of the model can have.

    Args:
        model: The model.

    Returns:
        The product of each axis's largest size (its `max_shape`, else its
        fixed size) and the dtype's item size.
    """
    declared = model.input
    most = declared.max_shape or (None,) * len(declared.shape)
    largest = np.dtype(declared.dtype).itemsize
    for top, fixed in zip(most, declared.shape, strict=True):
        size = top if top is not None else fixed
        # The declaration gives every varying axis a `max_shape`, so a name
        # without one never gets here.
        if isinstance(size, int):
            largest *= size
    return largest


def _read(model: Model, data: bytes, headers: Mapping[str, str]) -> np.ndarray:
    """Read a decompressed body as the model's input.

    Args:
        model: The model.
        data: The body.
        headers: The request headers, lowercase names.

    Returns:
        The input, as the model declares it.

    Raises:
        ModelInputError: If the body does not fit the shape.
    """
    declared = model.input
    shape = _shape(model, headers)
    try:
        return _encoding(declared.type).decode(data, declared.dtype, shape)
    except ValueError as error:
        raise ModelInputError(
            f"{model.id}: the body holds {len(data)} bytes, which do not fit "
            f"{declared.dtype} shape {shape}"
        ) from error


def _shape(model: Model, headers: Mapping[str, str]) -> tuple[int, ...]:
    """The input's shape: `x-input-shape`, else the declared one with one size open.

    Args:
        model: The model.
        headers: The request headers, lowercase names.

    Returns:
        The shape; at most one size is -1, to be inferred from the body.

    Raises:
        ModelInputError: For a malformed header, one of another rank, with a
            size that is not positive, or that changes a size the model fixes, or no header where several
            sizes vary.
    """
    declared = model.input.shape
    sent = headers.get("x-input-shape")
    if sent is None:
        varying = [i for i, size in enumerate(declared) if not isinstance(size, int)]
        if len(varying) > 1:
            raise ModelInputError(
                f"{model.id} takes {len(varying)} varying sizes; send the whole "
                "shape in `x-input-shape`, e.g. `(3, 480, 640)`"
            )
        return tuple(size if isinstance(size, int) else -1 for size in declared)
    try:
        shape = tuple(int(size) for size in sent.strip("()[] ").split(",") if size)
    except ValueError:
        raise ModelInputError(
            f"{model.id}: `x-input-shape` is not a shape like `(3, 480, 640)`: {sent!r}"
        ) from None
    if len(shape) != len(declared):
        raise ModelInputError(
            f"{model.id} takes a shape of rank {len(declared)}, `x-input-shape` "
            f"has rank {len(shape)}"
        )
    if any(size <= 0 for size in shape):
        raise ModelInputError(
            f"{model.id}: `x-input-shape` sizes are positive numbers: {sent!r}"
        )
    for axis, (size, fixed) in enumerate(zip(shape, declared, strict=True)):
        if isinstance(fixed, int) and size != fixed:
            raise ModelInputError(
                f"{model.id}: axis {axis} is fixed at {fixed}, `x-input-shape` "
                f"says {size}"
            )
    return shape
