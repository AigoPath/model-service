"""The `unreduced` hook: what a reducing step leaves out of an unreduced reply."""

from __future__ import annotations

import numpy as np

from components.steps.cls_mean_pool import ClsMeanPool
from components.steps.sigmoid import Sigmoid


def test_a_step_that_does_not_reduce_leaves_the_output_as_it_is() -> None:
    output = np.arange(6, dtype=np.float32).reshape(3, 2)

    np.testing.assert_array_equal(Sigmoid.from_options({}).unreduced(output), output)


def test_cls_mean_pool_drops_the_register_tokens_after_the_class_token() -> None:
    tokens = np.arange(7 * 2, dtype=np.float32).reshape(7, 2)

    step = ClsMeanPool.from_options({"registers": 2})

    np.testing.assert_array_equal(step.unreduced(tokens), tokens[[0, 3, 4, 5, 6]])


def test_cls_mean_pool_without_registers_keeps_every_token() -> None:
    tokens = np.arange(8, dtype=np.float32).reshape(4, 2)

    np.testing.assert_array_equal(
        ClsMeanPool.from_options({}).unreduced(tokens), tokens
    )
