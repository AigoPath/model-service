"""Run one component in isolation, the way the runner would call it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from components import Transform, Value


if TYPE_CHECKING:
    from components import Component


# The size a fake value has where its declaration leaves one open. Not 1, so
# a component that keeps a size it declares reduced is told from one that
# reduces it.
UNKNOWN_SIZE = 2


def fake_values(value: Value, items: int) -> np.ndarray:
    """Random values as declared; unknown sizes become `UNKNOWN_SIZE`.

    A value of any rank (`Value(None, dtype, None)`) gets one dimension.

    Args:
        value: A resolved declaration.
        items: Items to make.

    Returns:
        `(items, *shape)`: uint8 and int values take 0..255, floats 0..1.
    """
    rng = np.random.default_rng(0)
    dims = tuple(
        d if isinstance(d, int) else UNKNOWN_SIZE for d in value.shape or (None,)
    )
    dtype = np.dtype(value.dtype)
    shape = (items, *dims)
    if np.issubdtype(dtype, np.integer):
        return rng.integers(0, 256, shape).astype(dtype)
    return rng.random(shape).astype(dtype)


def instance(
    component: type[Component] | Component, options: dict[str, Any] | None = None
) -> Component:
    """A component instance: given, or built from options or its example.

    Args:
        component: A component class or instance.
        options: Options for a class; its `example_options` by default.

    Returns:
        The component.
    """
    if isinstance(component, type):
        return component.from_options(
            component.example_options if options is None else options
        )
    return component


def run_component(
    component: type[Component] | Component,
    data: Any = None,
    *,
    options: dict[str, Any] | None = None,
) -> Any:
    """Run a transform once on arrays, as the pipeline runner would.

    Args:
        component: A transform class (built from `options` or its example
            options) or instance.
        data: The transform's values; random values as it takes them by default.
        options: Options when `component` is a class.

    Returns:
        The transform's output values.

    Raises:
        TypeError: For anything but a `Transform`; split and gather have their
            own helpers in `chain.py`.
    """
    built = instance(component, options)
    if not isinstance(built, Transform):
        raise TypeError(
            f"run_component runs a `Transform` on arrays; call {built.label}'s "
            "methods directly"
        )
    if data is None:
        data = fake_values(built.takes.resolve(built.options), 2)
    return built(data)
