"""Run one component in isolation, the way the runner would call it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from components import Step, Value


if TYPE_CHECKING:
    from components._kinds.component import Component


def fake_values(value: Value, items: int, seed: int = 0) -> np.ndarray:
    """Random values as declared; unknown sizes become 1.

    A value of any rank (`Value(None, dtype, None)`) gets one dimension.

    Args:
        value: A resolved declaration.
        items: Items to make.
        seed: Seed of the random values.

    Returns:
        `(items, *shape)`: uint8 and int values take 0..255, floats 0..1.
    """
    rng = np.random.default_rng(seed)
    dims = tuple(d if isinstance(d, int) else 1 for d in value.shape or (None,))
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
    """Run a step once, as the pipeline runner would.

    Args:
        component: A step class (built from `options` or its example
            options) or instance.
        data: The step's values; random values as it takes them by default.
        options: Options when `component` is a class.

    Returns:
        The step's output values.

    Raises:
        TypeError: For kinds that are not maps of values; split, gather and
            output have their own helpers in `chain.py`.
    """
    built = instance(component, options)
    if not isinstance(built, Step):
        raise TypeError(
            f"run_component runs steps, not a {built.kind}; call its methods directly"
        )
    if data is None:
        data = fake_values(built.takes.resolve(built.options), 2)
    return built(data)
