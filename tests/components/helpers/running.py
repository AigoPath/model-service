"""Run one component in isolation, the way the runner would call it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from components import Batch, Sink, Source, Step, Value
from components._kinds.run import Run
from tests.components.helpers.slides import fake_frame, fake_slide


if TYPE_CHECKING:
    from pathlib import Path

    from components._kinds.component import Component


@dataclass(frozen=True)
class SourceRun:
    """What a source produced: its frame, keys and every item loaded.

    Attributes:
        frame: The frame row.
        keys: The item keys.
        batch: The items of all keys, after any the source dropped.
    """

    frame: dict[str, Any]
    keys: list[Any]
    batch: Batch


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


def fake_batch(value: Value, items: int, seed: int = 0) -> Batch:
    """Random values with the tile positions a slide source adds as context.

    Args:
        value: A resolved declaration.
        items: Items to make.
        seed: Seed of the random values.

    Returns:
        The batch; `tile_x` and `tile_y` are distinct grid corners.
    """
    corners = np.arange(items, dtype=np.int64) * 8
    return Batch(
        fake_values(value, items, seed),
        {"tile_x": corners, "tile_y": np.zeros(items, np.int64)},
    )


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
    model: Any = None,
    work_dir: Path | None = None,
    frame: dict[str, Any] | None = None,
) -> Any:
    """Run a step, source or sink once, as the pipeline runner would.

    Args:
        component: A component class (built from `options` or its example
            options) or instance.
        data: A step's values, a sink's batch or list of batches, or a
            source's inputs by name. By default: random values as the
            component takes them, or a fake slide for each required input.
        options: Options when `component` is a class.
        model: The model declaration a sink or source gets as
            `run.model`.
        work_dir: Where sinks write and fake inputs go; needed for sources
            and sinks.
        frame: A sink's frame row; `fake_frame()` by default.

    Returns:
        A step's output values, a sink's artifact path, or a source's
        `SourceRun`.

    Raises:
        TypeError: For kinds that are not run on batches.
        ValueError: If a source or sink gets no `work_dir`.
    """
    built = instance(component, options)
    if isinstance(built, Step):
        if data is None:
            data = fake_values(built.takes.resolve(built.options), 2)
        return built(data)
    if not isinstance(built, Source | Sink):
        raise TypeError(
            f"run_component runs steps, sources and sinks, not a {built.kind}; "
            "call its methods directly"
        )
    if work_dir is None:
        raise ValueError(f"run_component needs work_dir to run a {built.kind}")
    if isinstance(built, Sink):
        takes = built.takes.resolve(built.options)
        batches = [fake_batch(takes, 2)] if data is None else data
        batches = [batches] if isinstance(batches, Batch) else list(batches)
        run = Run(work_dir, model, _known(takes, batches[0] if batches else None))
        built.open(frame if frame is not None else fake_frame(), run)
        for batch in batches:
            built.add(batch)
        return built.close()
    if data is None:
        data = {
            name: fake_slide(work_dir / f"{name}.tiff")
            for name, required in built.inputs().items()
            if required
        }
    with built.open(data, Run(work_dir, model)) as opened:
        keys = list(opened.keys)
        return SourceRun(opened.frame, keys, opened.load(keys))


def _known(takes: Value, batch: Batch | None) -> Value:
    """Fill unknown sizes from a sample batch, or with 1 as `fake_values` does.

    Args:
        takes: The value a sink takes.
        batch: A sample batch, if any.

    Returns:
        The value with every size a number.
    """
    sample = tuple(batch.values.shape[1:]) if batch is not None else None
    shape = takes.shape if takes.shape is not None else sample or (None,)
    return Value(
        takes.type,
        takes.dtype,
        tuple(
            d if isinstance(d, int) else (sample[i] if sample else 1)
            for i, d in enumerate(shape)
        ),
    )
