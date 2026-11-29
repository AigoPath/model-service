"""Mappers: the steps of a stage, each turning a batch of items into one.

A component step runs in the read pool; a model step awaits its handle. Both
take items and give items, so a stage applies them in order without asking
which is which. A model's replica sees bare arrays: the mapper puts back the
placements and adds what only the runner knows, the producing model.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING

from components import Items, Producer
from model_service.pipeline_runner.models import model_call


if TYPE_CHECKING:
    from concurrent.futures import Executor

    from components import RunContext, Step
    from model_service.catalog.models import Model
    from model_service.pipeline_runner.models import ModelHandle


class Mapper(ABC):
    """One map of a stage.

    Attributes:
        label: The name timings and logs use.
        batch_size: Items the step wants in flight at once to run at full speed.
        producer: The model that makes the items it gives, if it is a model.
    """

    label: str
    batch_size: int = 1
    producer: Producer | None = None

    @abstractmethod
    async def apply(self, items: Items, run: RunContext, pool: Executor) -> Items:
        """Map some items.

        Args:
            items: The items, with their placements.
            run: The run's artifacts.
            pool: The read pool, for what blocks.

        Returns:
            One item per item taken, with the same keys.
        """


class ComponentMapper(Mapper):
    """A component step, run in the read pool."""

    def __init__(self, step: Step) -> None:
        """Hold the step.

        Args:
            step: The component.
        """
        self._step = step
        self.label = step.name

    async def apply(self, items: Items, run: RunContext, pool: Executor) -> Items:
        """Run the step's `map` in the pool.

        Args:
            items: The items.
            run: The run's artifacts.
            pool: The read pool.

        Returns:
            What the step gives.
        """
        return await asyncio.get_running_loop().run_in_executor(
            pool, self._step.map, items, run
        )


class ModelMapper(Mapper):
    """A model step: each item is its own call to the model's handle.

    The items it gives keep their keys, band and what they carried, such as a
    stitched map's `scored` mask while the output keeps the map's cells, and
    name the model as their producer; their placements keep the position and
    take the scale the output has over the input. The replica never sees the
    band; the mapper puts it back.
    """

    def __init__(self, model: Model, handle: ModelHandle) -> None:
        """Bind the model to its handle.

        Args:
            model: The model.
            handle: Its handle.
        """
        self._model = model
        self._call = model_call(model, handle)
        self.label = f"model {model.id}"
        # Fewer items in flight than a model's batch leaves every batch
        # waiting out `wait_s` half empty.
        self.batch_size = model.batching.max_size
        self.producer = Producer(model.id, model.output.summary_names)

    async def apply(self, items: Items, run: RunContext, pool: Executor) -> Items:
        """Call the model on each item's value.

        Args:
            items: The items; their values are what the model takes.
            run: Unused.
            pool: Unused.

        Returns:
            The outputs, float32, with the placements rescaled.
        """
        values = await self._call(items.values)
        output = self._model.output
        taken, given = items.values.shape[1:], values.shape[1:]
        placements = tuple(
            replace(p, scale=output.scaled(p.scale, taken, given))
            for p in items.placements
        )
        given_items = items.with_values(values)
        return replace(given_items, placements=placements, producer=self.producer)
