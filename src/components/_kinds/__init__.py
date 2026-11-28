"""What a component author subclasses and uses: the kinds and their parts.

- One base class per kind, one module each: `Loader` (loader.py), `Runtime`
  (runtime.py), `Step` (step.py), `Split` (split.py), `Gather` (gather.py),
  `Output` (output.py), `Source` (source.py), `Sink` (sink.py),
  `InputConverter` (converter.py), `Publisher` (publisher.py). They share
  `Component` (component.py); the four that sit in a pipeline's chain also
  share `Chained` (chained.py), which says what each takes and gives.
- items.py: `Items`, `Placement` and `Grid`, what flows through a chain and
  where it sits on the slide.
- run_context.py: `RunContext`, the run's slide, regions and tissue mask.
- tiling.py: the options tiling components share.
- options.py: `Options`, the base of a component's options.
- values.py: `Value` and `Dim`, what a component takes and gives, and `Batch`,
  some items' values with the context the source adds.
- run.py: `Run`, what a source or sink is told about its run.
- problems.py: `Problem`, the failed check a component's `hint()` explains.
- slot.py: `Slot`, a catalog key that takes components of one kind; each
  kind's module defines its own slots, and slots.py gathers them.

Nothing here imports `model_service` at run time, so a component module can
import its kind without loading the service.
"""

from components._kinds.chained import Chained, ChainVisitor, Contract
from components._kinds.component import Component
from components._kinds.converter import EmpaiaInput, InputConverter
from components._kinds.gather import Gather
from components._kinds.items import Grid, Items, Key, Placement
from components._kinds.loader import Loader
from components._kinds.options import Options
from components._kinds.output import Destination, Output
from components._kinds.problems import Problem
from components._kinds.publisher import (
    Commit,
    EmpaiaOutput,
    Publisher,
    PublisherOptions,
)
from components._kinds.run import Run
from components._kinds.run_context import RunContext
from components._kinds.runtime import (
    BatchFunction,
    Runtime,
    RuntimeContext,
)
from components._kinds.sink import Sink, SinkOptions
from components._kinds.slots import Slot
from components._kinds.source import Opened, Source
from components._kinds.split import Cut, Split
from components._kinds.step import Step
from components._kinds.tiling import TileGeometryOptions
from components._kinds.values import Batch, Count, Dim, Value


KINDS = (
    Loader,
    Runtime,
    Step,
    Split,
    Gather,
    Output,
    Source,
    Sink,
    InputConverter,
    Publisher,
)

__all__ = [
    "KINDS",
    "Batch",
    "BatchFunction",
    "ChainVisitor",
    "Chained",
    "Commit",
    "Component",
    "Contract",
    "Count",
    "Cut",
    "Destination",
    "Dim",
    "EmpaiaInput",
    "EmpaiaOutput",
    "Gather",
    "Grid",
    "InputConverter",
    "Items",
    "Key",
    "Loader",
    "Opened",
    "Options",
    "Output",
    "Placement",
    "Problem",
    "Publisher",
    "PublisherOptions",
    "Run",
    "RunContext",
    "Runtime",
    "RuntimeContext",
    "Sink",
    "SinkOptions",
    "Slot",
    "Source",
    "Split",
    "Step",
    "TileGeometryOptions",
    "Value",
]
