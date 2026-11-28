"""Components: the small pieces of code that catalog files name by `use:`.

This package is what you write; `model_service` is the plumbing that runs it.
A component is a class deriving from its kind, imported from here
(`from components import Step, Options, Value`), with a `name`, in the folder
that says where it may be used:

- `steps/`: a model's `pre:`/`post:` and a pipeline's `steps:`;
- `splits/`, `gathers/`: a pipeline's `steps:` (a gather may also be an
  output);
- `outputs/`: a pipeline's `outputs:`;
- `loaders/`: a model's `loader:`;
- `runtimes/`: inside a model only;
- `sources/`, `sinks/`: inside a pipeline only;
- `providers/empaia/converters/`, `providers/empaia/publishers/`: a
  pipeline's EMPAIA settings under `providers.empaia`.

Also here: `_kinds/`, the kind base classes and the types they use (import
them from this package, not from there); `_templates/`, one file per kind to
copy into its folder. The helpers for testing a component without a cluster
are test code, in `tests/components/helpers/`.

`model_service.registry` scans the folders above and nothing else lists
components. Importing this package scans nothing.
"""

from components._kinds import (
    KINDS,
    Batch,
    BatchFunction,
    Chained,
    ChainVisitor,
    Commit,
    Component,
    Contract,
    Count,
    Cut,
    Destination,
    Dim,
    EmpaiaInput,
    EmpaiaOutput,
    Gather,
    Grid,
    InputConverter,
    Items,
    Key,
    Loader,
    Opened,
    Options,
    Output,
    Placement,
    Problem,
    Publisher,
    PublisherOptions,
    Run,
    RunContext,
    Runtime,
    RuntimeContext,
    Sink,
    SinkOptions,
    Slot,
    Source,
    Split,
    Step,
    TileGeometryOptions,
    Value,
    slots,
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
    "slots",
]
