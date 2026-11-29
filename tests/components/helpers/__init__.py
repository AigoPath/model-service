"""Helpers for testing a component in isolation, without a cluster.

- `fake_slide(path)`: a small tiled TIFF that OpenSlide and pyvips open;
- `fake_model(output=…)`: a model stand-in for `model.` dimensions,
  batch calls and the host's `infer(tile)`;
- `mask_file(path, pixels)`: a yes/no mask as a tiled TIFF, for the `tissue_mask` input;
- `positional_slide(path)`: a pyramidal slide, several non-integer levels,
  whose pixels spell their own position at every level;
- `handles_for(resolved)`, `CATALOG_MODELS`, `identity`: model handles shaped
  like the catalog's models, with outputs that are exact functions of the tile;
- `run_component(component, data)`: run a step once;
- `splitting.run_split(split, inputs, work_dir)`: cut an item with a split and
  load every position;
- `FakeGateway(directory)`: a fake EMPAIA job for converters and publishers;
- `conformance.check(component, work_dir)`: the suite of the component's kind;
- `offline.LOADERS`, `offline.RUNTIMES`: what the suite needs, by component
  name, to run a loader or runtime without a network.

Heavy libraries (pyvips, onnx, timm) are imported only when a helper needs them.
"""

from tests.components.helpers import conformance, offline
from tests.components.helpers.empaia import FakeGateway
from tests.components.helpers.handles import (
    CATALOG_MODELS,
    EMBEDDING_DIM,
    FakeHandle,
    handles_for,
    identity,
)
from tests.components.helpers.models import FakeModel, fake_model
from tests.components.helpers.running import run_component
from tests.components.helpers.slides import (
    fake_slide,
    mask_file,
    position_of,
    positional_pixels,
    positional_slide,
)


__all__ = [
    "CATALOG_MODELS",
    "EMBEDDING_DIM",
    "FakeGateway",
    "FakeHandle",
    "FakeModel",
    "conformance",
    "fake_model",
    "fake_slide",
    "handles_for",
    "identity",
    "mask_file",
    "offline",
    "position_of",
    "positional_pixels",
    "positional_slide",
    "run_component",
]
