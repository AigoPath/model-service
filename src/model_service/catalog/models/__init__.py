"""Model files (`catalog/models/<id>.yaml`) and what they resolve to.

A model is a trained model behind one generic Serve host: a loader
(`loader:`), a runtime, optional per-tile `pre:`/`post:` steps, and the
`input`, `output`, `batching`, `resources` and `serving` blocks. It takes one
value per tile (a tile, or for a head another model's output) and gives one.
Its `digest` identifies what it computes; the host reports it from
`describe()`.
"""

from model_service.catalog.models.declaration import Model, declared, gives
from model_service.catalog.models.document import (
    FOLDER,
    build_model,
    model_schema,
    resolve_model,
)
from model_service.catalog.models.fields import (
    Batching,
    EmbeddingOutput,
    Input,
    ModelInput,
    Output,
    Resources,
    ScoresOutput,
    Serving,
    TileInput,
)


__all__ = [
    "FOLDER",
    "Batching",
    "EmbeddingOutput",
    "Input",
    "Model",
    "ModelInput",
    "Output",
    "Resources",
    "ScoresOutput",
    "Serving",
    "TileInput",
    "build_model",
    "declared",
    "gives",
    "model_schema",
    "resolve_model",
]
