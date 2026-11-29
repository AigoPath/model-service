"""The catalog: model and pipeline files, checked and resolved.

`load_catalog(root, environment)` reads a catalog directory, deep-merges the
environment's patches over the base files and resolves every model,
then every pipeline, or raises `CatalogInvalid` listing every mistake as
`<file>:<yaml path>: <what's wrong>. <what would fit>. Hint: <how to fix>`.
It knows no provider: a pipeline's `providers:` keys are the
`PipelineSection`s it is given (catalog/pipelines/section.py), and the control
plane, the reference, tools and tests load through
`model_service.composition.catalog.load_catalog`, which passes every
provider's. It imports no Ray, ONNX Runtime, torch or OpenSlide.
"""

from model_service.catalog.catalog import Catalog
from model_service.catalog.context import ResolveContext
from model_service.catalog.errors import CatalogError, CatalogInvalid
from model_service.catalog.loader import environments, load_catalog


__all__ = [
    "Catalog",
    "CatalogError",
    "CatalogInvalid",
    "ResolveContext",
    "environments",
    "load_catalog",
]
