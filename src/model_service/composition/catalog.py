"""The catalog as the deployment loads it: with every provider's `providers:` section.

The control plane, the reference generator, tools and tests load through
`load_catalog` here; `model_service.catalog.load_catalog` alone knows no
provider, so a `providers:` key would be an error there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from model_service import catalog
from model_service.providers.empaia.section import EMPAIA


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from model_service.catalog import Catalog
    from model_service.catalog.pipelines.section import PipelineSection
    from model_service.registry import Registry


SECTIONS: Sequence[PipelineSection[Any]] = (EMPAIA,)
"""The keys a pipeline's `providers:` may hold, one per provider that offers pipelines."""


def load_catalog(
    root: Path,
    environment: Path | None = None,
    *,
    registry: Registry | None = None,
) -> Catalog:
    """`model_service.catalog.load_catalog` with every provider's section.

    Args:
        root: The catalog directory.
        environment: The folder of the environment whose patches to apply;
            None for the base files alone.
        registry: The components documents may name; this repo's by default.

    Returns:
        The resolved catalog.

    Raises:
        CatalogInvalid: With every error found, in the standard format.
    """
    return catalog.load_catalog(root, environment, registry=registry, sections=SECTIONS)
