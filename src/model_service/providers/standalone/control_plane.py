"""What the standalone provider adds to the control plane: its scheduler adapter.

The control plane's public pipeline routes submit these jobs, so it adds no
routes or background work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.providers.standalone.adapter import StandaloneProviderAdapter
from model_service.providers.standalone.shared_storage import SharedStorageAccessFactory


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


def adapter(roots: Iterable[Path]) -> StandaloneProviderAdapter:
    """The standalone scheduler adapter.

    Args:
        roots: The shared-storage roots requests may name.

    Returns:
        The adapter.
    """
    return StandaloneProviderAdapter(SharedStorageAccessFactory(roots))
