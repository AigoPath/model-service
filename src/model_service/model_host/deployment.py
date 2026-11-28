"""How a model replica reads back the `user_config` Helm gives it.

The chart (`templates/_helpers.tpl`) renders each model's Serve
application; `host_config` resolves its `user_config` without importing Ray.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from model_service.catalog.models import Model, Output, gives, resolve_model


DEPLOYMENT_NAME = "Model"
DEFAULT_CACHE_ROOT = "/mnt/cache/trt_cache"


def host_config(user_config: dict[str, Any]) -> tuple[Model, Path]:
    """Read the host's `user_config` back into the model it describes.

    Args:
        user_config: `id`, `declaration` (the model document after its
            environment's patch), optionally `cache_root`, and for a head
            `takes_from`: the `id` and `output` block of the model it takes
            from, which say the value it takes.

    Returns:
        The model and the cache root.

    Raises:
        CatalogInvalid: If the declaration does not resolve.
        KeyError: If `id` or `declaration` is missing.
    """
    takes_from = {}
    if (source := user_config.get("takes_from")) is not None:
        output: Output = TypeAdapter(Output).validate_python(source["output"])
        takes_from[source["id"]] = gives(source["id"], output)
    model = resolve_model(
        user_config["id"], user_config["declaration"], gives=takes_from
    )
    return model, Path(user_config.get("cache_root", DEFAULT_CACHE_ROOT))
