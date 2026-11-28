"""The host reads back the model Helm hands it in `user_config`."""

from __future__ import annotations

from pathlib import Path

from model_service.catalog import load_catalog
from model_service.model_host.deployment import DEFAULT_CACHE_ROOT, host_config


REPO = Path(__file__).resolve().parents[2]
CATALOG = REPO / "catalog"


def test_the_host_reads_back_the_model_the_catalog_resolved() -> None:
    entry = load_catalog(CATALOG).models["prostate-classifier-1"]
    user_config = {"id": entry.id, "declaration": entry.declaration}

    model, cache_root = host_config(user_config | {"cache_root": "/cache"})
    _, default_root = host_config(user_config)

    assert (model.id, model.digest) == ("prostate-classifier-1", entry.digest)
    assert (cache_root, default_root) == (Path("/cache"), Path(DEFAULT_CACHE_ROOT))


def test_a_head_takes_the_value_its_model_gives() -> None:
    encoder = load_catalog(CATALOG).models["virchow2"]
    document = {
        **encoder.declaration,
        "input": {"model": "virchow2"},
        "output": {"kind": "scores", "channels": 7},
        "post": [{"use": "softmax"}],
    }
    user_config = {
        "id": "tissue-head",
        "declaration": document,
        "takes_from": {"id": "virchow2", "output": encoder.declaration["output"]},
    }

    model, _ = host_config(user_config)

    assert model.takes == encoder.gives
