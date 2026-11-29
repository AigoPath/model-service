"""Resolving a pipeline for one run, and reading that document back on the runner."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from model_service.catalog import load_catalog
from model_service.catalog.pipelines import (
    ResolvedPipelineInvalid,
    load_resolved,
    resolve_run,
)
from model_service.contracts.failures import InvalidInvocation, UnknownPipelineError
from tests.support.paths import RATIONAI_TEST
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from model_service.catalog import Catalog


CATALOG = Path(__file__).resolve().parents[2] / "catalog"


@pytest.fixture
def catalog(tmp_path: Path) -> Catalog:
    root = tmp_path / "catalog"
    write(root, "models/m1.yaml", model_file())
    write(
        root,
        "pipelines/a1.yaml",
        """
        summary: Scores tiles.
        parameters:
          stride_fraction: {default: 0.5}
          skip_background: {default: true}
        steps:
          - use: tiles
            stride_fraction: {parameter: stride_fraction}
            skip_background: {parameter: skip_background}
          - {model: m1}
        outputs: {heatmap: {use: stitch}}
        """,
    )
    return load_catalog(root, registry=REGISTRY)


def test_a_run_resolves_every_option_and_names_its_models(
    catalog: Catalog,
) -> None:
    resolved = resolve_run(catalog, "a1", {"stride_fraction": 0.25})
    m1 = catalog.models["m1"]

    assert resolved.document["parameters"] == {
        "stride_fraction": 0.25,
        "skip_background": True,
    }
    assert resolved.document["steps"] == [
        {
            "use": "tiles",
            "tile_size": 64,
            "mpp": 0.5,
            "region_of_interest": "optional",
            "stride_fraction": 0.25,
            "skip_background": True,
            "min_tissue_fraction": 0.0,
        },
        {"model": "m1"},
    ]
    assert resolved.document["outputs"] == {"heatmap": {"use": "stitch", "mpp": None}}
    assert set(resolved.document) == {
        "id",
        "summary",
        "parameters",
        "steps",
        "outputs",
        "models",
        "digest",
    }
    assert resolved.document["models"] == {
        "m1": {"digest": m1.digest, "declaration": m1.declaration}
    }
    assert resolved.pipeline.parameter_values()["stride_fraction"] == 0.25


def test_the_runner_reads_back_exactly_what_was_resolved(catalog: Catalog) -> None:
    resolved = resolve_run(catalog, "a1", {"skip_background": False})

    loaded = load_resolved(copy.deepcopy(resolved.document), registry=REGISTRY)

    assert loaded.document == resolved.document
    assert loaded.digest == resolved.digest
    assert loaded.document["parameters"] == {
        "stride_fraction": 0.5,
        "skip_background": False,
    }
    assert loaded.model_digests == {"m1": catalog.models["m1"].digest}


@pytest.mark.parametrize("environment", [None, RATIONAI_TEST])
def test_the_repo_pipelines_read_back(environment: Path | None) -> None:
    catalog = load_catalog(CATALOG, environment)
    for pipeline_id in catalog.pipelines:
        resolved = resolve_run(catalog, pipeline_id)

        assert load_resolved(resolved.document).document == resolved.document


def test_the_digest_follows_parameters_and_models(
    catalog: Catalog, tmp_path: Path
) -> None:
    default = resolve_run(catalog, "a1")
    tuned = resolve_run(catalog, "a1", {"stride_fraction": 0.25})
    write(tmp_path / "catalog", "models/m1.yaml", model_file(mpp=0.25))
    other_model = resolve_run(
        load_catalog(tmp_path / "catalog", registry=REGISTRY), "a1"
    )

    assert len({default.digest, tuned.digest, other_model.digest}) == 3
    assert resolve_run(catalog, "a1").digest == default.digest


def test_a_changed_document_is_refused(catalog: Catalog) -> None:
    document = copy.deepcopy(resolve_run(catalog, "a1").document)
    document["steps"][0]["stride_fraction"] = 0.1

    with pytest.raises(ResolvedPipelineInvalid, match="digest"):
        load_resolved(document, registry=REGISTRY)


def test_parameters_the_pipeline_does_not_have_are_refused_by_name(
    catalog: Catalog,
) -> None:
    with pytest.raises(InvalidInvocation, match="stride"):
        resolve_run(catalog, "a1", {"stride": 0.25})
    with pytest.raises(InvalidInvocation, match="stride_fraction"):
        resolve_run(catalog, "a1", {"stride_fraction": -1})


def test_an_unknown_pipeline_is_its_own_error(catalog: Catalog) -> None:
    with pytest.raises(UnknownPipelineError):
        resolve_run(catalog, "missing")


def test_the_runner_reads_back_a_head_and_its_model(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    write(
        root,
        "models/encoder.yaml",
        model_file(output="type: embedding, summaries: [a], shape: [4]"),
    )
    write(
        root,
        "models/head.yaml",
        model_file(input="type: embedding, shape: [4]"),
    )
    write(
        root,
        "pipelines/a1.yaml",
        """
        steps: [{use: tiles}, {model: encoder}, {model: head}]
        outputs: {heatmap: {use: stitch}}
        """,
    )
    resolved = resolve_run(load_catalog(root, registry=REGISTRY), "a1")

    loaded = load_resolved(copy.deepcopy(resolved.document), registry=REGISTRY)

    assert (
        loaded.pipeline.models["head"].takes == resolved.pipeline.models["head"].takes
    )
