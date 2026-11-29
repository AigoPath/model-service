"""A model file's contract: what it takes and gives, and how models chain."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from model_service.catalog import CatalogInvalid, load_catalog
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from pathlib import Path

ENCODER = model_file(output="type: embedding, summaries: [a, b], shape: [2, 4]")
GRADER = model_file(input="type: embedding, shape: [2, 4]")
CASCADE = """
    steps: [{use: tiles}, {model: first}, {model: second}, {use: stitch}]
    output: heatmap
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "catalog"


def errors(root: Path) -> list[str]:
    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)
    return [str(error) for error in raised.value.errors]


@pytest.mark.parametrize("names", [("a-head", "encoder"), ("encoder", "z-head")])
def test_a_head_loads_on_its_own_in_any_file_order(
    root: Path, names: tuple[str, str]
) -> None:
    first, second = names
    write(root, f"models/{first}.yaml", GRADER if "head" in first else ENCODER)
    write(root, f"models/{second}.yaml", GRADER if "head" in second else ENCODER)

    models = load_catalog(root, registry=REGISTRY).models

    assert set(models) == set(names)
    (head,) = (m for i, m in models.items() if "head" in i)
    assert head.takes.type == "embedding"


def test_a_head_loads_even_when_the_model_it_reads_is_broken(root: Path) -> None:
    write(root, "models/head.yaml", GRADER)
    write(root, "models/encoder.yaml", ENCODER.replace("loader:", "loaders:"))

    found = errors(root)

    assert found and all("encoder.yaml" in e for e in found)


def test_a_head_runs_after_any_encoder_that_gives_its_input(root: Path) -> None:
    write(root, "models/first.yaml", ENCODER)
    write(root, "models/second.yaml", GRADER)
    write(root, "pipelines/a1.yaml", CASCADE)

    pipeline = load_catalog(root, registry=REGISTRY).pipelines["a1"]

    assert pipeline.output.value.type == "scores"


def test_a_cascade_mismatch_names_both_ends_and_where_sizes_came_from(
    root: Path,
) -> None:
    write(root, "models/first.yaml", ENCODER)
    write(
        root, "models/second.yaml", model_file(input="type: embedding, shape: [2, 8]")
    )
    write(root, "pipelines/a1.yaml", CASCADE)

    assert errors(root) == [
        "catalog/pipelines/a1.yaml:steps[2]: model `second` takes embedding "
        "float32[2,8] (model second), but model `first` at steps[1] gives "
        "embedding float32[2,4] at 0.5 mpp (model first). A value embedding "
        "float32[2,8]. Hint: pick a component that takes embedding float32[2,4] "
        "at 0.5 mpp, or put a "
        "step before it that gives embedding float32[2,8]"
    ]


def test_a_models_output_resolution_follows_its_input_resolution(root: Path) -> None:
    # 64 px at 0.5 mpp, scored on a 4 x 4 map: each cell covers 8 mpp.
    write(
        root, "models/first.yaml", model_file(output="type: scores, shape: [1, 4, 4]")
    )
    write(
        root,
        "models/second.yaml",
        model_file(input="type: scores, shape: [1, 4, 4], mpp: 4"),
    )
    write(root, "pipelines/a1.yaml", CASCADE)

    assert errors(root) == [
        "catalog/pipelines/a1.yaml:steps[2]: model `second` takes scores "
        "float32[1,4,4] at 4 mpp (model second), but model `first` at steps[1] "
        "gives scores float32[1,4,4] at 8 mpp (model first). A value scores "
        "float32[1,4,4] at 4 mpp. Hint: pick a component that takes scores "
        "float32[1,4,4] at 8 mpp, or put a step before it that gives scores "
        "float32[1,4,4] at 4 mpp"
    ]


def test_a_variable_shape_needs_a_maximum(root: Path) -> None:
    write(root, "models/m1.yaml", model_file(input="type: embedding, shape: [null, 8]"))

    (error,) = errors(root)

    assert error.startswith("catalog/models/m1.yaml:input:")
    assert "max_shape" in error


def test_a_variable_shape_with_a_maximum_loads(root: Path) -> None:
    write(
        root,
        "models/m1.yaml",
        model_file(input="type: embedding, shape: [null, 8], max_shape: [512, 8]"),
    )

    model = load_catalog(root, registry=REGISTRY).models["m1"]

    assert model.takes.shape == (None, 8)


@pytest.mark.parametrize(
    "block",
    [
        "type: embedding, shape: [4, 8], max_shape: [4, 8]",
        "type: embedding, shape: [null, 8], max_shape: [512]",
        "type: embedding, shape: [null, 8], max_shape: [null, 8]",
        "type: embedding, shape: [null, 8], max_shape: [512, 9]",
    ],
)
def test_a_maximum_must_match_the_shape(root: Path, block: str) -> None:
    write(root, "models/m1.yaml", model_file(input=block))

    (error,) = errors(root)

    assert error.startswith("catalog/models/m1.yaml:input:")
    assert "max_shape" in error


def test_a_variable_shape_is_refused_on_a_runtime_that_cannot_take_it(
    root: Path,
) -> None:
    text = model_file(input="type: embedding, shape: [null, 8], max_shape: [512, 8]")
    write(
        root,
        "models/m1.yaml",
        text.replace("{use: onnx}", "{use: onnx, tensorrt: true}"),
    )
    write(root, "models/m2.yaml", text.replace("{use: onnx}", "{use: timm}"))

    (error,) = errors(root)

    assert error.startswith("catalog/models/m1.yaml:runtime:")
    assert "variable" in error


def test_the_digest_covers_input_and_output(root: Path) -> None:
    base = model_file(output="type: scores, shape: [1, 4, 4], range: [0, 1]")

    def digest(text: str) -> str:
        write(root, "models/m1.yaml", text)
        return load_catalog(root, registry=REGISTRY).models["m1"].digest

    reference = digest(base)

    assert digest(base) == reference
    assert digest(base.replace("mpp: 0.5", "mpp: 0.25")) != reference
    assert digest(base.replace("[3, 64, 64]", "[3, 32, 32]")) != reference
    assert digest(base.replace("shape: [1, 4, 4]", "shape: [1, 2, 2]")) != reference
    assert digest(base.replace("range: [0, 1]", "range: [0, 2]")) != reference
    assert digest(base.replace("memory_gib: 2", "memory_gib: 4")) == reference
