"""Pipeline parameters: declared with a default, bound to options, merged and checked."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from model_service.catalog import CatalogInvalid, load_catalog
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from model_service.catalog.pipelines import Pipeline


FILE = "catalog/pipelines/a1.yaml"

STRIDE = """
    parameters:
      stride: {default: 0.5}
    steps:
      - {use: tiles, stride_fraction: {parameter: stride}}
      - {model: m1}
    outputs: {heatmap: {use: stitch}}
"""

ONE_VALUE_FOR_TWO_FRACTIONS = """
    parameters:
      fraction: {default: 0.5}
    steps:
      - use: tiles
        stride_fraction: {parameter: fraction}
        min_valid_fraction: {parameter: fraction}
      - {model: m1}
    outputs: {heatmap: {use: stitch}}
"""

MEAN = """
    parameters:
      p: {default: 1}
    steps:
      - {use: tiles, tile_size: 64, mpp: 0.5}
      - {use: mean_intensity, channels: {parameter: p}, scale: {parameter: p}}
    outputs: {t: {use: score_table}}
"""

TWO_TILINGS = """
    parameters:
      first: {default: 0.5}
      second: {default: 1.0}
    steps:
      - {use: tiles, stride_fraction: {parameter: first}}
      - {model: m1}
      - {use: stitch}
      - {use: tiles, tile_size: 8, mpp: 32, stride_fraction: {parameter: second}}
      - {model: scores-model}
      - {use: stitch}
    outputs: {heatmap: {use: write}}
"""
SHARED = TWO_TILINGS.replace("{parameter: second}", "{parameter: first}").replace(
    "      second: {default: 1.0}\n", ""
)


def stride(resolved: Pipeline, step: int) -> Any:
    component = resolved.steps[step].component
    assert component is not None
    return component.options.stride_fraction  # type: ignore[attr-defined]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    catalog = tmp_path / "catalog"
    write(catalog, "models/m1.yaml", model_file())
    return catalog


def pipeline(root: Path, text: str) -> Pipeline:
    write(root, "pipelines/a1.yaml", text)
    return load_catalog(root, registry=REGISTRY).pipelines["a1"]


def errors(root: Path, text: str) -> list[str]:
    write(root, "pipelines/a1.yaml", text)
    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)
    return [str(error) for error in raised.value.errors]


def test_a_bound_option_takes_its_parameters_default(root: Path) -> None:
    resolved = pipeline(root, STRIDE.replace("0.5}", "0.25}"))

    assert stride(resolved, 0) == 0.25
    assert resolved.parameter_values() == {"stride": 0.25}


def test_options_neither_written_nor_bound_keep_the_components_defaults(
    root: Path,
) -> None:
    options = pipeline(root, STRIDE).steps[0].component.options  # type: ignore[union-attr]

    assert options.min_valid_fraction == 0.0


def test_a_parameter_takes_its_schema_from_the_option_it_is_bound_to(
    root: Path,
) -> None:
    (stride,) = pipeline(root, STRIDE).parameters.values()

    assert stride.default == 0.5
    assert stride.schema["type"] == "number"
    assert (stride.schema["minimum"], stride.schema["maximum"]) == (0.05, 1)
    assert stride.schema["description"].startswith("How far apart tiles are")


def test_a_parameter_shared_by_two_options_keeps_the_tighter_bounds(
    root: Path,
) -> None:
    (fraction,) = pipeline(root, ONE_VALUE_FOR_TWO_FRACTIONS).parameters.values()

    assert fraction.schema["minimum"] == 0.05
    assert fraction.schema["maximum"] == 1
    assert fraction.schema["exclusiveMaximum"] == 1
    assert "minimum" in fraction.schema


def test_a_parameter_shared_by_two_options_reaches_both(root: Path) -> None:
    tuned = pipeline(root, ONE_VALUE_FOR_TWO_FRACTIONS).with_parameters(
        {"fraction": 0.75}
    )

    options = tuned.steps[0].component.options  # type: ignore[union-attr]
    assert options.stride_fraction == 0.75
    assert options.min_valid_fraction == 0.75


def test_a_caller_sets_parameters_by_name_and_nothing_else(root: Path) -> None:
    original = pipeline(root, STRIDE)

    tuned = original.with_parameters({"stride": 1.0})

    assert stride(tuned, 0) == 1.0
    assert tuned.parameter_values() == {"stride": 1.0}
    assert stride(original, 0) == 0.5
    with pytest.raises(
        ValueError, match=r"unknown parameters of a1: tile_size; parameters: stride"
    ):
        original.with_parameters({"tile_size": 128})


def test_a_value_that_fails_a_bound_option_names_the_parameter(root: Path) -> None:
    with pytest.raises(ValueError, match="invalid parameters of a1: stride"):
        pipeline(root, STRIDE).with_parameters({"stride": 2})


TILE_SIZE = """
    parameters:
      tile: {default: 64}
      need: {default: false}
    steps:
      - {use: roi, required: {parameter: need}}
      - use: tiles
        tile_size: {parameter: tile}
      - {model: m1}
    outputs: {heatmap: {use: stitch}}
"""

MODE = """
    parameters:
      choice: {default: a}
    steps:
      - {use: pass_slide, mode: {parameter: choice}}
      - {use: tiles}
      - {model: m1}
    outputs: {heatmap: {use: stitch}}
"""


@pytest.mark.parametrize(
    ("values", "names"),
    [({"tile": 128}, "tile"), ({"need": True}, "need")],
    ids=["a tile size the model does not take", "another input"],
)
def test_a_value_that_changes_what_a_component_takes_or_gives_is_refused(
    root: Path, values: dict[str, Any], names: str
) -> None:
    resolved = pipeline(root, TILE_SIZE)

    with pytest.raises(
        ValueError,
        match=f"invalid parameters of a1: {names}; .* takes or gives",
    ):
        resolved.with_parameters(values)


def test_a_value_that_keeps_what_a_component_takes_and_gives_is_taken(
    root: Path,
) -> None:
    tuned = pipeline(root, TILE_SIZE).with_parameters({"need": False})

    assert tuned.steps[0].component.options.required is False  # type: ignore[union-attr]


def test_an_enumeration_option_binds_and_its_default_is_checked(root: Path) -> None:
    loaded = pipeline(root, MODE)
    assert loaded.steps[0].component.options.mode == "a"  # type: ignore[union-attr]
    assert errors(root, MODE.replace("{default: a}", "{default: maybe}"))[0].startswith(
        f"{FILE}:parameters.choice.default: `maybe` is invalid"
    )


def test_the_default_is_kept_beside_the_effective_value(root: Path) -> None:
    tuned = pipeline(root, STRIDE).with_parameters({"stride": 1.0})

    assert tuned.parameters["stride"].default == 0.5
    assert tuned.parameters["stride"].value == 1.0


def test_the_parameters_schema_describes_the_configuration_a_run_may_send(
    root: Path,
) -> None:
    schema = pipeline(root, STRIDE).parameters_schema()

    assert schema["additionalProperties"] is False
    assert schema["properties"]["stride"]["default"] == 0.5
    assert schema["properties"]["stride"]["maximum"] == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            STRIDE.replace("{parameter: stride}", "0.5"),
            [
                f"{FILE}:parameters.stride: parameter `stride` is bound to no "
                "option. Bind it with `<option>: {parameter: stride}` in a "
                "step or an output. Hint: bind it or remove it"
            ],
            id="a parameter bound nowhere",
        ),
        pytest.param(
            STRIDE.replace("{parameter: stride}", "{parameter: strid}"),
            [
                f"{FILE}:steps[0].stride_fraction.parameter: no parameter `strid`. "
                "Parameters: stride. Hint: did you mean `stride`?",
                f"{FILE}:parameters.stride: parameter `stride` is bound to no "
                "option. Bind it with `<option>: {parameter: stride}` in a "
                "step or an output. Hint: bind it or remove it",
            ],
            id="a binding to an undeclared parameter",
        ),
        pytest.param(
            STRIDE.replace("{default: 0.5}", "{default: 2}"),
            [
                f"{FILE}:parameters.stride.default: `2` is invalid: input should "
                "be less than or equal to 1; it is bound to option `stride_fraction` of "
                "`tiles` at steps[0]. stride_fraction: How far apart tiles "
                "are, as a share of the tile size: from 0.05 up to 1. 1 places "
                "tiles side by side; 0.5 overlaps them by half, for a finer "
                "result that takes about four times as long. Hint: change "
                "`default`"
            ],
            id="a default that fails the bound option",
        ),
        pytest.param(
            STRIDE.replace("{default: 0.5}", "{}"),
            [
                f"{FILE}:parameters.stride.default: missing key "
                "`default`. default: The value a run uses "
                "unless a caller or a provider sets one. Hint: add `default: …`"
            ],
            id="a parameter without a default",
        ),
        pytest.param(
            MEAN,
            [
                f"{FILE}:steps[1].scale: parameter `p` is bound to option "
                "`channels` of `mean_intensity` at steps[1], an integer, and to "
                "option `scale`, a number. Options bound to one parameter must "
                "take one type. Hint: bind them to separate parameters"
            ],
            id="bound options of incompatible types",
        ),
        pytest.param(
            STRIDE.replace("{parameter: stride}", "{parameter: stride, default: 1}"),
            [
                f"{FILE}:steps[0].stride_fraction.default: unknown key `default`. "
                "Keys of a binding: parameter. Hint: remove it"
            ],
            id="a binding with more than a parameter name",
        ),
    ],
)
def test_a_parameter_mistake_is_reported_where_it_is(
    root: Path, text: str, expected: list[str]
) -> None:
    assert errors(root, text) == expected


def test_an_option_the_component_does_not_have_cannot_be_bound(root: Path) -> None:
    found = errors(root, STRIDE.replace("stride_fraction", "stride_frac"))

    assert found[0].startswith(f"{FILE}:steps[0].stride_frac: unknown option")


def test_a_pipeline_without_parameters_has_none(root: Path) -> None:
    resolved = pipeline(
        root,
        """
        steps: [{use: tiles, stride_fraction: 0.25}, {model: m1}]
        outputs: {heatmap: {use: stitch}}
        """,
    )

    assert resolved.parameters == {}
    assert stride(resolved, 0) == 0.25


def test_the_environment_patch_changes_a_default(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    write(root, "models/m1.yaml", model_file())
    write(root, "pipelines/a1.yaml", STRIDE)
    write(
        tmp_path,
        "environment/pipelines/a1.yaml",
        "parameters: {stride: {default: 0.75}}",
    )

    loaded = load_catalog(root, tmp_path / "environment", registry=REGISTRY)

    assert loaded.pipelines["a1"].parameter_values() == {"stride": 0.75}


def test_the_repo_catalog_offers_todays_public_names() -> None:
    catalog = load_catalog(Path(__file__).resolve().parents[2] / "catalog")
    values: dict[str, Any] = {
        name: pipeline.parameter_values()
        for name, pipeline in catalog.pipelines.items()
    }

    assert values["prostate-heatmap"] == {
        "stride_fraction": 0.5,
        "min_valid_fraction": 0.0,
    }
    assert values["virchow2-embeddings"]["stride_fraction"] == 1.0
    assert values["tumor-purity"]["threshold"] == 0.5


@pytest.fixture
def two_tilings_root(root: Path) -> Path:
    write(
        root,
        "models/scores-model.yaml",
        model_file(
            input="type: scores, shape: [1, 8, 8], mpp: 32",
            output="type: scores, shape: [1, 1, 1]",
        ),
    )
    return root


def test_two_tiling_steps_bound_to_separate_parameters_are_set_separately(
    two_tilings_root: Path,
) -> None:
    resolved = pipeline(two_tilings_root, TWO_TILINGS)

    tuned = resolved.with_parameters({"second": 0.25})

    assert (stride(tuned, 0), stride(tuned, 3)) == (0.5, 0.25)
    assert tuned.parameter_values() == {"first": 0.5, "second": 0.25}
    assert [
        (n, [b.path for b in p.bindings]) for n, p in resolved.parameters.items()
    ] == [
        ("first", [("steps", 0)]),
        ("second", [("steps", 3)]),
    ]


def test_two_tiling_steps_bound_to_one_parameter_are_set_together(
    two_tilings_root: Path,
) -> None:
    resolved = pipeline(two_tilings_root, SHARED)

    tuned = resolved.with_parameters({"first": 0.25})

    assert (stride(tuned, 0), stride(tuned, 3)) == (0.25, 0.25)
    (first,) = resolved.parameters.values()
    assert [b.path for b in first.bindings] == [("steps", 0), ("steps", 3)]


def test_an_output_option_binds_like_a_step_option(root: Path) -> None:
    resolved = pipeline(
        root,
        """
        parameters:
          threshold: {default: 0.5}
        steps: [{use: tiles}, {model: m1}, {use: stitch}]
        outputs: {purity: {use: region_fraction, threshold: {parameter: threshold}}}
        """,
    )

    tuned = resolved.with_parameters({"threshold": 0.75})

    assert tuned.outputs[0].spelled_out()["threshold"] == 0.75
    assert [b.path for b in resolved.parameters["threshold"].bindings] == [
        ("outputs", "purity")
    ]
