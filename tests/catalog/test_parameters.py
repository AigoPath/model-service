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
    source: {use: slide_tiles, stride_fraction: {parameter: stride}}
    steps: [{model: m1}]
    sinks: [{use: score_grid, output: heatmap}]
"""

ONE_VALUE_FOR_TWO_FRACTIONS = """
    parameters:
      fraction: {default: 0.5}
    source:
      use: slide_tiles
      stride_fraction: {parameter: fraction}
      min_tissue_fraction: {parameter: fraction}
    steps: [{model: m1}]
    sinks: [{use: score_grid, output: heatmap}]
"""

MEAN = """
    parameters:
      p: {default: 1}
    source: {use: slide_tiles, tile_size: 64, mpp: 0.5}
    steps:
      - {use: mean_intensity, channels: {parameter: p}, scale: {parameter: p}}
    sinks: [{use: score_table, output: t}]
"""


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

    assert resolved.source.options.stride_fraction == 0.25
    assert resolved.parameter_values() == {"stride": 0.25}


def test_options_neither_written_nor_bound_keep_the_components_defaults(
    root: Path,
) -> None:
    options = pipeline(root, STRIDE).source.options

    assert options.skip_background is True
    assert options.min_tissue_fraction == 0.0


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

    assert tuned.source.options.stride_fraction == 0.75
    assert tuned.source.options.min_tissue_fraction == 0.75


def test_a_caller_sets_parameters_by_name_and_nothing_else(root: Path) -> None:
    original = pipeline(root, STRIDE)

    tuned = original.with_parameters({"stride": 1.0})

    assert tuned.source.options.stride_fraction == 1.0
    assert tuned.parameter_values() == {"stride": 1.0}
    assert original.source.options.stride_fraction == 0.5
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
      roi: {default: optional}
    source:
      use: slide_tiles
      tile_size: {parameter: tile}
      region_of_interest: {parameter: roi}
    steps: [{model: m1}]
    sinks: [{use: score_grid, output: heatmap}]
"""


@pytest.mark.parametrize(
    ("values", "names"),
    [({"tile": 128}, "tile"), ({"roi": "required"}, "roi")],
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
    tuned = pipeline(root, TILE_SIZE).with_parameters({"roi": "optional"})

    assert tuned.source.options.region_of_interest == "optional"


def test_an_enumeration_option_binds_and_its_default_is_checked(root: Path) -> None:
    assert pipeline(root, TILE_SIZE).source.options.region_of_interest == "optional"
    assert errors(root, TILE_SIZE.replace("{default: optional}", "{default: maybe}"))[
        0
    ].startswith(f"{FILE}:parameters.roi.default: `maybe` is invalid")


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
                "option. Bind it with `<option>: {parameter: stride}` in the "
                "source, a step or a sink. Hint: bind it or remove it"
            ],
            id="a parameter bound nowhere",
        ),
        pytest.param(
            STRIDE.replace("{parameter: stride}", "{parameter: strid}"),
            [
                f"{FILE}:source.stride_fraction.parameter: no parameter `strid`. "
                "Parameters: stride. Hint: did you mean `stride`?",
                f"{FILE}:parameters.stride: parameter `stride` is bound to no "
                "option. Bind it with `<option>: {parameter: stride}` in the "
                "source, a step or a sink. Hint: bind it or remove it",
            ],
            id="a binding to an undeclared parameter",
        ),
        pytest.param(
            STRIDE.replace("{default: 0.5}", "{default: 2}"),
            [
                f"{FILE}:parameters.stride.default: `2` is invalid: input should "
                "be less than or equal to 1; it is bound to option `stride_fraction` of "
                "`slide_tiles` at source. stride_fraction: How far apart tiles "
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
                f"{FILE}:steps[0].scale: parameter `p` is bound to option "
                "`channels` of `mean_intensity` at steps[0], an integer, and to "
                "option `scale`, a number. Options bound to one parameter must "
                "take one type. Hint: bind them to separate parameters"
            ],
            id="bound options of incompatible types",
        ),
        pytest.param(
            STRIDE.replace("{parameter: stride}", "{parameter: stride, default: 1}"),
            [
                f"{FILE}:source.stride_fraction.default: unknown key `default`. "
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

    assert found[0].startswith(f"{FILE}:source.stride_frac: unknown option")


def test_a_pipeline_without_parameters_has_none(root: Path) -> None:
    resolved = pipeline(
        root,
        """
        source: {use: slide_tiles, stride_fraction: 0.25}
        steps: [{model: m1}]
        sinks: [{use: score_grid, output: heatmap}]
        """,
    )

    assert resolved.parameters == {}
    assert resolved.source.options.stride_fraction == 0.25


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
        "skip_background": True,
        "min_tissue_fraction": 0.0,
    }
    assert values["virchow2-embeddings"]["stride_fraction"] == 1.0
    assert values["tumor-purity"]["threshold"] == 0.5
