"""Pipeline files: what they resolve to and every load-time check."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from components import Value
from model_service.catalog import CatalogInvalid, load_catalog
from tests.support.paths import RATIONAI_TEST
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from model_service.catalog.pipelines import Pipeline


CATALOG = Path(__file__).resolve().parents[2] / "catalog"

HEATMAP = """
    steps: [{use: tiles}, {model: m1}]
    outputs: {heatmap: {use: stitch}}
"""
PATH = "catalog/pipelines/a1.yaml"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    catalog = tmp_path / "catalog"
    write(catalog, "models/m1.yaml", model_file())
    return catalog


def pipeline(root: Path, pipeline_id: str = "a1") -> Pipeline:
    return load_catalog(root, registry=REGISTRY).pipelines[pipeline_id]


def errors(root: Path) -> list[str]:
    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)
    return [str(error) for error in raised.value.errors]


def heatmap_ids() -> list[str]:
    pipelines = load_catalog(CATALOG).pipelines
    return sorted(
        i
        for i, p in pipelines.items()
        if any(o.component.name == "stitch" for o in p.outputs)
    )


@pytest.mark.parametrize("environment", [None, RATIONAI_TEST])
@pytest.mark.parametrize("pipeline_id", heatmap_ids())
def test_heatmap_pipelines_tile_at_their_models_geometry(
    environment: Path | None, pipeline_id: str
) -> None:
    catalog = load_catalog(CATALOG, environment)
    heatmap = catalog.pipelines[pipeline_id]
    (model_id,) = heatmap.models
    served = catalog.models[model_id]
    tiles = heatmap.steps[2]

    assert tiles.component is not None
    assert tiles.component.name == "tiles"
    assert tiles.spelled_out()["tile_size"] == served.input.shape[-1]
    assert tiles.spelled_out()["mpp"] == served.input.mpp
    assert heatmap.value == Value(
        "scores",
        "float32",
        served.output.shape,
        resolution=served.gives.resolution,
    )


@pytest.mark.parametrize("environment", [None, RATIONAI_TEST])
@pytest.mark.parametrize(
    ("pipeline_id", "score_map"),
    [("prostate-heatmap", (1, 1, 1)), ("episeg-heatmap", (1, 1024, 1024))],
)
def test_the_prostate_and_episeg_heatmaps_tile_half_a_tile_apart(
    environment: Path | None, pipeline_id: str, score_map: tuple[int, int, int]
) -> None:
    heatmap = load_catalog(CATALOG, environment).pipelines[pipeline_id]
    (model,) = heatmap.models.values()

    assert heatmap.parameter_values() == {
        "stride_fraction": 0.5,
        "min_valid_fraction": 0.0,
    }
    assert heatmap.inputs == {"slide": True, "region_of_interest": False}
    assert heatmap.value == Value(
        "scores", "float32", score_map, resolution=model.gives.resolution
    )
    assert [(o.name, o.component.name) for o in heatmap.outputs] == [
        ("heatmap", "stitch")
    ]


def test_tumor_purity_stitches_then_measures_and_writes_the_map() -> None:
    purity = load_catalog(CATALOG).pipelines["tumor-purity"]

    assert [s.label for s in purity.steps] == [
        "`tissue_otsu`",
        "`roi`",
        "`tiles`",
        "model `episeg-1`",
        "`stitch`",
    ]
    assert [(o.name, o.format.name) for o in purity.outputs] == [
        ("purity", "region_values"),
        ("heatmap", "score_grid"),
    ]
    assert purity.inputs == {"slide": True, "region_of_interest": True}


@pytest.mark.parametrize(
    ("steps", "inputs"),
    [
        ("{use: roi, required: true}, ", {"slide": True, "region_of_interest": True}),
        ("{use: roi}, ", {"slide": True, "region_of_interest": False}),
        ("{use: mask_input}, ", {"slide": True, "tissue_mask": True}),
        ("", {"slide": True}),
    ],
    ids=["a required roi", "an optional roi", "a mask input", "no narrowing step"],
)
def test_inputs_follow_from_the_components(
    root: Path, steps: str, inputs: dict[str, bool]
) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        HEATMAP.replace("{use: tiles}", f"{steps}{{use: tiles}}"),
    )

    assert pipeline(root).inputs == inputs


def test_a_component_that_requires_an_input_wins_over_one_that_reads_it(
    root: Path,
) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        """
            steps:
              - {use: tiles}
              - {model: m1}
              - {use: stitch}
            outputs: {purity: {use: region_fraction}, map: {use: write}}
        """,
    )

    assert pipeline(root).inputs == {"slide": True, "region_of_interest": False}

    write(
        root,
        "pipelines/a1.yaml",
        """
            steps:
              - {use: roi, required: true}
              - {use: tiles}
              - {model: m1}
              - {use: stitch}
            outputs: {purity: {use: region_fraction}}
        """,
    )

    assert pipeline(root).inputs == {"slide": True, "region_of_interest": True}


def test_a_tiling_step_takes_its_geometry_from_the_model_after_it(root: Path) -> None:
    write(root, "pipelines/a1.yaml", HEATMAP)

    tiles = pipeline(root).steps[0].spelled_out()

    assert (tiles["tile_size"], tiles["mpp"]) == (64, 0.5)


def test_explicit_geometry_that_agrees_with_the_model_loads(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        HEATMAP.replace("{use: tiles}", "{use: tiles, tile_size: 64, mpp: 0.5}"),
    )

    assert pipeline(root).steps[0].spelled_out()["tile_size"] == 64


def test_explicit_geometry_stands_when_another_step_sits_between(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        """
            steps:
              - {use: tiles, tile_size: 96, mpp: 0.5}
              - {use: center_crop, size: 64}
              - {model: m1}
            outputs: {heatmap: {use: stitch}}
        """,
    )

    assert pipeline(root).steps[0].spelled_out()["tile_size"] == 96


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param(
            {"pipelines/a1.yaml": HEATMAP.replace("model: m1", "model: m2")},
            [
                f"{PATH}:steps[1].model: no model `m2`. Models: m1. Hint: add "
                "catalog/models/m2.yaml or fix the name"
            ],
            id="unknown model",
        ),
        pytest.param(
            {"pipelines/a1.yaml": "steps: [{foo: 1}]\noutputs: {h: {use: stitch}}"},
            [
                f"{PATH}:steps[0]: the step is neither a component nor a model "
                "step: ['foo']. A component `{use: <name>, <option>: <value>, …}` "
                "or a model `{model: <model id>}`. Hint: start the entry with "
                "`use: <component>` or with `model: <model id>`"
            ],
            id="a malformed step names both forms",
        ),
        pytest.param(
            {"pipelines/a1.yaml": "steps: [tiles]\noutputs: {h: {use: stitch}}"},
            [
                f"{PATH}:steps[0]: the step is neither a component nor a model "
                "step: tiles. A component `{use: <name>, <option>: <value>, …}` "
                "or a model `{model: <model id>}`. Hint: start the entry with "
                "`use: <component>` or with `model: <model id>`"
            ],
            id="a step that is no mapping",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": "steps: [{use: tiles, model: m1}]\n"
                "outputs: {h: {use: stitch}}"
            },
            [
                f"{PATH}:steps[0]: the step has both `use:` and `model:`. A "
                "component `{use: <name>, <option>: <value>, …}` or a model "
                "`{model: <model id>}`. Hint: start the entry with `use: "
                "<component>` or with `model: <model id>`"
            ],
            id="a step of both forms",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": "steps: [{model: m1, tile_size: 3}]\n"
                "outputs: {h: {use: stitch}}"
            },
            [
                f"{PATH}:steps[0].tile_size: unknown key `tile_size`. Keys of a "
                "model step: model. Hint: remove it"
            ],
            id="a model step with an option",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": HEATMAP.replace(
                    "{use: tiles}", "{use: tiles, tile_size: 128}"
                )
            },
            [
                f"{PATH}:steps[0].tile_size: `128`, but model `m1` right after it "
                "takes 64. The model's value, tile_size 64 and mpp 0.5. Hint: "
                "leave `tile_size` and `mpp` out so the model after `tiles` sets "
                "them; with a step in between, or no model, set both"
            ],
            id="geometry conflicts with the model",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": HEATMAP.replace(
                    "{use: tiles}", "{use: tiles, mpp: 1.0}"
                )
            },
            [
                f"{PATH}:steps[0].mpp: `1.0`, but model `m1` right after it takes "
                "0.5. The model's value, tile_size 64 and mpp 0.5. Hint: leave "
                "`tile_size` and `mpp` out so the model after `tiles` sets them; "
                "with a step in between, or no model, set both"
            ],
            id="resolution conflicts with the model",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps:
                      - {use: tiles}
                      - {use: center_crop, size: 64}
                      - {model: m1}
                    outputs: {heatmap: {use: stitch}}
                """
            },
            [
                f"{PATH}:steps[0]: `tiles` leaves out `tile_size, mpp`, but "
                "`center_crop` sits right after it, between it and model `m1`; "
                "only the model directly after takes part. E.g. `{use: tiles, "
                "tile_size: 256, mpp: 1.0}`. Hint: leave `tile_size` and `mpp` "
                "out so the model after `tiles` sets them; with a step in "
                "between, or no model, set both"
            ],
            id="inference blocked by a step in between",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles}]
                    outputs: {heatmap: {use: write}}
                """
            },
            [
                f"{PATH}:steps[0]: `tiles` leaves out `tile_size, mpp`, but no "
                "model follows it to take them from. E.g. `{use: tiles, "
                "tile_size: 256, mpp: 1.0}`. Hint: leave `tile_size` and `mpp` "
                "out so the model after `tiles` sets them; with a step in "
                "between, or no model, set both"
            ],
            id="no model after the tiling step",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{model: m1}]
                    outputs: {heatmap: {use: stitch}}
                """
            },
            [
                f"{PATH}:steps[0]: model `m1` takes image uint8[3,64,64] (one "
                "item) at 0.5 mpp (model m1), but the run's slide gives slide "
                "object (one item). A value image uint8[3,64,64] (one item) at "
                "0.5 mpp. Hint: pick a component that takes slide object (one "
                "item), or put a step before it that gives image "
                "uint8[3,64,64] (one item) at 0.5 mpp"
            ],
            id="a model straight after the slide",
        ),
        pytest.param(
            {
                "models/m2.yaml": model_file(mpp=1.0),
                "pipelines/a1.yaml": HEATMAP.replace(
                    "[{use: tiles}, {model: m1}]",
                    "[{use: tiles}, {model: m1}, {model: m2}]",
                ),
            },
            [
                f"{PATH}:steps[2]: model `m2` takes image uint8[3,64,64] at 1 mpp "
                "(model m2), but model `m1` at steps[1] gives scores "
                "float32[1,1,1] at 32 mpp (model m1). A value image "
                "uint8[3,64,64] at 1 mpp. Hint: pick a component that takes "
                "scores float32[1,1,1] at 32 mpp, or put a step before it that "
                "gives image uint8[3,64,64] at 1 mpp"
            ],
            id="a model after a model takes what it gives",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles}, {model: m1}, {use: stitch}, {use: stitch}]
                    outputs: {heatmap: {use: write}}
                """
            },
            [
                f"{PATH}:steps[3]: `stitch` takes scores float32[c,?,?], but "
                "`stitch` at steps[2] gives scores float32[1,?,?] (one item) at "
                "32 mpp (model m1); it takes many items, the value is one item. "
                "A value scores float32[c,?,?]. Hint: pick a component that "
                "takes scores float32[1,?,?] (one item) at 32 mpp, or put a step "
                "before it that gives scores float32[c,?,?]"
            ],
            id="a gather after a gather",
        ),
        pytest.param(
            {"pipelines/a1.yaml": HEATMAP.replace("{use: stitch}", "{use: stack}")},
            [
                f"{PATH}:outputs.heatmap: `stack` takes embedding float32[...], "
                "but model `m1` at steps[1] gives scores float32[1,1,1] at 32 mpp "
                "(model m1). A value embedding float32[...]. Hint: put a model "
                "step with `output: {type: embedding, …}` before it"
            ],
            id="an output takes another value type",
        ),
        pytest.param(
            {"pipelines/a1.yaml": HEATMAP.replace("{use: stitch}", "{use: write}")},
            [
                f"{PATH}:outputs.heatmap: `write` takes scores float32[1,1,1] (one "
                "item) at 32 mpp (model m1), but model `m1` at steps[1] gives "
                "scores float32[1,1,1] at 32 mpp (model m1); it takes one item, "
                "the value is many items. A value scores float32[1,1,1] (one "
                "item) at 32 mpp. Hint: pick a component that takes scores "
                "float32[1,1,1] at 32 mpp, or put a step before it that gives "
                "scores float32[1,1,1] (one item) at 32 mpp"
            ],
            id="an output that takes one item cannot take tiles",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles}, {model: m1}, {use: stitch}]
                    outputs: {heatmap: {use: score_table}}
                """
            },
            [
                f"{PATH}:outputs.heatmap: `score_table` takes scores "
                "float32[?,1,1], but `stitch` at steps[2] gives scores "
                "float32[1,?,?] (one item) at 32 mpp (model m1); it takes many "
                "items, the value is one item. A value scores float32[?,1,1]. "
                "Hint: pick a component that takes scores float32[1,?,?] (one "
                "item) at 32 mpp, or put a step before it that gives scores "
                "float32[?,1,1]"
            ],
            id="an output that takes tiles cannot take the final map",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles}, {model: m1}]
                    outputs:
                      heatmap: {use: stitch}
                      heatmap: {use: stitch}
                """
            },
            [
                f"{PATH}: not valid YAML at line 5, column 3: found the key "
                "'heatmap' twice. A mapping of keys to values. Hint: fix the "
                "syntax near line 5"
            ],
            id="two outputs of one name",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles}, {model: m1}]
                    outputs: {heatmap: {parameter: x}}
                """
            },
            [
                f"{PATH}:outputs.heatmap: an output cannot be bound to a "
                "parameter. `outputs: {<name>: {use: <output>, …}}`; the name is "
                "fixed. Hint: write the output component; bind its options instead"
            ],
            id="binding an output refused",
        ),
        pytest.param(
            {"pipelines/a1.yaml": "steps: [{use: tiles}, {model: m1}]"},
            [
                f"{PATH}:outputs: missing `outputs:`. `outputs: {{<name>: {{use: "
                "<output>, …}, …}`. Hint: add at least one output under `outputs:`"
            ],
            id="no outputs",
        ),
        pytest.param(
            {"pipelines/a1.yaml": HEATMAP.replace("heatmap:", "Heat-Map:")},
            [
                f"{PATH}:outputs.Heat-Map: `Heat-Map` is not a snake_case name. "
                "Names like `heatmap` or `tumor_purity`; the file is named after "
                "it. Hint: rename the output"
            ],
            id="an output name that is no file name",
        ),
    ],
)
def test_a_mistake_is_reported_where_it_is(
    root: Path, files: dict[str, str], expected: list[str]
) -> None:
    for name, text in files.items():
        write(root, name, text)

    assert errors(root) == expected


MAP_PIPELINE = """
    steps:
      - {use: tiles, tile_size: 64, mpp: 0.5}
      - {model: m1}
      - {use: stitch}
      - {use: tiles, tile_size: 8, mpp: MPP}
      - {model: scores-model}
      - {use: stitch}
    outputs: {heatmap: {use: write}}
"""


def map_catalog(root: Path, mpp: str) -> None:
    write(
        root,
        "models/scores-model.yaml",
        model_file(
            input="type: scores, shape: [1, 8, 8], mpp: 32",
            output="type: scores, shape: [1, 1, 1]",
        ),
    )
    write(
        root,
        "pipelines/a1.yaml",
        MAP_PIPELINE.replace("MPP", mpp),
    )


def test_tiling_a_stitched_map_at_its_own_resolution_loads(root: Path) -> None:
    map_catalog(root, "32")

    assert pipeline(root).value.type == "scores"


def test_tiling_a_map_at_another_resolution_is_refused(root: Path) -> None:
    map_catalog(root, "16")

    (error,) = errors(root)
    assert error.startswith(
        f"{PATH}:steps[3]: `tiles` takes scores float32[c,?,?] (one item) at 16 "
        "mpp, but `stitch` at steps[2] gives scores float32[1,?,?] (one item) "
        "at 32 mpp"
    )


def test_tiles_given_what_they_cannot_cut_are_refused(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        """
            steps:
              - {use: tiles, tile_size: 64, mpp: 0.5}
              - {use: tiles}
              - {model: m1}
            outputs: {heatmap: {use: stitch}}
        """,
    )

    error = errors(root)[0]
    assert error.startswith(
        f"{PATH}:steps[1]: `tiles` takes image uint8[3,?,?] (one item)"
    )


def test_a_score_threshold_refuses_what_is_not_a_score_map(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        """
            steps:
              - {use: read_level, mpp: 32}
              - {use: score_threshold}
              - {use: tiles}
              - {model: m1}
            outputs: {heatmap: {use: stitch}}
        """,
    )

    (error,) = errors(root)
    assert error.startswith(f"{PATH}:steps[1]: `score_threshold` takes scores")


def test_a_score_threshold_refuses_scores_that_are_not_one_stitched_map(
    root: Path,
) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        """
            steps:
              - {use: tiles}
              - {model: m1}
              - {use: score_threshold}
              - {use: tiles}
              - {model: m1}
            outputs: {heatmap: {use: stitch}}
        """,
    )

    (error,) = errors(root)
    assert "put a gather (`stitch`) before it" in error


@pytest.mark.parametrize(
    "option", ["tile_size: true", "mpp: .nan", "stride_fraction: 5"]
)
def test_a_tiling_option_of_the_wrong_kind_is_refused(root: Path, option: str) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        HEATMAP.replace("{use: tiles}", f"{{use: tiles, {option}}}"),
    )

    (error,) = errors(root)
    assert error.startswith(f"{PATH}:steps[0].{option.split(':')[0]}")


def test_steps_that_are_no_list_are_refused(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        "steps: {use: tiles}\noutputs: {heatmap: {use: stitch}}",
    )

    assert errors(root) == [
        f"{PATH}:steps: not a list. `steps: [{{use: <name>, …}}, …]`. Hint: write "
        "`steps:` as a list"
    ]


def test_a_step_that_gives_one_item_does_not_feed_an_output_taking_many(
    root: Path,
) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        """
            steps: [{use: tiles}, {model: m1}, {use: stitch}]
            outputs: {t: {use: score_table}}
        """,
    )

    (error,) = errors(root)
    assert "it takes many items, the value is one item" in error


def test_the_resolved_final_value_is_what_the_outputs_take(root: Path) -> None:
    write(root, "pipelines/a1.yaml", HEATMAP)

    resolved = pipeline(root)

    assert resolved.value == Value("scores", "float32", (1, 1, 1), resolution=32.0)
    (output,) = resolved.outputs
    assert output.format.name == "score_grid"
    assert output.writes.type == "scores"
