"""Pipeline files: what they resolve to and every load-time check."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from components import Col
from model_service.catalog import CatalogInvalid, load_catalog
from tests.support.paths import RATIONAI_TEST
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from model_service.catalog.pipelines import Pipeline


CATALOG = Path(__file__).resolve().parents[2] / "catalog"

HEATMAP = """
    source: {use: slide_tiles}
    steps: [{model: m1}]
    sinks: [{use: score_grid, model: m1, output: heatmap}]
"""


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
        i for i, e in pipelines.items() if any(s.name == "score_grid" for s in e.sinks)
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

    assert heatmap.source.name == "slide_tiles"
    assert (heatmap.source.options.tile_size, heatmap.source.options.mpp) == (
        served.input.tile_size,
        served.input.mpp,
    )
    output = served.output
    assert heatmap.columns[model_id] == Col(
        "float32", (output.channels, output.size, output.size)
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

    assert heatmap.settings() == {
        "stride_fraction": 0.5,
        "skip_background": True,
        "min_tissue_fraction": 0.0,
    }
    assert heatmap.inputs == {"slide": True, "region_of_interest": False}
    assert heatmap.columns[next(iter(heatmap.models))] == Col("float32", score_map)
    assert [(s.name, s.options.output) for s in heatmap.sinks] == [
        ("score_grid", "heatmap")
    ]


@pytest.mark.parametrize(
    ("roi", "inputs"),
    [
        ("required", {"slide": True, "region_of_interest": True}),
        ("optional", {"slide": True, "region_of_interest": False}),
        ("ignored", {"slide": True}),
    ],
)
def test_inputs_follow_from_the_source_options(
    root: Path, roi: str, inputs: dict[str, bool]
) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        HEATMAP.replace(
            "{use: slide_tiles}", f"{{use: slide_tiles, region_of_interest: {roi}}}"
        ),
    )

    assert pipeline(root).inputs == inputs


def test_a_caller_overrides_per_run_settings_and_nothing_else(root: Path) -> None:
    write(root, "pipelines/a1.yaml", HEATMAP)
    resolved = pipeline(root)

    tuned = resolved.with_settings({"stride_fraction": 1.0})

    assert tuned.settings()["stride_fraction"] == 1.0
    assert resolved.settings()["stride_fraction"] == 0.5
    with pytest.raises(ValueError, match="settings: min_tissue_fraction, "):
        resolved.with_settings({"tile_size": 128})
    with pytest.raises(ValueError, match="stride_fraction"):
        resolved.with_settings({"stride_fraction": 2})


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param(
            {"pipelines/a1.yaml": HEATMAP.replace("model: m1", "model: m2")},
            [
                "catalog/pipelines/a1.yaml:steps[0].model: no model `m2`. "
                "Models: m1. Hint: add catalog/models/m2.yaml or "
                "fix the name"
            ],
            id="unknown model",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": HEATMAP.replace(
                    "{use: slide_tiles}", "{use: slide_tiles, tile_size: 128}"
                )
            },
            [
                "catalog/pipelines/a1.yaml:source.tile_size: `128`, but model step "
                "`m1` takes 64. The first model step's value. Hint: leave "
                "`tile_size` and `mpp` out so the first model step sets them; a "
                "model-free pipeline sets both"
            ],
            id="geometry conflicts with the model",
        ),
        pytest.param(
            {
                "models/m2.yaml": model_file(mpp=1.0),
                "pipelines/a1.yaml": HEATMAP.replace(
                    "[{model: m1}]", "[{model: m1}, {model: m2}]"
                ),
            },
            [
                "catalog/pipelines/a1.yaml:steps[1].model: model step `m2` takes 64 "
                "px tiles at 1.0 µm/px, but the first model step `m1` takes 64 px "
                "at 0.5 µm/px. Model steps that read the same tiles. Hint: a "
                "pipeline reads one tile geometry; split it into two pipelines"
            ],
            id="two model steps with different geometry",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    source: {use: slide_tiles}
                    sinks: [{use: score_grid, output: heatmap}]
                """
            },
            [
                "catalog/pipelines/a1.yaml:source: a model-free pipeline must set "
                "`tile_size` and `mpp`. E.g. `source: {use: slide_tiles, "
                "tile_size: 256, mpp: 1.0}`. Hint: leave `tile_size` and `mpp` "
                "out so the first model step sets them; a model-free pipeline "
                "sets both",
                "catalog/pipelines/a1.yaml:sinks[0]: `score_grid` reads `scores`, "
                "which nothing before it adds. Added by: mean_intensity. Hint: "
                "name the model it writes with `model: <id>`, or put a component "
                "that adds `scores` before it",
            ],
            id="model-free without geometry or scores",
        ),
        pytest.param(
            {
                "models/m1.yaml": model_file(output="kind: scores, size: 4"),
                "pipelines/a1.yaml": HEATMAP.replace(
                    "use: score_grid, model: m1, output: heatmap",
                    "use: score_table, model: m1, output: t",
                ),
            },
            [
                "catalog/pipelines/a1.yaml:sinks[0]: `score_table` reads `m1` "
                "as float32[?,1,1], but model step `m1` adds float32[1,4,4] "
                "(model m1). A column float32[?,1,1]. Hint: pick a model or "
                "step whose `m1` fits, or a sink that reads float32[1,4,4]",
            ],
            id="column shape mismatch",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    source: {use: grid, tile_size: 64}
                    steps: [{model: m1}]
                    sinks: [{use: score_grid, model: m1, output: heatmap}]
                """
            },
            [
                "catalog/pipelines/a1.yaml:sinks[0]: `score_grid` reads frame "
                "fields level, mpp_x, mpp_y, stride_x, stride_y, which `grid` "
                "doesn't give. Frame fields of `grid`: extent_x, extent_y, "
                "tile_extent_x, tile_extent_y. Hint: use a source that gives "
                "them, e.g. slide_tiles",
                "catalog/pipelines/a1.yaml:sinks[0]: `score_grid` reads `tile_x`, "
                "which nothing before it adds. Added by: slide_tiles. Hint: put "
                "a component that adds `tile_x` before it",
                "catalog/pipelines/a1.yaml:sinks[0]: `score_grid` reads `tile_y`, "
                "which nothing before it adds. Added by: slide_tiles. Hint: put "
                "a component that adds `tile_y` before it",
            ],
            id="frame fields the source lacks",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    source: {use: slide_tiles, tile_size: 64, mpp: 0.5}
                    steps: [{use: mean_intensity}, {use: mean_intensity}]
                    sinks: [{use: score_grid, output: heatmap}]
                """
            },
            [
                "catalog/pipelines/a1.yaml:steps[1]: per-run setting `scale` of "
                "`mean_intensity` is also a setting of `mean_intensity` at "
                "steps[0]. Settings are flat names, one per pipeline. Hint: drop "
                "one of the two components or use another in its place",
            ],
            id="per-run setting collision",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": HEATMAP.replace(
                    "[{use: score_grid, model: m1, output: heatmap}]",
                    "[{use: score_grid, model: m1, output: heatmap}, "
                    "{use: score_table, model: m1, output: heatmap}]",
                )
            },
            [
                "catalog/pipelines/a1.yaml:sinks[1].output: output `heatmap` is "
                "also written by sinks[0]. One sink per output name. Hint: "
                "rename one `output:`",
            ],
            id="two sinks with one output",
        ),
    ],
)
def test_a_mistake_is_reported_where_it_is(
    root: Path, files: dict[str, str], expected: list[str]
) -> None:
    for name, text in files.items():
        write(root, name, text)

    assert errors(root) == expected


@pytest.mark.parametrize(
    "source", ["{use: slide_tiles, tile_size: true}", "{use: slide_tiles, mpp: .nan}"]
)
def test_a_source_option_of_the_wrong_kind_is_refused(root: Path, source: str) -> None:
    write(root, "pipelines/a1.yaml", HEATMAP.replace("{use: slide_tiles}", source))

    (error,) = errors(root)
    assert error.startswith("catalog/pipelines/a1.yaml:source.")


def two_heatmaps(root: Path, sinks: str) -> None:
    write(root, "models/m2.yaml", model_file())
    write(
        root,
        "pipelines/a1.yaml",
        f"""
        source: {{use: slide_tiles}}
        steps: [{{model: m1}}, {{model: m2}}]
        sinks: {sinks}
        """,
    )


def test_each_model_writes_a_column_named_after_it(root: Path) -> None:
    two_heatmaps(
        root,
        "[{use: score_grid, model: m1, output: a}, "
        "{use: score_grid, model: m2, output: b}]",
    )

    resolved = pipeline(root)

    assert {"m1", "m2"} <= resolved.columns.keys()
    assert "scores" not in resolved.columns


def test_a_sink_names_the_model_whose_output_it_writes(root: Path) -> None:
    two_heatmaps(root, "[{use: score_grid, output: a}]")

    assert any(
        "`score_grid` reads `scores`, which nothing before it adds" in e
        and "name the model it writes with `model: <id>`" in e
        for e in errors(root)
    )


def test_a_sink_model_must_be_a_step_of_the_pipeline(root: Path) -> None:
    two_heatmaps(root, "[{use: score_grid, model: m9, output: a}]")

    assert any(
        "sinks[0].model: `m9` is not a model step of this pipeline" in e
        for e in errors(root)
    )


def test_a_sink_must_fit_its_models_output(root: Path) -> None:
    write(
        root,
        "models/m2.yaml",
        model_file(output="kind: embedding, summaries: [global, local_mean]"),
    )
    write(
        root,
        "pipelines/a1.yaml",
        """
        source: {use: slide_tiles}
        steps: [{model: m1}, {model: m2}]
        sinks: [{use: score_grid, model: m2, output: a}]
        """,
    )

    assert any("`score_grid` reads `m2`" in e for e in errors(root))


PIN = "0" * 64


def head_file(model: str = "enc", views: str = "[global, local_mean]") -> str:
    return f"""
        loader: {{use: mlflow, uri: "file:///w/head.onnx", sha256: "{PIN}"}}
        runtime: {{use: onnx, tensorrt: false}}
        input: {{model: {model}, views: {views}}}
        output: {{kind: scores, channels: 7, size: 1}}
        batching: {{max_size: 64, wait_s: 0.01}}
        resources: {{cpus: 1, memory_gib: 1}}
    """


def head_pipeline_files(root: Path, steps: str, head: str | None = None) -> None:
    write(
        root,
        "models/enc.yaml",
        model_file(output="kind: embedding, summaries: [global, local_mean]"),
    )
    write(root, "models/head.yaml", head or head_file())
    write(
        root,
        "pipelines/a1.yaml",
        f"""
        source: {{use: slide_tiles}}
        steps: {steps}
        sinks: [{{use: score_grid, model: head, output: classes}}]
        """,
    )


def test_a_head_after_its_encoder_scores_each_tile(root: Path) -> None:
    head_pipeline_files(root, "[{model: enc}, {model: head}]")

    resolved = pipeline(root)

    assert resolved.columns["head"] == Col("float32", (7, 1, 1))
    assert resolved.source.options.tile_size == 64


def test_a_head_needs_its_encoder_before_it(root: Path) -> None:
    head_pipeline_files(root, "[{model: head}, {model: enc}]")

    assert any("reads `enc`, which nothing before it adds" in e for e in errors(root))


def test_a_head_reads_views_its_encoder_gives(root: Path) -> None:
    head_pipeline_files(
        root, "[{model: enc}, {model: head}]", head_file(views="[global, cls]")
    )

    assert any(
        "steps[1].model: model step `head` reads view `cls` of `enc`" in e
        for e in errors(root)
    )


def test_a_head_reads_an_embedding(root: Path) -> None:
    write(root, "models/head.yaml", head_file(model="m1"))
    write(
        root,
        "pipelines/a1.yaml",
        """
        source: {use: slide_tiles}
        steps: [{model: m1}, {model: head}]
        sinks: [{use: score_grid, model: head, output: classes}]
        """,
    )

    assert any("`m1` gives scores, not an embedding" in e for e in errors(root))
