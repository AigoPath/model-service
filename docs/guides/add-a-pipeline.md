# Add a pipeline

A pipeline is one slide-in, results-out job, written as one YAML file in
`catalog/pipelines/`. A source produces items from the slide, steps transform
them (a `{model: <id>}` step calls a model on each tile), and sinks
collect the results into files of a [data format](../reference/formats.md).
The file name is the pipeline's ID: `POST /v1/pipelines/<id>/run` runs it.

You need a model for it to call. If yours isn't deployed yet,
[add it](add-a-model.md) first.

## 1. Write the file

`catalog/pipelines/prostate-heatmap.yaml` without its EMPAIA section is the
whole heatmap job:

```yaml
# yaml-language-server: $schema=../.schemas/pipelines.schema.json
summary: Scores each tile of a prostate slide into a heatmap.
parameters:
  stride_fraction: {default: 0.5}
  skip_background: {default: true}
  min_tissue_fraction: {default: 0.0}
source:
  use: slide_tiles
  stride_fraction: {parameter: stride_fraction}
  skip_background: {parameter: skip_background}
  min_tissue_fraction: {parameter: min_tissue_fraction}
steps:
  - {model: prostate-classifier-1}
sinks:
  - {use: score_grid, output: heatmap}
```

Copy it to `catalog/pipelines/my-heatmap.yaml`, keep the first line, and
change what differs:

- `steps` names your model. One value flows down the list: the source
  gives each tile, every step takes what the step before it gives, and the
  sinks take the last value. The source reads tiles at the first model
  step's tile size and `mpp` (its `input.shape` and `input.mpp`), so the
  geometry can't drift from what the model expects. A model after another
  needs only that the value before it fits what it takes:
  `[{model: virchow2}, {model: tissue-head}]`.
- `source` options are written as values (`stride_fraction: 1.0` places tiles
  side by side, 0.5 overlaps them by half) or bound to a parameter.
  Options you neither write nor bind keep the component's default.
  `region_of_interest: required` makes callers send regions: a
  [`regions`](../reference/formats.md#regions) GeoJSON file of polygons
  with IDs. The source reads only tiles that overlap one.
- `parameters` is the pipeline's interface: what a caller may change, each
  with its default. Bind an option with `option: {parameter: <name>}`; a
  bound option holds no value of its own. Several options, in one component
  or in two, can share a parameter, as long as they take one type. The
  parameter's JSON Schema, bounds and description come from the options
  bound to it (the tightest bounds win), so a parameter that is bound
  nowhere, a binding to a parameter the file doesn't declare, a default a
  bound option refuses and options of different types bound together are
  load errors. Write a parameter name in `snake_case`; callers and EMPAIA use it.
- `sinks` names what the run writes. `score_grid` averages each tile's
  scores into a grid over the slide; `embedding_table` writes one feature row
  per tile and needs an encoder, a model with `output: {type: embedding}`.

[Components](../reference/components.md) lists every source, step and sink
with its options and the value it takes and gives.

## 2. Check it

```sh
uv run pytest tests/catalog
```

The check follows the value from the source through each step to the
sinks, with the real shapes of your models, and reports the first step that
takes something else. A score map sink after an encoder, for example:

```text
catalog/pipelines/my-heatmap.yaml:sinks[0]: `score_grid` takes scores float32[?,?,?], but model `virchow2` at steps[0] gives embedding float32[2,?] (model virchow2). A value scores float32[?,?,?]. Hint: pick a component that takes embedding float32[2,?], or put a step before it that gives scores float32[?,?,?]
```

A value is compared by its type, dtype, shape, item count and resolution; one
that is a single item where the next step takes many (or the other way round)
is an ordinary mismatch, named at both ends like any other.

A misspelt model ID gets the list of models that exist. Once the
check passes, regenerate the reference docs and commit them with the file:

```sh
PYTHONPATH=src uv run tools/generate.py
```

## 3. Test it

`uv run pytest tests/catalog` is the quick check while you edit. Before you
deploy, run the whole suite once:

```sh
uv run pytest
```

It needs the development environment from the README's
[Develop](../../README.md#develop) section: `uv sync` with the process
extras, and a PostgreSQL container if you want the scheduler tests to run
rather than skip. With `helm` installed, the suite renders the chart with
your pipeline, and it checks the generated docs, so it catches mistakes the
catalog check can't see. Nothing else checks the file before the cluster
loads it.

## 4. Deploy and run it

Add the ID to `pipelines` in the environment's values file if it names IDs,
as `environments/rationai-test/values.yaml` does, and `helm upgrade`. The chart refuses to
render a pipeline whose model the release doesn't deploy.

From Python, with the RationAI SDK:

```python
from rationai import Client, formats
from rationai.types import PipelineRequest, InputAccess, SharedPathInput

with Client(base_url="http://<model-service>:8080") as client:
    result = client.pipelines.run(
        "my-heatmap",
        PipelineRequest(
            inputs={"slide": SharedPathInput("slides/slide.mrxs")},
            input_access=InputAccess("shared_storage", {"root": "/mnt/data"}),
            output_path="outputs/my-heatmap.npz",
            configuration={"stride_fraction": 1.0},
        ),
    )

grid = formats.read(result.outputs["heatmap"].path, result.outputs["heatmap"].media_type)
```

`client.pipelines.schedule` takes the same request and runs it as a durable
execution you can poll and cancel. `configuration` sets parameters by name for
one run; a name the pipeline doesn't declare is refused.
`GET /v1/pipelines` lists each pipeline's `parameters` as `{name: {schema,
default}}`, and [Pipelines](../reference/pipelines.md) shows the same with the
options each one sets. The resolved document of a run records every
parameter's value under `parameters`, beside each component's options with
the values filled in.

## 5. Offer it in EMPAIA

An `providers.empaia` section turns the pipeline into an EMPAIA app, which
model-service registers when the control plane starts:

```yaml
providers:
  empaia:
    name: Prostate cancer heatmap
    name_short: ProstHM
    description: Classifies prostate tissue and shows the scores as a heatmap over the slide.
    modes:
      standalone: {parameters: [stride_fraction]}
      preprocessing:
        triggers:
          - {tissue: PROSTATE, stain: H_AND_E}
    outputs:
      heatmap: {type: continuous_pixelmap}
```

Each output's `type` picks the publisher that carries it to EMPAIA.
`parameters` name pipeline parameters a pathologist may change in a standalone
job. The value of a parameter is the file's default, then the app's
configuration in EMPAIA (names the pipeline doesn't declare are logged and
ignored), then the job's form field.
The loader checks what EMPAIA would refuse later. A continuous pixelmap needs
one score channel, preprocessing can't start a pipeline that requires a
region of interest, and the app name has at most 30 characters.
A region input is `rectangle` by default; `{type: collection, items: polygon}`
lets users draw several polygons (or `rectangle`, `circle`), as in
`tumor-purity.yaml`. `viewer:` holds the case browser's display settings
(labels, shaders, a parameter's `step` and `unit`); a parameter's default and
bounds come from the parameter. `prostate-heatmap.yaml` shows them, and
[EMPAIA integration](../architecture/empaia.md) explains how jobs flow.
