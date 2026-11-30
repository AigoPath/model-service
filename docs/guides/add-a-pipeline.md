# Add a pipeline

A pipeline is one slide-in, results-out job, written as one YAML file in
`catalog/pipelines/`. One value flows through a list of steps, starting as the
slide: a `tiles` step cuts it into tiles, a `{model: <id>}` step calls a model
on each, and a `stitch` or `stack` step collects the tiles into one map or
table, which is the output: the final value, written as a file of a
[data format](../reference/formats.md). The file name is the pipeline's ID:
`POST /v1/pipelines/<id>/run` runs it.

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
  min_valid_fraction: {default: 0.0}
steps:
  - {use: tissue_otsu}
  - {use: roi}
  - use: tiles
    stride_fraction: {parameter: stride_fraction}
    min_valid_fraction: {parameter: min_valid_fraction}
  - {model: prostate-classifier-1}
  - {use: stitch}
output: heatmap
```

Copy it to `catalog/pipelines/my-heatmap.yaml`, keep the first line, and
change what differs:

- `steps` is a list of component steps (`{use: <name>, …options}`) and model
  steps (`{model: <id>}`); an entry that is neither gets an error naming both
  forms. One value flows down the list: the first step takes the run's slide,
  every step takes what the step before it gives, and the last value is the
  output. A step is a split (one item to many, like `tiles`), a map (each
  item to one, like a model) or a gather (many to one, like `stitch`).
- `tiles` leaves `tile_size` and `mpp` out to take them from the model
  directly after it (its `input.shape` and `input.mpp`), so the geometry can't
  drift from what the model expects. With another step in between, or no model
  after it, write both; a value that contradicts the model right after it is a
  load error. The resolved document records the geometry that was inferred.
  A model after another needs only that the value before it fits what it
  takes: `[tiles, {model: virchow2}, {model: tissue-head}]`.
- Options are written as values (`stride_fraction: 1.0` places tiles side by
  side, 0.5 overlaps them by half) or bound to a parameter. Before a
  `stitch`, a stride that shares too small a divisor with the tile (169 px
  under 512 px tiles) is a load error, since it would stitch a map far finer
  than the scores. Options you
  neither write nor bind keep the component's default. The pipeline's inputs
  are the slide and whatever its components read beside it.
- Where `tiles` cuts is a **gate**, and the file says what makes it. The value
  carries a [validity band](../glossary.md), the places where
  it means anything, which starts as everywhere. Steps before `tiles` narrow
  it and `tiles` cuts only where every one says yes, so a pipeline with no
  such step filters nothing and nothing happens that the file does not say.
  `tissue_otsu` narrows it to the tissue multi-Otsu finds (a slide it cannot
  handle fails with an `InvalidInvocation`; a pipeline that must run on such
  slides leaves the step out). `mask_input` narrows it to a mask the caller
  gives as the input `tissue_mask`: a pyramidal image over the whole slide,
  non-zero meaning keep. `roi` narrows it to the polygons the caller draws, as
  the input `region_of_interest` (a [`regions`](../reference/formats.md#regions)
  GeoJSON file with IDs): `{use: roi, required: true}` makes callers send
  them, plain `roi` accepts them. Steps combine by intersection, so every one
  applies. `tiles` itself reads a share: with `min_valid_fraction` above 0 a
  tile needs more than that share of each mask valid, not just one pixel.
- A segmentation can gate a second model. `[tissue_otsu, tiles, <segmenter>,
  stitch, {use: score_threshold, threshold: 0.5}, tiles, <grader>]` stitches
  the segmenter's map, narrows the slide to where it reached the threshold
  (and kept every earlier narrowing, tissue included), and the second `tiles`
  cuts the slide only there. What a step reads is the flowing value and the
  run's inputs; a step never names an earlier step's output.
- `parameters` is the pipeline's interface: what a caller may change, each
  with its default. Bind an option with `option: {parameter: <name>}`; a
  bound option holds no value of its own. Several options, in one component
  or in two (two `tiles` steps can share a stride or have one each), can share
  a parameter, as long as they take one type. The parameter's JSON Schema,
  bounds and description come from the options bound to it (the tightest
  bounds win), so a parameter that is bound nowhere, a binding to a parameter
  the file doesn't declare, a default a bound option refuses and options of
  different types bound together are load errors. Write a parameter name in
  `snake_case`; callers and EMPAIA use it.
- `output` names the pipeline's one output in `snake_case`, and its value is
  what the last step gives. It must be one item whose value type has a data
  format, so end the steps with a gather or a model that gives one item for
  the whole slide: `stitch` averages each tile's scores into a map over the
  slide, written as a `score_grid`; `stack` writes one feature row per tile
  into an `embedding_table` and needs an encoder, a model with
  `output: {type: embedding}`. A pipeline that ends with many items (a model
  after `tiles`, no gather) or with a value of no format fails to load, and
  the error says to end with a gather such as `stitch` or `stack`. The name is
  a fixed key, not a parameter; it names the file and is the key of the run's
  `outputs`.
- **One pipeline, one output.** A map and the numbers measured on it are two
  questions, and so are an embedding table and the scores of a model that
  classifies it: write two pipelines. What was left out for now is in
  [Future work](../architecture/future-work.md).

[Components](../reference/components.md) lists every step, split and gather
with its options and the value it takes and gives.

## 2. Check it

```sh
uv run pytest tests/catalog
```

The check follows the value from the slide through each step to the
output, with the real shapes of your models, and reports the first step that
takes something else. A `stack` that follows a model giving scores instead of
an embedding, for example:

```text
catalog/pipelines/my-heatmap.yaml:steps[2]: `stack` takes embedding float32[...], but model `m1` at steps[1] gives scores float32[1,1,1] at 32 mpp (model m1). A value embedding float32[...]. Hint: put a model step with `output: {type: embedding, …}` before it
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
execution you can poll and cancel. `parameters` sets parameter values by name for
one run; a name the pipeline doesn't declare is refused. The file loads again
with those values in place of the defaults, so a value runs through every
load-time check and one the options or the chain refuse fails the request
naming the parameter and what the load reported.
`GET /v1/pipelines` lists each pipeline's `parameters` as `{name: {schema,
default}}`, and [Pipelines](../reference/pipelines.md) shows the same with the
options each one sets. The resolved document of a run records every
parameter's value under `parameters`, beside each component's options with
the values filled in.

## 5. Offer it in EMPAIA

A `providers.empaia` section turns the pipeline into an EMPAIA app, which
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

The key under `outputs` is the pipeline's `output:` name, and its `type`
picks the publisher that carries it to EMPAIA.
`parameters` name pipeline parameters a pathologist may change in a standalone
job. The value of a parameter is the file's default, then the app's
configuration in EMPAIA (names the pipeline doesn't declare are logged and
ignored), then the job's form field.
The loader checks what EMPAIA would refuse later. A continuous pixelmap needs
one score channel, preprocessing can't start a pipeline that requires a
region of interest, and the app name has at most 30 characters.
A region input is `rectangle` by default; `{type: collection, items: polygon}`
lets users draw several polygons (or `rectangle`, `circle`) for a `roi` step.
`viewer:` holds the case browser's display settings
(labels, shaders, a parameter's `step` and `unit`); a parameter's default and
bounds come from the parameter. `prostate-heatmap.yaml` shows them, and
[EMPAIA integration](../architecture/empaia.md) explains how jobs flow.
