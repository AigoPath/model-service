# Model execution

This context names the work model-service runs and how callers track it,
independently of the system that supplies the data.

## Processes

**Control plane**:
The model-service process outside Ray that manages work: it serves the
catalog, admits and resolves runs, keeps scheduled executions in PostgreSQL
and integrates the providers. It never handles tiles, so raw inference skips
it.
_Avoid_: API (for the process), gateway

**Data plane**:
The Ray Serve applications that do the compute: one per model, and the
pipeline runner. Callers reach it directly only for raw inference; pipelines
come through the control plane.
_Avoid_: Execution plane, workers

## Building blocks

**Component**:
A small reusable piece of code that catalog files name by its name. Its kind
decides where it may be used: a **loader** fetches weights, a **runtime** runs
them, a **transform** turns each item into one, a **split** turns one item into
many, a **gather** turns many into one, an **input converter** turns an EMPAIA
input into a run input, and a **publisher** carries the output into EMPAIA.
_Avoid_: Unit, plug-in, module

**Item**:
One member of a value: the slide itself, a tile, or a stitched map. It carries
its data, a key and a **placement**. The key is a tuple of the keys of the
items it came from and its own, so nested splits have one total order; a
tile's is `(*parent, y, x)`, which sorts row by row. A split also describes
the **grid** it cut (level, extent, tile extent, stride, requested resolution)
for the gather that puts the pieces back.
_Avoid_: Row, element

**Placement**:
Where an item sits on a slide: integer coordinates and extent on a real slide
level, that level's downsample, whole size and microns per pixel, and the
resolution of the data in data pixels per level pixel. Level-0 positions are
derived from the integers, never stored as floats.
_Avoid_: Position, coordinates (as a stored pair)

**Split, map, gather**:
The three things a pipeline's chain does to a value. A **split** (`tiles`) turns
one item into many, a **map** (a transform, or a model) turns each item into one and
keeps the count, a **gather** (`stitch`, `stack`) turns many into one. Each
answers for its own count in `link()`, so the chain check asks no one which
kind is which; only the runner's `compile_plan` sorts them, to build its stages.

**Step**:
One entry of a pipeline's `steps:` list, and only that. A **component step**
(`{use: <name>}`) names a split, a transform or a gather; a **model step**
(`{model: <id>}`) calls a model on every item. A model's `pre:` and `post:`
hold transforms, not steps.

**Transform, item transform**:
The component kind that maps items, one in, one out. Most transforms see only
the values as bare arrays (class `Transform`: `resize`, `sigmoid`), follow
whatever count comes before them, and can sit in a model's `pre:`/`post:` as
well as a pipeline's `steps:`. An **item transform** (class `ItemTransform`:
`read_level`, `tissue_otsu`, `score_threshold`) also sees the items'
placements, their band and the run, states one count for what it takes and
gives, and only a pipeline's `steps:` can name it. In code `Transform` derives
from `ItemTransform`, because every transform on arrays can also work on
items, not the other way round.
_Avoid_: Step (for the kind), map step

**Item metadata**:
What items carry beside their data, as typed fields of `Items`: a stitched
map's `scored` mask, the `producer` (the model's ID and summary names) and a
table's `rows` (the grid and each row's tile corner). Where an item sits,
with the level's size and resolution, is its `Placement`. Together they are
how a value is written in its value type's format without the writer knowing
the pipeline. A model step keeps what its items carried and names itself as
the producer.

**Run context**:
The run's own artifacts that any component may read, beside the flowing value:
the slide, opened on first use, and the inputs the caller gave, such as the
regions of interest a user drew. A component declares the inputs it reads with
`inputs()`.

**Output**:
The one named result of a pipeline: the final value, one item, written in its
value type's data format. A pipeline's `output:` key gives the name, and the
last step gives the value, so a pipeline ends with a gather (`stitch`, `stack`)
or a model that gives one item for the whole slide. The file is written whole or
not at all. Callers still see it as a map with one entry, `{name: file}`.
_Avoid_: Sink, writer, output builder

**Data format**:
A named, versioned file shape that outputs write and readers open, identified by
a media type with a version. Readers refuse a version they don't know.
_Avoid_: Output type, schema (for the file layout)

**Catalog**:
The model and pipeline files of one deployment, checked together, with
the environment's patches applied.
_Avoid_: Model catalog, config

**Environment patch**:
A catalog file holding only what differs on one cluster, merged over the
base file of the same name.
_Avoid_: Override file, copy

## Work

**Model**:
One trained model deployed behind the generic host, assembled from a loader,
a runtime and optional transforms, and declaring what it takes and returns (value
type, dtype, shape and resolution): a file in `catalog/models/`, whose name is
its model ID. It names no other model, so it fits after any step that gives
the value it takes. Its trained parameters are its weights.
_Avoid_: Served model, model deployment, inference implementation, model class

**Model output**:
What a model declares it returns per tile: scores (a score map of
some channels) or an embedding (one vector per summary). It replaces the
inference contract.
_Avoid_: Inference contract, model type

**Model digest**:
A fingerprint of everything that decides what a model computes. A run
whose model's digest differs from the one it was admitted with fails rather
than produce results from another model.

**Model inference**:
A call to one model with one model-ready tile that returns its output.
It does not orchestrate whole-slide processing.
_Avoid_: Model operation, low-level model call

**Pipeline**:
One slide-in, results-out job described in one catalog file: a list of steps
that split, map and gather one value, and the `output:` it ends in. A file in `catalog/pipelines/`, whose name is its public ID. Steps may
call models.
_Avoid_: Analysis, builder, workflow, scenario

**Value**:
The one thing flowing down a pipeline's chain: the first step takes the slide
as one item, each step takes the value and gives the next, and the last is the
pipeline's output. Every component declares the value it takes and gives: a value type, a
dtype, a shape, a count and optionally a resolution. A model's chain (input,
`pre:`, weights, `post:`, output) is checked the same way.
_Avoid_: Column, field (for the value itself)

**Value type**:
The kind of data a value is, named in `Value.type`: `slide`, `image`,
`scores`, `embedding`, `table` or `value`. A
module in `src/model_service/value_types/` declares each, with the data
format and raw-route encoding that go with it. A transform that names no type takes any and gives the type it
took.
_Avoid_: Kind (a component's kind is another thing), data type

**Count**:
Whether a value is one item (`one`) or a set of them (`many`). A split takes
one and gives many, a gather takes many and gives one, a transform on arrays
takes whichever count it follows and gives it back, and an item transform takes
and gives the one count it states; a value of the wrong count is an ordinary
mismatch in the chain check.

**Parameter**:
A value a pipeline file declares that callers may change for one run, with
a default, such as the stride between tiles. An option binds to it with
`{parameter: <name>}`, and one parameter can set options of several
components; its type, bounds and description come from those options. A
caller sets them in `parameters`, and EMPAIA offers them as standalone
parameters or app configuration. A component author does not choose which
options are parameters; the pipeline author does.
_Avoid_: Setting, per-run option, builder configuration

**Provider settings**:
How a pipeline is offered beyond the public API, under its file's
`providers:` key. A pipeline with `providers.empaia` is one EMPAIA app; the
standalone provider needs no settings and is always available.
_Avoid_: Exposure, registration, publishing (for the app itself)

**Run**:
One request to execute a pipeline with concrete inputs, parameter values and an
output path. It executes the pipeline as it was resolved when the run was
admitted.
_Avoid_: Job, inside model-service

**Result**:
The named outputs of a run. Each output is an inline value or a shared
artifact.
_Avoid_: Builder result

**Shared artifact**:
A result reference to a completed file on shared storage, distinct from an
inline string value.
_Avoid_: Bare output path

## Runs and executions

**Synchronous run**:
A run for which the caller keeps the request open and receives the result
directly. It has no durable execution record.
_Avoid_: Real-time request, direct request

**Schedule request**:
A request to create or retrieve a scheduled execution. Repeating an equivalent
request refers to the same scheduled execution.
_Avoid_: Batch request, job submission

**Submission identity**:
The provider-scoped identity used to recognize repeated schedule requests.
Standalone schedule requests name it with the `Idempotency-Key` header, a UUID;
EMPAIA schedule requests use the EMPAIA job identity.

**Scheduled execution**:
The durable model-service lifecycle created by one schedule request, including
any repeated processing attempts and provider finish.
_Avoid_: Batch job, model-service job

**Processing attempt**:
One try to produce the result of a scheduled execution. A scheduled execution
may have several processing attempts but only one accepted result.
_Avoid_: Job attempt

**Execution status**:
The public state of a scheduled execution: `queued`, `running`, `succeeded`,
`failed`, or `cancelled`.
_Avoid_: Job status, phase

**Execution deadline**:
The latest time by which a scheduled execution may complete processing and
required provider finish.
_Avoid_: Model timeout, token timeout

**Provider finish**:
Provider-specific work after processing has a durable result, failure, or
cancellation. It delivers a successful result or reports the terminal state.
_Avoid_: Provider delivery, generic publication

**Execution scheduler**:
The part of model-service that owns schedule requests and advances scheduled
executions through processing and provider finish.
_Avoid_: Demand controller, control plane (the scheduler is one part of it), job scheduler

**Model capacity**:
How many scheduled runs may use one model at once. A run is claimed
only when every model it calls has room; a pipeline without models
has capacity of its own.

**Synchronous headroom**:
The best-effort share of model capacity left available to synchronous runs
while scheduled executions run.

## Provider integration

**Provider**:
The integration context that supplies a run's inputs and consumes its result
or terminal state. The current providers are standalone shared storage and
EMPAIA.

**Provider adapter**:
The translation between provider-specific scheduling and finish behavior and
the common scheduled-execution model.

**Standalone provider**:
The provider used by RationAI SDK callers that exchange inputs and artifacts
through shared storage without an external job lifecycle.
_Avoid_: Direct provider, filesystem mode
Not EMPAIA's standalone mode, a job a user starts by hand, whose standalone
parameters are the pipeline parameters the user fills in per job.

**EMPAIA provider**:
The provider that relates a scheduled execution to an EMPAIA job and its input
and publication conventions.

**EMPAIA app**:
What EMPAIA lists and starts jobs of. Each pipeline offered through EMPAIA is one
app.
_Avoid_: App, when meaning a Ray Serve application

**EMPAIA job**:
The external unit of work owned by EMPAIA and JES. One EMPAIA job refers to one
model-service scheduled execution.
_Avoid_: Execution, model-service job

**EMPAIA job context**:
The identity, authorization, and resolved provider values that relate one
scheduled execution to its EMPAIA job.
_Avoid_: EMPAIA execution context

**EMPAIA credential deadline**:
The expiry of the original EMPAIA job credential, which bounds the related
scheduled execution.

**EMPAIA publication**:
The successful EMPAIA provider finish that uploads the result and finalizes
the EMPAIA job.

**EMPAIA application definition (EAD)**:
The EMPAIA declaration of one app, generated from the pipeline's EMPAIA
provider settings and the fragments its converters and publishers contribute.
_Avoid_: EAD configuration, model configuration

**Input access**:
The provider-neutral view through which a run reads its named inputs.
Provider transport details do not change the pipeline.

**Shared-storage path**:
A path that both a standalone caller and the pipeline runner resolve to the
same file on shared storage.
_Avoid_: Local path

## Slides

**Model target MPP**:
The physical pixel resolution a model expects, from its training data.
Pipelines read the slide level closest to it.

**Region of interest**:
One or more named areas limiting a pipeline to part of a slide, sent as a
[`regions`](reference/formats.md#regions) file: GeoJSON polygons in level-0
pixels, each with an ID. A pipeline's `roi` item transform requires or accepts it, and
narrows the validity band to it. Measuring one number per ID is future work
([Future work](architecture/future-work.md)).
_Avoid_: ROI mask

**Tissue mask**:
A mask separating tissue from background, so a pipeline can skip empty
glass. The `tissue_otsu` item transform computes one with multi-Otsu on the slide's
coarse level until QC publishes one; `mask_input` takes one the caller gives.
It narrows the validity band like any other gate.
_Avoid_: Coverage mask

**Validity band**:
The places where an item's value means anything: a list of yes/no rasters,
each with its placement on a slide level, and optionally regions in level-0
pixels. A spot is valid only where every raster and the regions say yes. A
step can only narrow the band (logical AND); nothing widens it. Every item
carries one, everywhere valid by default. It answers whether a tile window
passes (more than a minimum share of each raster's window valid, any overlap
with the regions) and which pixels of a map are valid, asking each layer at its
own scale and never resampling one into another. A split gives every tile its
parent's band, a map and a model keep it, and a gather's one item keeps the
band of the item that was cut. `tiles` cuts only where the band says yes. The `scored` mask of a
stitched map is the same idea at tile coverage.

**Gate**:
Anything that limits where later work runs: a tissue mask, a drawn region of
interest, a segmentation model's thresholded map. A gate is an ordinary item transform
that narrows the validity band (`tissue_otsu`, `mask_input`, `roi`,
`score_threshold`), written in the pipeline file before the `tiles` it limits.

## Quality control

**QC (quality control)**:
RationAI's quality-control service: a Ray Serve application that runs QC checks
on a whole-slide image read from a path and writes their masks next to it.
_Avoid_: Preprocessing, when meaning QC

**QC check**:
One detector of the QC service: residual artifacts, folding or blur, optionally
after white-balance correction.

**Artifact mask**:
A downsampled QC output marking where a QC check found artifacts; any non-zero
value means an artifact. The residual check's "coverage mask" is one.
_Avoid_: Coverage mask, when meaning tissue; tissue mask

## Named clients and JES

**RationAI SDK**:
The public client library for models, pipelines and executions in
model-service, with readers for every data format.
_Avoid_: SDK, when the intended library is ambiguous

**EMPAIA client**:
The SDK's `rationai.empaia.Client`, used inside the EMPAIA provider
integration to access job inputs and publish outcomes.
_Avoid_: EMPAIA SDK

**Execution backend**:
A JES integration that can run a class of registered EMPAIA applications, such
as a container runtime or model-service.
_Avoid_: Job executor

**Backend capability check**:
A side-effect-free decision by an execution backend about whether it supports
a registered EMPAIA application.
