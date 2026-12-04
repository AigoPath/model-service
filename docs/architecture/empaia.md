# EMPAIA integration

EMPAIA is a provider: it decides where a pipeline's inputs come from and
where its outputs go. A pipeline becomes one EMPAIA app through its
`providers.empaia` section; models, the pipeline runner and the scheduler
are the same ones the shared-storage provider uses. The key of `providers.empaia.outputs`
is the pipeline's `output:` name, and it picks its publisher by the value type
the output writes.

## One job

```mermaid
sequenceDiagram
  participant WD as EMPAIA Workbench / case browser
  participant JES as Job Execution Service
  participant R as empaia.jobs.routes
  participant A as empaia.jobs.adapter
  participant S as scheduler
  participant N as pipeline runner
  participant AS as EMPAIA App Service

  Note over R,AS: at control-plane start and after each catalog reload that changes the apps, empaia.registration posts one app per offered<br/>pipeline, carrying all its modes, to the marketplace (idempotent),<br/>aligns triggers, and deletes its own apps no pipeline has
  WD->>JES: start job for app (STANDALONE or PREPROCESSING)
  JES->>R: POST /v1/empaia/pipelines/{id} (job token)
  R->>A: identify + prepare
  A->>AS: read configuration, mode, parameters, which inputs exist
  A-->>S: PreparedInvocation (input types, publishers), priority HIGH or NORMAL
  S->>N: run the resolved pipeline document
  N->>AS: inputs through their converters (slide link, drawn shapes as regions), progress
  N-->>S: the output in the job's workspace
  S->>A: finish(outcome)
  A->>AS: prepare the output, commit, finalize or report failure
  AS-->>JES: job state
  JES-->>WD: results visible in the viewer
```

## Code

| Module | Role |
| --- | --- |
| `catalog/pipelines/providers/` | `providers.empaia`: its keys (`fields.py`), its schema (`schema.py`), and picking converters and publishers with the load-time checks in `resolution.py`: EMPAIA's name limit, preprocessing without required inputs, parameters, bound shapes |
| `src/components/providers/empaia/` | Converters (`wsi`, `rectangle`, `polygon`, `circle`, `collection`, `primitive`) and publishers (`primitive`, `continuous_pixelmap`), one per EAD type |
| `registry/empaia.py` | Picks the one converter or publisher that takes a declared EAD type, for the catalog at load time and for the provider from what admission recorded |
| `providers/empaia/provider.py` | The provider: what EMPAIA adds to the control plane and to replicas |
| `providers/empaia/ead/` | `apps.py` merges the components' fragments into each app's EAD v3; `vocabulary.py` holds modes, triggers and viewer settings; `viewer.py` builds the case browser's config (syntax version 2, checked against its vendored `aigopath-viewer.schema.json`) |
| `providers/empaia/registration.py`, `triggers.py` | At startup and after each catalog reload that changes the apps, retried: register the apps, align the preprocessing triggers, delete owned apps no pipeline has (namespace `org.empaia.rationai.…` and image on this JES target) |
| `providers/empaia/jobs/` | The JES-facing routes, payload parsing, the scheduler adapter (`adapter.py`, which also runs the publication loop), input access |
| `providers/empaia/app_service/` | The App Service gateway, one method per SDK call family, over the `rationai.empaia` SDK client |

## Modes and data types

- **STANDALONE:** the user draws a region of interest and fills in the
  parameters; the job gets every input and runs at high priority.
- **PREPROCESSING:** the job gets the required inputs (the slide) only and
  runs at normal priority.
- **Parameters:** `modes.standalone.parameters` lists pipeline parameters
  (declared in the pipeline's `parameters:`) as form fields; the rest stay
  out of the form. A job's value of a parameter is the pipeline's default,
  then the app's configuration (names the pipeline doesn't declare are logged
  and ignored), then, in standalone mode, the job's form field. Preprocessing
  jobs get no form, so they run on the default and the configuration. The
  result is recorded in the resolved document. The EAD declares one
  configuration key, the viewer's `aigopath_viewer`, and no key per
  parameter: the marketplace's configuration models take any key with a
  scalar value, so nothing local requires one. That the live marketplace
  accepts and returns an undeclared key is unchecked (see [the validation
  record](../operations/split-gather-masks-2026-11-29.md)).
- **Types:** inputs `wsi`, primitive parameters, and drawn `rectangle`,
  `polygon` and `circle` shapes or a `collection` of one of them, which all
  reach the pipeline as one [`regions`](../reference/formats.md#regions)
  file; outputs primitives (from the `value` format) and one-channel
  continuous pixelmaps (from a stitched `scores` map, in the `score_grid`
  format). A new EMPAIA type is a new
  converter or publisher in `src/components/providers/empaia/` once the SDK
  can carry it.
- **Not yet publishable:** the SDK's `post_output` takes primitives and
  pixelmaps only, and its pyramid upload makes continuous pixelmaps only. So
  there is no publisher for a collection of floats (one number per drawn
  region), for annotation outputs (polygons), or for a thresholded nominal
  pixelmap. Those wait for the SDK. A pipeline has one output, so an app
  publishes one; measuring per region is in [future
  work](future-work.md).

## SDK use

The App Service calls (configuration, mode, inputs, outputs, finalize, failure,
pixelmap upload) go through `rationai.empaia.Client`. The SDK is a git dependency
(`pyproject.toml`) on a branch on top of its merge request !10 until that is
released. An accepted risk of using it plainly: aiohttp resends a PUT once
when a reused connection drops before any answer, so a finalize or failure
report that landed can come back 409 and be recorded as rejected with a known
outcome. Marketplace registration in
`registration.py` uses its own `httpx` calls rather than the SDK.

The SDK locates the slide: `get_wsi_path` returns the path where the slide
service stores it. The deployment mounts the slide volume at the slide
service's path (`empaia.slideVolume` in the chart), so the `wsi` converter can
link that file into the job's workspace. A slide without a path is refused,
and a failed lookup is retried. Also refused: a slide whose real path, links resolved,
lies outside the mount (`EMPAIA_SLIDE_ROOT`, set from the chart's mount path),
or a MIRAX whose data directory is a link: the job reads its own slide, not
any file the App Service names. The SDK's own region reader (`get_region`) is
deliberately not used: the pipeline runner tiles the linked file itself, and
`get_region` silently falls back to slower HTTP tiles when a direct read fails
or the format has no direct plugin, as for MIRAX.

## Evidence

Dated live runs are in [docs/operations/](../operations/), from the first
mocked JES job (2026-10-21) to self-registration with both modes on the test
instance (2026-11-01).
