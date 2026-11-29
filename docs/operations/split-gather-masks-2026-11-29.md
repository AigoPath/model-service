# Split, map and gather pipelines and mask steps, 2026-11-29

Local validation of the pipeline rewrite on branch `unit-platform`. **The live
check has not been done.** Nothing here ran on the test cluster, so none of it
shows that the redesign works against real models, real slides or EMPAIA.

What changed, in brief (the designs are in the guides and
[core.md](../architecture/core.md)):

- A pipeline file is `summary`, `parameters`, `steps`, `output` and
  `providers`. Steps split, map and gather one value; the last step gives one
  item, which is written as the pipeline's one output. `source`, `sinks`,
  `PerRun` options and model granularity are gone.
- A model declares `input` and `output` as type, dtype, shape and resolution,
  and names no other model. Every model digest changed.
- Masks are steps (`tissue_otsu`, `mask_input`, `roi`, `score_threshold`)
  that narrow the item's validity band. `tiles` gates on the band. There is no
  `skip_background` switch.
- The tumor-purity pipeline and the `region_fraction` output were removed
  after review: per-region measurement is [future
  work](../architecture/future-work.md).

## Local results

`uv run pytest`: 921 passed, 8 skipped (the live tests and conformance skips), in 63 s on the
developer machine, including the other pipeline end-to-end tests added the same day.
`uv run mypy src` and `uv run ruff check` are clean.

- **Golden outputs exact.** `tests/pipeline_runner/test_golden_outputs.py`
  runs every catalog pipeline (episeg-heatmap,
  prostate-heatmap with and without a region, prov-gigapath-embeddings,
  virchow2-embeddings with and without a region) on a fake pyramidal slide with
  fake models and compares each output file with the fixtures recorded before
  the rewrite (commit `f37daf4`), array by array and exactly. The fixtures were
  not regenerated at any phase, and the pipelines run with the explicit
  `tissue_otsu` step.
- **New shapes**, with fake models whose outputs can be checked exactly:
  `tiles`, an identity model and `stitch` reproduce the source at its
  resolution (stride below 1, partial edge tiles, skipped background, a
  non-integer downsample), the same over a stitched map; mask-then-tile; a
  cascade over a stitched map; `stack` into a slide model; `read_level` into a
  whole-slide model; a mask and drawn regions against an analytic fixture.
- **Runner:** the output commits whole or not at all, cancellation, progress across stages
  and unchanged for one-stage pipelines, temp files deleted after each stage
  and on failure.
- **Raw route:** replies are byte for byte what they were before the host
  refactor (fixtures under `tests/fixtures/raw_replies/`).

## EMPAIA application definition

The prostate app's EAD is unchanged. `tests/providers/test_empaia_apps.py`
compares the generated EAD with the recording of the app as the test
marketplace listed it (`tests/providers/fixtures/prostate-heatmap-app-before.json`,
apart from the namespace, which the move to pipeline-built apps changed), in the base catalog
and in the `rationai-test` environment. A second test pins that the EAD
declares one configuration key, the viewer's `aigopath_viewer`, lists no
pipeline parameter among its inputs, and keeps the modes' inputs and outputs.
The app ID and portal app ID derived from the namespace are the ones
`tools/request_preprocessing.py` names, so it needs no re-registration.

**Do app configuration keys have to be declared in the EAD?** Not by anything
vendored in this repo:

- The vendored EAD v3 schema allows a `configuration.global` and
  `configuration.customer` section of typed keys, and nothing says a value can
  only be set for a declared key.
- The marketplace models in the vendored SDK (`PostAppConfiguration` and
  `AppConfiguration`) take any string key with a string, boolean, integer or
  float value, whatever the EAD declares.
- The adapter reads the job's whole merged configuration and takes the keys
  that name pipeline parameters.

So no EAD entry per parameter was added, which also keeps the prostate app as
it was for pathologists (story 50). What stays unchecked: whether the live
marketplace and App Service accept and return an app configuration key the EAD
does not declare. The live check below includes it. If they refuse, the fix
is to declare one `configuration.global` entry per parameter in
`generate_ead` and re-register the app.

## Live check, still pending

Required before the work counts as done, on the test cluster with images built
from this branch (the cluster runs `unit-645e1e3`, older than the branch):

1. The golden-reference tests (`pytest -m live tests/live`) for
   `prostate-classifier-1` and `prostate-heatmap`, `virchow2` and
   `virchow2-embeddings`, `prov-gigapath` and `prov-gigapath-embeddings`. EPISeg
   and the pipelines that call it can't be checked there.
2. One EMPAIA preprocessing job of the prostate app, started with
   `tools/request_preprocessing.py`, that finishes and publishes its heatmap.
3. Set one pipeline parameter (for example `stride_fraction`) as the app's
   global configuration through the marketplace, start a job, and read the
   control plane log: it must not log the key as ignored and the resolved
   document must carry the value.

Deploy it with the [cutover procedure](../architecture/deployment.md#deploying-a-change-of-the-pipeline-document-format):
stop admission or let queued and running executions finish first, because
executions admitted under the old document format and digests are refused. The
database schema is unchanged. Every model digest changed, so each TensorRT
engine rebuilds once.

Also unmeasured: the local disk a large slide's stitched EPISeg map needs in
the CPU worker's `TMPDIR` (a 32 GiB `emptyDir` on `rationai-test`; see [local
disk for stitched maps](../architecture/deployment.md#local-disk-for-stitched-maps)).
