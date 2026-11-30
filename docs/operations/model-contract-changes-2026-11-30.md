# Model contract changes, 2026-11-30

Local validation of the model and tiling changes on branch `unit-platform`,
commits `bd06d15e` to `c4bc43ae` and the review fixes after them. **No live
check has been done.** Nothing here ran on the test cluster, so none of it
shows that the changed models give the same results on real weights.

What changed, in brief (the designs are in the guides and
[core.md](../architecture/core.md)):

- `tiles` names `tile_size` and `mpp`; `stride_fraction` is a multiple of
  1/16 that gives a whole-pixel stride, its default included.
- The raw route has one contract for every model: an LZ4 frame of the declared
  input (images channels first) with `x-input-shape`, answered by an LZ4 frame
  of float32 output with `x-output-shape`. Every model output is float32, and
  an array input takes float32 only.
- Every embedding is `(summaries, dim)`, and outputs must have their declared
  shape exactly, with no reshaping.
- `virchow2` declares timm's pretrained transform as `resize`, `center_crop`
  and `normalize` pre steps. `prov-gigapath` takes 256 px tiles and crops the
  centre 224 px. `prostate-classifier-1` maps its graph's output to a
  `(1, 1, 1)` score with `class_scores`. `episeg-1` applies its ONNX Runtime
  session options (one intra-op thread, all graph optimisations, sequential
  execution), which its old class ignored.

Every model's digest changed.

## Local results

`uv run pytest`, run twice: 777 passed, 8 skipped (the live tests and
conformance skips) both times, in about 48 s on the developer machine.
`uv run mypy src` and `uv run ruff check` are clean.

- **Raw route:** the fixtures under `tests/fixtures/raw_replies/` send the
  same tile as the fixtures before `7efbd99a`, transposed to channels first,
  and decode to the same float32 values. Only the reply form differs.
- **virchow2:** with the pinned revision's pretrained config, the pre steps
  match timm's `create_transform` bit for bit on random 224 px tiles. That
  check ran offline; the gated repository could not be fetched, so the config
  values come from the model's published `pretrained_cfg`.
- **Goldens:** prov-gigapath-embeddings was regenerated as an intended change
  (256 px tiles, centre crop 224); the others stand in fake models for whole
  models and did not change for the preprocessing changes.
- **Stride:** an odd `tile_size` with the default `stride_fraction`, and a
  `tile_size` parameter that makes the stride fractional, are refused.

## Pending before deploy

- **Live references:** re-record all of them, raw and runs, for
  prostate-classifier-1, virchow2 and prov-gigapath with the current images,
  using `tests/live/generate_references.py`, then update
  `tests/live/manifest.json`. The live comparison takes exact shapes, dtypes
  and `schema_version` and converts nothing, so the current set (float16 maps,
  JSON scores, schema_version 2 tables) fails it until then.
- **prov-gigapath:** its live raw and run references were recorded with a
  224 px tile cropped to 196 px. They need recording again on the cluster.
- **virchow2:** the live golden check confirms the pre steps against timm's
  own transform on real weights.
- **prostate-classifier-1:** that the real ONNX graph returns `(N, 1)`, which
  `class_scores` takes, is unverified. Check it before deploying.
- **episeg-1:** its exact output shape `(1, 1024, 1024)` is unverified live,
  and so are its scores with the session options applied, which may differ
  slightly from the old class's. Its weights are out of the test cluster's
  reach, so it has no live references. Its digest changed, so its TensorRT
  engine cache rebuilds where it is deployed.
