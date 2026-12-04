# Final round on rationai-test, 2026-12-04

Live checks after the last review round: the `Transform`/`ItemTransform` rename, `Items.scored` replaced by NaN coverage, load-time `check` on chained components, `stack`'s truthful declaration, drawn shapes naming their models, the `Work` objects for scheduler work kinds (C6), run failures answering 5xx, and the shared-storage provider rename. Revisions 39 (images `unit-569959d9`), 40 (`unit-97392d79`) and 41 (`unit-0118c3a8`).

## Local results

`uv run pytest` gave 801 passed and 8 skipped at `0118c3a8`; `uv run mypy .` and `ruff check` are clean. The C6 equivalence walk (scratch tooling, not in the repo) gives byte-identical edge dumps before and after the `Work` refactor: 194,025 states, 2,272,324 edges, the retry clamp exercised on 747 retries.

## Pre-deploy checks (read-only, revision 38 database)

Rows in states the `Work` objects treat differently from the old code: 0 of 63. Rows with a lease token but no work: 0.

## Revision 39 (`unit-569959d9`), `maxConcurrentExecutions: 2`

| Check | Result |
|---|---|
| `/run`, cold cluster | 429 `pipeline_runner_backpressure` after 60 s |
| `/run`, missing slide | 422 `invalid_request` |
| `/run`, deadline 3 s ahead | 504 `run_deadline_exceeded` in 2 s; no output, empty `.attempts/` |
| RationAI SDK `tests.integration.test_pipelines` | 1 passed (38 s) |
| `pytest -m live tests/live`, unattended, with the 429 retry | 7 passed in 27 min |
| EMPAIA preprocessing on `7a072fd9…` | succeeded after 4 free requeues for the slice; `mode=direct_hdf5`, 18 tiles, 0.32 s |
| Control plane force-deleted 45 s into a `prov-gigapath-embeddings` run | lease expired 01:07:48, attempt 2 claimed 01:08:01, succeeded 01:11:09; output equals the reference |

## Revisions 40 and 41: shared-storage provider and a fresh database

The provider rename stores `shared_storage` in `executions.provider`, so the database was dropped and recreated (`DROP DATABASE … WITH (FORCE)`, `CREATE DATABASE`) with the control plane at zero.

**Bug found: migrations failed on a fresh database.** Revision 40's control plane crash-looped on `relation "executions" already exists`. Since `a13afe3e` the chart runs the control plane as UID 1000, which has no entry in the image's `/etc/passwd`. Yoyo logs each migration with `getpass.getuser()`, which raised `KeyError` after the migration's tables existed and before it was recorded, so every restart found the table. Existing databases never ran into it: their migrations were already applied. Reproduced with the deployed image as UID 1000 without a passwd entry; fixed in `0118c3a8` by `ENV USER=control-plane` in the control-plane image (getpass reads it before `/etc/passwd`), verified the same way, then deployed as revision 41 on a recreated database. Both migrations are recorded and the control plane rolled out.

**Batch on revision 41:** six scheduled runs, the three pipelines on both golden slides, all `shared_storage`, all succeeded with one attempt (4 to 7 free requeues while the models took turns on the slice):

| Pipeline | Slide | Run | Tissue tiles | Model call (mean) | Against the reference |
|---|---|---|---|---|---|
| prostate-heatmap | 97b654fd | 43 s | 1463 | 231 ms | match |
| prostate-heatmap | 67df0411 | 44 s | 1883 | 252 ms | match |
| virchow2-embeddings | 97b654fd | 78 s | 1311 | 393 ms | match |
| virchow2-embeddings | 67df0411 | 80 s | 1687 | 356 ms | match |
| prov-gigapath-embeddings | 97b654fd | 269 s | 1080 | 2438 ms | one row at cosine 0.996 |
| prov-gigapath-embeddings | 67df0411 | 283 s | 1358 | 1914 ms | match |

The outlying prov-gigapath row is a blank-glass tile (mean 254.8 of 255, standard deviation 0.5) at `(49152, 17920)`; every other row is within cosine 0.9997 and the median is 1.0. Near-blank tiles amplify GPU noise in the ViT (see `tests/live/golden.py`), more so when two runs of the model share batches. Not a regression, but the live test's floor (0.9995) is tight for blank tiles under concurrency. prov-gigapath ran slower than on 12-03 (144 to 199 s then) with both encoders and both of its runs sharing the half slice.

**EMPAIA job on revision 41:** `387337a9…` succeeded in 31 s with one attempt; `Pixelmap storage completed … mode=direct_hdf5 total_tiles=18 … total_s=0.267`.

## Not checked live

- Stopping a job from EMPAIA (JES `DELETE`) and an EMPAIA standalone job with a drawn region: they need the owner at the case browser.
- The deployed JES is not built from the JES merge request's commit.
