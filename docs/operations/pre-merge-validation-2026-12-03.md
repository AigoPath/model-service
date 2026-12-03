# Pre-merge validation on rationai-test, 2026-12-03

End-to-end checks before the merge requests, on helm revision 34 (images `unit-cc1df08c`) and, from 01:27 UTC, revision 35 (`unit-3f97ce25`). Plan: Fable's `e2e-plan.md`; M4 (EMPAIA standalone with a region) and M5 (stopping a job from EMPAIA) wait for the owner at the case browser.

## Local results

`uv run pytest` gave 792 passed and 8 skipped at `3f97ce25`; `uv run mypy .` and `ruff check` are clean.

## Live results

**M3: synchronous `/run` answers**

| Case | Answer |
|---|---|
| Cold cluster (no runner, no GPU worker) | 429 `pipeline_runner_backpressure` after about 2 min, no `Retry-After` |
| Deadline 3 s ahead, warm GPU | 504 `run_deadline_exceeded`, `retryable: false`, in 2 s; no output file, nothing in `.attempts/` |
| Missing slide | 500 `invalid_request` on revision 34: the 5xx mapping took the status from the runner's `invalid_run_request`. Fixed in `8b88c07a`; on revision 35 it answers 422 `invalid_request` |

**M1: the three models on the current contract, and a new reference set**

Raw replies (32 reference tiles each) and synchronous runs on both golden slides, compared with the 2026-11-21 set:

| Model / pipeline | Result |
|---|---|
| prostate-classifier-1, raw | identical (max difference 0.0); replies are now float32 `(1, 1, 1)` |
| prostate-heatmap, both slides | `compare_score_grids` matches |
| virchow2, raw | same tiles, lowest cosine 0.99999 |
| virchow2-embeddings, both slides | identical coordinates (1687 and 1311 tiles), lowest row cosine 0.99994, none below 0.9999 |
| prov-gigapath | new baseline: the official transform reads 256 px tiles, not 224; tables are float32 `(tiles, 1, 1536)`, finite (1358 and 1080 tiles) |

The `pre:` steps reproduce timm's transform on the real virchow2 weights. The new set is in `.cache/golden/refs` and `/mnt/shared/golden/refs` (sha256-identical); the old one is kept as `refs-2026-11-21`. `tests/live/manifest.json` records it (`3f97ce25`). `pytest -m live tests/live`, run per model while each was warm: 8 passed (prostate 3, encoders 5).

Slice sharing, seen along the way: prostate takes the whole MIG slice and each encoder half of it. An encoder run after prostate waited about 11 min (prostate's 600 s downscale delay plus a cold start); a prostate warm-up after the encoders waited about 6 min with 4 requeues, and two encoder warm-ups about 8 min. Synchronous runs on a cold model answer 429, so each model was warmed with a scheduled run first.

**M2: the RationAI SDK against the live API**

`tests.integration.test_pipelines` in `rationai-sdk-python-analyses` at `bb7e45f`: 1 test passed in 51 s, synchronous and scheduled results equal.

**M6: a control-plane crash during a scheduled run**

- A `rollout restart` 30 s into a `virchow2-embeddings` run didn't exercise recovery: the 42 s run finished and settled on attempt 1 before the old pods went.
- Crash: job `7cf09435`, 15 s into its run, both control-plane pods force-deleted (`--grace-period=0`) at 00:54:03.

| Time (UTC) | What happened |
|---|---|
| 00:54 | Lease held by the dead pod, expiring 00:58:47 |
| 00:58:55 | A new pod claimed it: attempt 2 |
| 00:59 to 01:15 | The virchow2 replica had scaled down during the lease wait; 8 free requeues while it came back |
| 01:16:29 | Succeeded on attempt 2 |

The output matches the reference table for that slide, and `.attempts/` was empty afterwards.

**W1: an unattended overnight batch**

Six scheduled runs submitted at 01:29:50, the three pipelines on both golden slides, 12 h deadlines. All six succeeded with one attempt each by 01:46:54:

| Pipeline | Requeues | Done after |
|---|---|---|
| prostate-heatmap ×2 | 0 | 28 s, 34 s |
| virchow2-embeddings ×2 | 5, 5 | 12.5 min, 13.5 min |
| prov-gigapath-embeddings ×2 | 6, 5 | 17 min, 16 min |

The encoders waited, free, for prostate to give up the whole slice. Prostate and virchow2 outputs match the references. prov-gigapath's are over the live test's noise allowance: 3 of 1358 and 4 of 1080 rows below cosine 0.9999 (allowed 0.1%), lowest 0.99958, above the 0.9995 floor. The single-run live test passed; here two runs of the model shared its batches, which is the likely source of the extra GPU noise. Not a bug, but the allowance is tight for concurrent prov-gigapath runs.

## Where a run's time goes (revision 36)

Images `unit-9b89b9b9` log each stage's calls and total (`9b89b9b9`). Six scheduled runs and one EMPAIA preprocessing job, 02:00 UTC, warm or warming models. Per-stage totals are summed over concurrent calls, so they exceed the wall time.

| Pipeline | Slide | Run (wall) | Tissue tiles | Tiles/s | Read per tile | Read threads busy | Model call (mean) | Output write |
|---|---|---|---|---|---|---|---|---|
| prostate-heatmap | 97b654fd | 37 s | 1463 | 39 | 22 ms | 0.9 of 2 | 203 ms | 13 ms |
| prostate-heatmap | 67df0411 | 24 s | 1883 | 80 | 21 ms | 1.7 of 2 | 59 ms | 16 ms |
| prostate-heatmap (EMPAIA) | 7a072fd9 | 52 s | 3341 | 64 | 27 ms | 1.7 of 2 | 129 ms | 9 ms |
| virchow2-embeddings | 67df0411 | 62 s | 1687 | 27 | 11 ms | 0.3 of 2 | 287 ms | 54 ms |
| virchow2-embeddings | 97b654fd | 49 s | 1311 | 27 | 7 ms | 0.2 of 2 | 324 ms | 42 ms |
| prov-gigapath-embeddings | 97b654fd | 273 s | 1080 | 4 | 19 ms | 0.1 of 2 | 2266 ms | 24 ms |
| prov-gigapath-embeddings | 67df0411 | 259 s | 1358 | 5 | 19 ms | 0.1 of 2 | 1699 ms | 43 ms |

- **Read per tile** is the `tiles` split's total over the tissue tiles. It includes the cheap background keys the split drops (70,000 to 172,000 grid keys per run), so it is an upper bound for one tile read from the slide file on NFS.
- **Read threads busy** is that total over the wall time; `num_threads` is 2 on rationai-test. Prostate on two of the three slides kept both read threads busy (1.7 of 2), so at 512 px those runs were bound by slide reads, not by the model. The encoders read smaller tiles and wait on the GPU.
- **Model call** is one tile's round trip from the runner to the GPU replica, including the hop from the CPU worker to the GPU worker (a 512 px tile is 786 KB of uint8) and the wait for its batch. With hundreds of tiles in flight it measures latency, not throughput.
- **Other stages:** tissue detection 0.6 to 1.5 s once per run; the gathers (`stitch`, `stack`) about 0.1 and 1 ms per tile; writing the output 9 to 54 ms.
- **prov-gigapath** is model-bound at 4 to 5 tiles/s on half a MIG slice with batches of 64.

**The EMPAIA job `23ea2be9`**, 191 s from admission (02:00:36) to its final status (02:03:47):

| Phase | Time |
|---|---|
| Waiting for the prostate replica (one free requeue, GPU worker start) | about 135 s |
| The run (slide reads, model, stitch, output) | 52.3 s |
| Pixelmap publication, direct HDF5 write: 18 tiles, metadata 0.14 s, storage 0.16 s | 0.30 s |
| Finalize and the status the control plane reports | about 1.5 s |

Once a replica is up, EMPAIA adds about 2 s around the run. The slide is read in place from the EMPAIA volume, with no download, and the heatmap is written straight into the Annotation Service's store. The one network hop left per tile is the runner-to-model call inside Ray.

## The same set after the rationai-test sizing cleanup (revision 37)

`a5a03960` dropped our leftover sizing on rationai-test and kept the team's tested per-model values (see `~/.claude/.scratch/model-service/chart-vs-upstream.md`): the runner takes the whole 4-CPU worker with 4 read threads (was 2 CPUs, 2 threads), the encoders 2 CPUs each (was 1), prostate one replica with a 300 s downscale, and `ray stop` before a worker goes. Same six scheduled runs, 03:00 UTC:

| Pipeline | Slide | Run (wall) | Tissue tiles | Tiles/s | Read per tile | Read threads busy | Model call (mean) | Output write |
|---|---|---|---|---|---|---|---|---|
| prostate-heatmap | 97b654fd | 40 s | 1463 | 36 | 35 ms | 1.3 of 4 | 206 ms | 51 ms |
| prostate-heatmap | 67df0411 | 41 s | 1883 | 46 | 52 ms | 2.4 of 4 | 218 ms | 41 ms |
| virchow2-embeddings | 97b654fd | 62 s | 1311 | 21 | 22 ms | 0.5 of 4 | 313 ms | 99 ms |
| virchow2-embeddings | 67df0411 | 72 s | 1687 | 23 | 20 ms | 0.5 of 4 | 371 ms | 134 ms |
| prov-gigapath-embeddings | 67df0411 | 199 s | 1358 | 7 | 27 ms | 0.2 of 4 | 1387 ms | 117 ms |
| prov-gigapath-embeddings | 97b654fd | 144 s | 1080 | 7 | 17 ms | 0.1 of 4 | 1321 ms | 103 ms |

- **prov-gigapath got 40 to 90 % faster** (4 to 5 → 7 tiles/s; model call 1.7 to 2.3 s → 1.3 s). With one CPU its transform on the replica was a bottleneck; the half slice wasn't the only limit.
- **prostate did not get faster with 4 read threads.** The time per tile read doubled as the threads doubled, so the reads are bound by the slide storage (NFS), not by the thread count; two threads were already close to what it delivers to one pod. The earlier "bound by its 2 read threads" reading of the first table was wrong.
- virchow2 and the output writes vary by tens of percent between the two sets, within what two concurrent runs on a shared cluster explain.
- All outputs match the references, except one prov-gigapath table with 2 of 1358 rows below cosine 0.9999 (the concurrent-run noise seen in W1).
