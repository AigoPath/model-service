# Direct pixelmap write on rationai-test, 2026-12-01

This deploy enabled the EMPAIA SDK's direct pixelmap write for the control plane (chart commit `a13afe3e`). The live job ran with prostate on the CPU worker, because no GPU slice was free.

## Local results

`uv run pytest` gave 777 passed and 8 skipped at `a13afe3e`, and again at `094a8ac9`, which sets the image tags.

## Live results (rationai-infra-test-ns, release `model-service`)

**Deploy**
- Revision 26, images `unit-a13afe3e`, built from `a13afe3e`.
- The executions queue was empty beforehand (cancelled 4, failed 2, succeeded 6).
- The server dry-run diff showed only:
  - the image tags;
  - the control-plane pod changes: no `fsGroup`, `runAsUser` 1000, the `PIXELMAP_DIRECT_WRITE_*` env, the `/mnt/empaia-pixelmaps` subPath mount, and the `empaia-slides` volume source no longer `readOnly`;
  - the catalog ConfigMap and the Ray serve config.
- No Secret changed.
- The control plane rolled out, and the new Ray cluster `model-service-sbjg7` became active with all four applications `RUNNING`.

**Checks after the deploy, in both control-plane pods**

| Check | Result |
|---|---|
| `id` | `uid=1000 gid=10001 groups=10001` |
| `/data/Projects` | mounted `ro` |
| `/mnt/empaia-pixelmaps` | mounted `rw`, `hdf5/` writable |
| Writing under `/data/Projects/empaia` | refused |
| Shared claim ownership (owner, group and mode of every path outside `.services/`, 2700 entries) | identical before and after |

## Live job, prostate on CPU (revisions 27 and 28)

The GPU worker stayed `Pending` for 30 min ("0/51 nodes are available … 20 cannot allocate all claims"). For this test, a temporary rationai-test patch moved `prostate-classifier-1` to the CPU worker: `gpus: 0`, `cpus: 2`, `memory_gib: 4`, `tensorrt: false`, `batching.max_size: 32`. That was revision 27. The patch was reverted afterwards (revision 28). It was never committed.

**Raw route.** 32 reference tiles gave 32 float32 replies of shape `(1, 1, 1)`, so `class_scores` holds the `(N, 1)` contract on real weights. The values match the old GPU references to float16 precision (e.g. 0.37516 against 0.37476).

**EMPAIA job.** An MDS preprocessing request on slide `7a072fd9-0967-4c0a-a8fc-b57aaf408321` started our job `af4e7fb1-a13b-42dd-b101-4d4f39e87738` (app `d3560de0`). It also started the other team's job `cb72bcb6-a6a0-4387-ab5d-af27b66a7fd1` (app `bc636862`), as on every earlier run. Our execution went from running at 14:28 to succeeded at 14:35.

| Check | Result |
|---|---|
| Control-plane log | `Pixelmap storage completed: key=heatmap id=fc675f66-f3c3-400a-ad7e-4eee7951274d levels=6:12,7:4,8:2 total_tiles=18 mode=direct_hdf5 … total_s=0.333` |
| New files on the claim | exactly two: `fc675f66….hdf5` `1000:1002 644`, `fc675f66….lock` `1000:1002 666` |
| Rest of the claim | no other path changed owner or mode, before or after the job |
| Annotation Service | pixelmap metadata lists levels 6–8, float32, tile size 512; tile level 6 (0, 0) answers 200 with 1,048,576 bytes |

**Seen during the job.** The control plane logged one asyncio `ERROR Unclosed connection` to `test-jobs-app-api` after publishing. The SDK leaves a response unreleased; the trimmed SDK fork dropped the commit that released `put_progress`/`put_finalize` responses. It is harmless, but it is a follow-up.

**After the revert.** Revision 28 has both control-plane pods at UID 1000, slides `ro`, pixelmaps `rw`. The prostate Serve application shows `DEPLOYING` while its GPU replica waits for a MIG slice.

## Not checked live

- The GPU path with TensorRT for prostate, on the new contract.
- The heatmap in Workbench. The owner can check it on the slide above.
