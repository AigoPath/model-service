# Capacity waits on rationai-test, 2026-12-02

This deploy shipped the queue-side capacity wait: commits `06dc42ce` and `dd5003cb`, images `unit-dd5003cb`. Dispatch first asks the runner `GET /pipelines/ready`, and the runner bounds each model's `describe()` by 60 s. A runner or model with no replica answering in time sends the job back to the queue without spending an attempt.

## Local results

`uv run pytest` gave 788 passed and 8 skipped at `dd5003cb`, and again at the commit that sets the image tags.

## Live results (rationai-infra-test-ns, release `model-service`)

**Deploy**
- Revision 29, images `unit-dd5003cb`. The executions queue was empty beforehand.
- The server dry-run diff showed only:
  - the image tags;
  - `PROCESSING_ATTEMPTS` back to the default 3, `PROVIDER_FINISH_ATTEMPTS` 8, `MAXIMUM_BACKOFF_SECONDS` 120;
  - `EMPAIA_SLIDE_ROOT=/data/Projects` (from `48e9bd8e`);
  - the runner's `downscale_delay_s` 300.
- No Secret changed. The RayService moved to a new cluster, `model-service-gdtlg`, with all four applications `RUNNING`.

**Waiting for a GPU: job `61477ab7-5097-49ad-aa82-1c1d2ef5fefe`**

An MDS preprocessing request on slide `7a072fd9-0967-4c0a-a8fc-b57aaf408321` started the prostate job at 14:44. The runner and every model were at zero replicas.

| Time (UTC) | What happened |
|---|---|
| 14:45 | First rejection: `pipeline runner not ready: ReadTimeout`. The CPU worker pod was still starting; it ran at 14:46. |
| 14:46 to 15:51 | The GPU worker pod stayed `Pending` ("0/51 nodes are available: 13 cannot allocate all claims"). At 15:46 Ray replaced it with a new pod, which also stayed `Pending`. |
| 14:47 to 15:51 | 24 more rejections, each logged as `model prostate-classifier-1 has no replica ready; requeueing` by the runner and `execution requeued` by the control plane. Each cycle was a check of at most 60 s, then a backoff of up to 120 s in `queued`, with `processing_attempts` back at 0. |

The wait cost no attempt and held no slot between checks. It is bounded by the job's 6 h deadline.

**Capacity appears: revisions 30 and 31**

No GPU slice was free, so revision 30 applied a temporary patch moving prostate to the CPU worker (`gpus: 0`, `tensorrt: false`, `batching.max_size: 32`), as on 2026-12-01. The patch was never committed; revision 31 reverted it.

- **Job `1e850f33-7225-4444-8a87-ff2795a26879`**, started after the patch, ran at once and succeeded at 15:58 with 1 attempt and 0 rejections. The control plane logged `Pixelmap storage completed: … id=88935f7e-3dde-467b-a06a-faf608cf171b levels=6:12,7:4,8:2 total_tiles=18 mode=direct_hdf5`.
- **The waiting job `61477ab7`** was admitted with the GPU declaration. The patch changed the model's digest (`batching.max_size`, `runtime`), so when a replica answered, the run failed `model_contract_mismatch` three times and the job ended `failed` at 15:52, reported to EMPAIA (`finish_attempts` 1). That is the intended outcome when the catalog changes under a waiting job.

**One job that waited and then ran: `848ccd30`**

The EMPAIA test instance started prostate job `848ccd30…` at 16:53 on its own (not from this session). It ran against the committed GPU declaration (revision 31):

- It was requeued 102 times over five hours while the GPU worker stayed `Pending`, with `processing_attempts` back at 0 after each check.
- A GPU slice came free before its 22:53 deadline; the job succeeded at 21:53 with 1 attempt.
- Its result records `execution_providers: [TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider]`, so the GPU path with TensorRT ran on the new `(N, 1)` contract.

Revision 32 (images `unit-e4c80c35`, the last review's fixes) deployed after it finished; the diff was the image tags only, and all four applications came back `RUNNING`.

## Not checked live

- A replica lost mid-run, and models that can't share the GPU slice.

## Revisions 33 and 34, 2026-12-02 at 23:28 UTC

Images `unit-cc1df08c` (run failures answer 5xx). A GPU slice was free this time.

- **Refusal:** a scheduled `prostate-heatmap` whose `output_path` was its input slide answered 422 `invalid_request` at admission.
- **EMPAIA job `6c0475bd`** (MDS preprocessing on slide `7a072fd9…`): one requeue while the prostate replica started, then it succeeded at 23:30 with 1 attempt.
- **Standalone job `c0f3f880`** (`prostate-heatmap` on golden slide `67df0411…`): the run succeeded on the GPU with TensorRT, but the execution failed `output_unavailable` because the control plane couldn't create `runs/2026-12-03/` on the shared claim. Since `a13afe3e` the direct-write control plane runs as UID 1000 without `fsGroup`, so it had lost group 1000, and the shared output folders are group-1000 writable (`runs/` is `10001:1000 rwxrwsr-x`).
- **Fix, revision 34 (`8b0e7ba0`):** `supplementalGroups: [1000]` on the direct-write control plane. The pod now has `groups=10001,1000`. The EMPAIA claim's ownership snapshot (2708 paths outside `.services/`) was identical before and after the upgrade.
- **Standalone job `6c58897b`**, same request: one requeue, then it succeeded at 23:41. Its output `runs/2026-12-03/prostate-heatmap/67df0411.npz` equals the golden reference `refs/runs/prostate-heatmap/67df0411….npz` exactly (same grid, cell size 256, same scored cells, max difference 0.0), and the attempts folder was left empty.
