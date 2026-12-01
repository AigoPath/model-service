# Direct pixelmap write on rationai-test, 2026-12-01

This deploy enabled the EMPAIA SDK's direct pixelmap write for the control plane (chart commit `a13afe3e`). The live job did not run: no GPU slice was free.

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

## Not checked live

The prostate check on the raw route never ran, and neither did the EMPAIA job. The GPU worker pod stayed `Pending` for 30 minutes: the scheduler reported "0/51 nodes are available … 20 cannot allocate all claims". The check was stopped and no job was started. So these remain unverified:

- the direct write itself;
- the prostate `class_scores` contract;
- `get_wsi_path` in a live job.

The deployment stays up with direct write enabled. Repeat steps 5 to 7 of the procedure once a `mig-2g.20gb` slice is free.
