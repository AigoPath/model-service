# Provider decoupling and `parameters` rename: validation, 2026-11-29

This covers the split/gather and validity-mask rework, the reduction passes, the provider decoupling (commits `03eb06c3`–`5469dbbe`), and the follow-ups `bdebfb4f`–`4edddc91`:
- standalone parameters became EMPAIA plumbing;
- the registry is passed explicitly to the job-time lookups;
- renames;
- the API field `configuration` became `parameters`, with migration `0002`.

## Local results

- **Tests:** `uv run pytest` gives 760 passed and 8 skipped. `uv run mypy src`, `ruff check` and `ruff format --check` are clean.
- **Invariants:** the resolved-document digests and model digests of every repo pipeline, for the base catalog and rationai-test, were checked before and after each commit and are unchanged. The prostate EAD is byte-identical (fixture test). The only generated-schema changes are the intended ones: `primitive` left the input-type enum, and two schema definitions were renamed `*Entry`.
- **Migration `0002-rename-invocation-parameters`:** run against a throwaway `postgres:16-alpine`, both fresh and from `0001`, with rows holding an object, `null`, and an already-renamed `parameters`. Running it twice is a no-op. Rollback after a failed migration was not tested.
- **SDK** (`rationai-sdk-python-analyses`, branch `analyses`, commits `e598ddd`, `1df83f3`, `225857a`): unittest gives 27 passed and 1 skipped; ruff and mypy are clean.

## Live results (rationai-infra-test-ns, release `model-service`)

**Deploy:** revision 25, images `unit-4edddc91`. The queue was empty beforehand.
- The control plane now starts from `model_service.composition.control_plane:app`.
- The pipeline runner's Ray `import_path` is now `model_service.composition.pipeline_runner:app`.
- The new Ray cluster took over with all four applications `RUNNING`.

**Migration:** applied at control-plane startup. Of the 9 stored executions, none still carry `configuration` and all 9 carry `parameters`.

**No-GPU checks through a port-forward of the control plane:**

| Check | Result |
|---|---|
| `/healthz`, `/readyz`, `/healthz/deployments`, `/healthz/catalog` | 200 each |
| `GET /v1/pipelines` (prostate-heatmap) | `parameters` holds `stride_fraction` and `min_valid_fraction` with schema and default; no `settings` key; one output, `heatmap` |
| Schedule to an unknown pipeline | 404 |
| Schedule without `Idempotency-Key` | 422 |
| Body with `configuration` | 422 |
| Parameter out of bounds (`stride_fraction: 7`) | 422 |
| Schedule / same key and body / same key, other body | 202 / 200 / 409 |
| `GET /v1/executions/{id}` | `parameters` with defaults filled in; no `configuration` |
| Cancel | 200, `cancelled` |
| SDK `pipelines.list()`, `schedule(..., parameters=)`, `executions.cancel()` | all work against the live service |

Every execution scheduled for these checks was cancelled.

## Not checked live

- **Model runs and the live golden references** (`pytest -m live`). The cluster had no allocatable MIG GPU (`0/51 nodes … cannot allocate all claims`); the GPU worker pod stayed `Pending`. An earlier attempt the same day, on images `unit-95f449b4`, failed for the same reason.
- **An EMPAIA job from the case browser** (standalone with a changed form value, preprocessing, cancel), and the marketplace registration and trigger logs. These need the owner.
- **A broken `providers.empaia` reload answering 503.**
