# EMPAIA registration checks on rationai-test, 2026-12-04

Two live checks of how the marketplace mock and model-service handle app
registration (thesis requirement F5): updating an app that is already
registered, and a global configuration key the EAD doesn't declare. They ran
against `unit-platform` at `c57be9f6` (images `unit-0118c3a8`), helm revisions
41 to 43, in `rationai-infra-test-ns`. Only model-service's own app was
written to: portal app `8e76c21e-4ab4-42c5-91ad-c93fda10f57c`, app
`d3560de0-59f2-4cb9-bc9c-aa01888ce0c5`, namespace
`org.empaia.rationai.prostate_heatmap.v3.0`, plus one short-lived app of ours
in step 1b. The other 11 portal apps, their triggers, jobs and results were
only read.

Reads went through the marketplace mock (`PUT /v1/customer/portal-apps/query`,
`GET /v1/customer/apps/{id}` and `/config`) and the Medical Data Service
(`/v3/preprocessing-triggers`, `/v3/jobs/{id}`, `/v3/pixelmaps/{id}` and one
tile), from a control-plane pod with its own client credentials. The old
result checked throughout is EMPAIA job `37365fe0-23fa-4da0-8633-58fe9c139efc`
(execution `387337a9-…`, preprocessing, `COMPLETED`) and its pixelmap
`ca9462f4-4b6e-47e3-b86c-2aec070e9cef`.

## Check 1: updating a registered app

### 1a. Changed metadata, same namespace

A temporary pipeline patch, `environments/rationai-test/pipelines/prostate-heatmap.yaml`
(not committed), prefixed `providers.empaia.description` with `[F5 check]` and set the
viewer's heatmap `threshold` from 65 to 50. A server dry-run showed only the
catalog ConfigMap changing. Revision 42 deployed it; after the mounted catalog
updated, a rollout restart made both control-plane pods register again
(`registered EMPAIA app d3560de0-… (standalone, preprocessing) of pipeline prostate-heatmap`
at 02:51:37 and 02:51:50 UTC).

| | Before (registered 01:50:07) | After (02:51:50) |
| --- | --- | --- |
| Portal apps listed | 12 | 12 |
| Portal app / app view / app ID | `8e76c21e…` / `12641e00…` / `d3560de0…` | same |
| Version | `v3.0` | `v3.0` |
| EAD and portal description | committed text | `[F5 check] …` |
| Global configuration, viewer threshold | 65 | 50 |
| `created_at`, `updated_at`, `reviewed_at` | 1796349007 | all 1796352710 |
| model-service's trigger `e0f4b1b9…` (PROSTATE / H_AND_E on `8e76c21e…`) | present | unchanged, same ID |
| Other portal apps and all triggers | | byte-identical |
| Old job `37365fe0…` | `COMPLETED`, app `d3560de0…`, output `ca9462f4…` | same |
| Old pixelmap: metadata, tile level 6 (0, 0) | 200, sha256 `49ff3ae9…` | same |

The app is replaced in place. The mock keeps no history: the old description
and viewer settings are gone, and `created_at` is reset on every registration,
because model-service posts the time of posting for it. Old jobs keep pointing
at the same app ID, so they resolve, now against the new EAD.

Reverting: the patch was removed and revision 43 deployed. Its rendered
manifest has no non-secret difference from revision 41. A restart at 02:53
registered the committed description and threshold 65 under the same IDs.

### 1b. A version bump

EAD v3 has no separate version field. The version is the namespace's suffix
(`.v3.0`): the mock reads it from there, and model-service takes the portal
app's `version` from it too (`ead/apps.py`). The suffix is fixed in code and
the pipeline's ID names the rest, so no catalog patch can change it. Rather than
rebuild an image, the deployed code built the prostate app from the mounted
catalog with the namespace changed to `.v3.1` (the EAD still passed the v3
schema) and posted that portal app the way `registration.py` does: no global
configuration and no trigger.

| | Observed |
| --- | --- |
| `POST /v1/custom-mock/portal-apps` | 200 |
| Portal apps listed | 13: the v3.0 app untouched beside a new one |
| New app | portal app `11152632-dd8d-46d0-bef5-0ea2f5676ca2`, app `b7de9a97-c6ea-4321-a62e-c7c57e940770`, version `v3.1`, image `http::model-service/pipelines/prostate-heatmap` |
| New app's configuration | `{"global": {}, "customer": {}}` |
| Trigger `e0f4b1b9…` | unchanged, still on the v3.0 portal app |
| Old job and pixelmap | unchanged (tile level 8 (0, 0), sha256 `16831c32…`) |

IDs derive from the namespace (`stable_id`), so a version bump is a new app
next to the old one, not an update. A restart on the committed catalog at
02:56 retired it: `retired EMPAIA portal app 11152632-… (org.empaia.rationai.prostate_heatmap.v3.1): no deployed pipeline has it`
on one pod, nothing on the other, 12 portal apps afterwards. Had model-service
itself registered v3.1, `triggers.py` would have created a trigger on the new
portal app and deleted its own trigger on the retired v3.0 one; that
wasn't run, because the version can't be bumped without a code change.

## Check 2: an undeclared configuration key

The committed global configuration plus `"f5_undeclared_key": "f5-check"` went
to `PUT /v1/custom-mock/apps/d3560de0-…/config/global`, as `registration.py`
posts configuration:

```
422 {"detail":"ConfigValidationError: Parameter f5_undeclared_key is not part of the configuration specification."}
```

The stored configuration stayed `{"aigopath_viewer": …}`. This matches the
mock's source (`_validate_global_config` calls `py-ead-validation`, which
rejects keys outside the EAD's `configuration.global`), so on this
installation a global configuration can't carry a key the EAD doesn't
declare.

One preprocessing request on slide `7a072fd9-0967-4c0a-a8fc-b57aaf408321`
(request `d3817a9b-4b48-412e-b3ac-a57ca07b42b6`, 02:57) still ran, to see what
a job receives. It started our job `1f80538e-a016-4302-9378-17df2baa9ff3` and,
as on every earlier run, a job of the RationAI app `bc636862-…`
(`gigapath_embed_score`), which ended `ERROR` like its five previous jobs.
Ours:

- App API log: `GET /v3/1f80538e-…/configuration` answered 200.
- Execution `7b7b7870-6c15-4c86-b9e0-bf3f7b0366d0` stored parameters
  `{"stride_fraction": 0.5, "min_valid_fraction": 0}`, the defaults.
- No `ignoring configuration keys the … does not take` warning in either
  control-plane pod. The only warning was a requeue while
  `prostate-classifier-1` started.
- `COMPLETED` in 129 s; pixelmap `7a4fd681-3979-4b4e-a13b-3092f8befccf`, whose
  level 8 (0, 0) tile matches the old pixelmap's.

The configuration was never changed, so nothing needed restoring.

## State at the end

Helm revision 43, rendered the same as revision 41. Compared with the first
read, the portal app list is equal apart from registration timestamps, the
global configuration and all preprocessing triggers are identical, and no v3.1
app is left. The GPU and CPU workers had scaled back to zero by 03:07.

## Not checked, and why

- **Viewer changes in the case browser:** that needs a person at the case
  browser.
- **Registering a new version through model-service itself, with its trigger
  move:** it needs a code change to the namespace suffix and an image build.
- **An undeclared key reaching a job:** the marketplace rejects it, so no
  route allowed here can deliver one. A customer configuration (`/config/customer/{id}`)
  is validated the same way in the mock's source and wasn't tried. The
  ignore-and-warn path in `jobs/mapping.py` remains covered by local tests
  only.
- **Reading the old job through the App Service:** its routes need the job's
  own token, which only JES holds while the job runs. The MDS reads above
  cover the job and its pixelmap.
- **Pixelmap tile reads** answered `503 … temporarily unavailable` now and then
  (four times in about twenty reads, unrelated to registration timing); a retry
  a few seconds later returned the same bytes.
