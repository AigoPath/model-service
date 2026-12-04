# EMPAIA registration after catalog reloads on rationai-test, 2026-12-04

A live check of `c8a1e330` (thesis requirement F5): the control plane registers
EMPAIA apps again when a reloaded catalog changes them, without a restart.
Only the control-plane image changed (`unit-c8a1e330`); the Ray images stay
`unit-0118c3a8`. Helm revision 44 deployed it in `rationai-infra-test-ns`;
revisions 45 to 49 changed the catalog only. Each server dry-run showed one
changed line, in the catalog ConfigMap. The same two control-plane pods
(`…-2vmzt`, `…-vn6ls`, started 13:59 UTC) served throughout with 0 restarts.

Only model-service's own apps were written to: the prostate app (portal app
`8e76c21e-4ab4-42c5-91ad-c93fda10f57c`, app `d3560de0-59f2-4cb9-bc9c-aa01888ce0c5`)
and a temporary standalone app. Reads used the marketplace mock and the
Medical Data Service from a control-plane pod, as in
[empaia-registration-checks-2026-12-04.md](empaia-registration-checks-2026-12-04.md).
The other 11 portal apps and every preprocessing trigger compared equal
after each step.

## Timings

Times are UTC. "Upgrade" is when `helm upgrade` returned; the other columns
are the control-plane log lines (`model catalog reloaded`, then
`registered EMPAIA app …` or `retired EMPAIA portal app …`), one per pod.

| Rev | Catalog change | Upgrade | Reloaded | Registered or retired | Upgrade to app changed |
| --- | --- | --- | --- | --- | --- |
| 45 | Prostate app: description prefixed `[F5 reload check]`, viewer threshold 65 → 50 | 14:01:16 | 14:01:45.0, 14:01:48.6 | 14:01:45.8, 14:01:49.3 | 29 s, 33 s |
| 46 | Adds a pipeline whose app name has parentheses | 14:02:58 | refused at 14:03:08.6 and 14:03:35.1 | none | — |
| 47 | Adds `f5-reload-check`, standalone only | 14:10:03 | 14:10:25.2, 14:10:38.8 | 14:10:26.0, 14:10:39.5 | 23 s, 36 s |
| 48 | Removes `f5-reload-check` | 14:11:21 | 14:11:45.3, 14:11:48.8 | retired 14:11:46.3 (first pod) | 25 s |
| 49 | Reverts revision 45's patch | 14:12:23 | 14:12:28.9, 14:12:55.4 | 14:12:29.8, 14:12:56.4 | 7 s, 33 s |

Registration followed each reload within 0.7 to 1.0 s. Almost all of the 7 to
36 s is kubelet updating the mounted ConfigMap, then the catalog watcher's
next look (`CATALOG_RELOAD_SECONDS`, 10 s). Each pod reloads on its own, up to
27 s apart here.

## What changed in the marketplace

**Revision 45, changed metadata.** The prostate app was replaced in place:
- same portal app, app view and app IDs, version `v3.0`, still 12 portal apps;
- new description, global configuration threshold 50, `created_at` and
  `updated_at` set to the second pod's registration (1796392909, 14:01:49);
- model-service's trigger `e0f4b1b9-f8da-4661-a41a-b9f351e48040` unchanged;
- the old job `37365fe0-…` and its pixelmap read back the same (tile level 8
  (0, 0), sha256 `16831c32…`).

**Revision 46, an invalid catalog.** The temporary app's name, `F5 reload
check (temporary)`, fails the `providers.empaia.name` pattern. Both pods logged
`model catalog not reloaded, the previous one stays: … string should match
pattern '^[a-zA-Z0-9_\s\-]+$'`, kept the revision 45 catalog and registered
nothing. That was a mistake of ours, but it is the expected path: helm
accepts any catalog, and only the control plane checks it.

**Revision 47, an added pipeline.** Portal app
`8f66f6c8-98f6-464a-9676-f60ab7622b77` (app `6af00d89-3020-4efa-a8e1-8d80c2398f20`,
`org.empaia.rationai.f5_reload_check.v3.0`, image
`http::model-service/pipelines/f5-reload-check`) appeared, so 13 portal apps.
It is standalone only, so no trigger was created; model-service still owns one
trigger. The prostate app was registered again with it, unchanged.

**Revision 48, a removed pipeline.** The first pod to reload retired
`8f66f6c8-…`. The second found it gone and logged no retire line. Back to 12
portal apps.

**Revision 49, reverted.** Description and threshold 65 back under the same
IDs. Revision 49's rendered manifest is byte-identical to revision 44's.
Against the baseline read on revision 43, the portal app list (registration
timestamps aside), the global configuration and all triggers are identical.

## Not checked, and why

- **Adding or removing a pipeline with preprocessing triggers:** model-service
  would create a trigger, and EMPAIA would then preprocess every new PROSTATE
  H&E slide on the shared instance with the temporary app. Trigger alignment
  after a reload goes through the same `register_until_done` as at start,
  covered by local tests.
- **Replicas on different catalogs while one retries** (a marketplace outage
  during a reload): it can't be caused here without disturbing the shared
  marketplace. The registration module's docstring describes the window.
- **A reloaded catalog whose EADs fail the schema:** a catalog that loads but
  yields an invalid EAD would need a component change. Revision 46 covers a
  catalog the control plane refuses outright.
