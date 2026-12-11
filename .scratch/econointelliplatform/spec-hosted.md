# EconoIntelliPlatform — Hosted execution specification (leaf 1.2)

Status: delegated specification draft, specification only. No code is written by
this leaf. Normative for: HTTP/JSON transport, authentication, tenant scoping,
dataset/run lifecycle, worker isolation, cancellation, quotas, retries,
audit/replay/deletion, and the local reference deployment. Statistical
semantics (diagnostic definitions, Sentinel rules, model-variant mathematics)
are owned by the resolved inputs and sibling leaves; this file binds them to
versioned, tenant-scoped transport records and never redefines them.

Inputs read for this leaf: [PLAN](../../.unlazy/econointelliplatform-spec/PLAN.md),
[leaf-1.2 gate](../../.unlazy/econointelliplatform-spec/gates/leaf-1.2.md),
[GLOSSARY](../../GLOSSARY.md), issues
[07-hosted-execution](issues/07-hosted-execution.md) /
[08-expert-override](issues/08-expert-override.md) /
[09-explanation-seam](issues/09-explanation-seam.md), resolved
[03-analysis-run-input](issues/03-analysis-run-input.md) /
[04-model-variants](issues/04-model-variants.md) /
[05-pipeline-evidence](issues/05-pipeline-evidence.md), and research notes
[estimators](research/estimators.md) / [diagnostics](research/diagnostics.md).

Owned requirement rows (PLAN): **S5** (override transport/audit/watermark,
shared with 1.1/1.3), **S6** (this leaf), **S7** (explanation transport,
shared with 1.1).

---

## 1. Principles

1. **Job lifecycle ≠ methodological disposition.** A run's transport state
   (`queued…succeeded`) says whether computation finished. The
   **Sentinel Decision** says whether the result is endorsed, disputed, or
   abstained. Both are stored; neither rewrites the other. A `succeeded` job
   can carry an abstention; a `failed` job never carries an endorsed fit.
2. **Statistics are isolated from request lifetimes.** HTTP handlers only
   validate, persist, enqueue, and project stored records. All estimation runs
   in detached worker processes (§10–§12) keyed by run/attempt tokens.
3. **Evidence is versioned and immutable once committed.** Diagnostic records,
   fits, decisions, overrides, and explanations are append-only. Corrections
   are new records (new iteration / supersession), never edits.
4. **Overrides and explanations act only on stored, hashed evidence.** Both
   endpoints require an `evidence_snapshot_id` + hash and re-verify them
   server-side (§16, §17). Neither can create evidence, change a decision, or
   resurrect a superseded record.
5. **No hidden external dependency.** The reference deployment (§22) runs on
   one host with zero network services: SQLite (WAL), a filesystem blob store,
   in-process quota counters, subprocess workers. Optional AI explanation is
   off by default and is the only permitted outbound call (§17).
6. **Tenant scope is derived, never supplied.** `tenant_id` comes only from
   the authenticated principal. Body, query, and path tenant fields are
   ignored if present (and rejected on mismatch for creates, §5).
7. **Demo mode never touches live evidence.** The hosted API serves live mode
   only (`mode` field, §20). Demo data is client-local, synthetic, and
   labeled; the server exposes no demo seeding route.

## 2. Topology and deployment profiles

```
 client ──HTTPS/HTTP──▶ FastAPI (uvicorn) ──▶ SQLite WAL (metadata, leases, audit)
                            │  ▲                     ▲
                            │  └─ job claim/lease ───┘ (poll, 250 ms)
                            ▼
                    Python worker process(es) ──subprocess──▶ Rscript worker (per R job)
                            │
                            └──────────────▶ blob store <root>/blobs/sha256/…
```

Two profiles, one wire contract:

| Profile | Use | Differences |
|---|---|---|
| `reference` (normative for v1) | Local single-host exercise | SQLite WAL; filesystem blobs; API-key auth (§4); workers as child processes of a supervisor on the same host; Plain HTTP is permitted only on loopback; non-loopback client access requires TLS (§22). No queues, brokers, caches, or identity providers. |
| `container` (optional packaging) | Same host, container runtime | Identical code and schema; adds network-namespace isolation for workers (§12.4). Still no external accounts or services. |

Moving to a hosted multi-process deployment later changes only the
`JobQueue` and `BlobStore` adapters behind the interfaces in §10.1; routes,
records, and state machines in this file do not change.

## 3. Shared vocabulary bindings

From PLAN and [GLOSSARY](../../GLOSSARY.md): **Analysis Run** (`run_id`),
**Run Declaration** (immutable, §8), immutable **dataset version**,
**Effective Sample**, **Diagnostic Iteration**, **Diagnostic Evidence**
(test result), candidate/final fit, **Sentinel Decision**, **Expert
Override**, **User-Overridden Model** watermark, report, audit event.

Diagnostic record field semantics (normative here, defined in
[05](issues/05-pipeline-evidence.md)): `applicability ∈ {applicable,
not_applicable}`, `execution ∈ {not_run, completed, error}`,
`finding ∈ {pass, fail, inconclusive, null}` are three independent axes.
`finding` is `null` unless `execution = completed` and the test produced a
statistical conclusion. Supersession/currency is a fourth, separate property
(`current` vs `superseded_by`).

All JSON names are `snake_case`. IDs are opaque strings (§6). Timestamps are
RFC 3339 UTC (`2026-12-11T03:54:19Z`). Durations are integer seconds unless
suffixed `_ms`.

## 4. Authentication and authorization

### 4.1 Reference identity: API keys

* Header: `Authorization: Bearer <key>` (`X-API-Key: <key>` accepted as an
  alias). Keys are opaque 256-bit random values, shown once at issuance.
* Stored form: `argon2id` hash + `key_id` (public), `tenant_id`, `actor_id`,
  `roles[]`, `created_at`, `revoked_at`, `last_used_at`. Plaintext keys are
  never persisted or logged.
* Bootstrap is CLI-only: `python -m app.admin create-key --tenant <id>
  --actor <id> --role tenant_admin`. There is **no public sign-up, password,
  email, or SSO endpoint in v1** — that keeps the reference deployment free
  of external identity services. A production `IdentityProvider` adapter
  (e.g. OIDC) may replace `ApiKeyProvider` behind the same principal
  contract; routes and records are unchanged.
* Authentication failure: `401 UNAUTHENTICATED` (no detail about which part
  failed). Revoked/expired key: `401` as well. Authenticated but not
  permitted: `403 FORBIDDEN` — except cross-tenant targets, which return
  `404` (§5).

### 4.2 Principal and roles

| Role | Grants | Explicitly denied |
|---|---|---|
| `tenant_admin` | Everything `researcher` can do; issue/revoke keys (`/v1/admin/api-keys`); change tenant quota overrides; permanently purge tombstoned datasets/runs early | Nothing within own tenant |
| `researcher` | Create/list/read datasets; create runs; cancel; retry/replay; create/revoke overrides; request explanations; read report and audit | Key administration; purge |
| `viewer` | All `GET` routes within tenant | Every mutating route (`403`) |

Every request resolves to `Principal{actor_id, tenant_id, roles}`. The actor
recorded in audit events is `actor_id`, never a client-supplied string.

### 4.4 Session (dashboard credential handling)

Reference design chooses the **in-memory bearer** arm: the dashboard prompts
for a bearer key, keeps it only in page memory (never `localStorage`,
`sessionStorage`, cookies, or files), and sends it per request as
`Authorization: Bearer …`. The server never instructs or permits client-side
persistence of key material; a page reload requires re-entry in the
reference profile. No token-exchange endpoint is defined in v1.

`GET /v1/session` (any authenticated principal, including `viewer`) is the
dashboard's session-info source — the dashboard must display exactly this
server response, never locally invented identity:

```json
{
  "actor_id": "actor_erin", "tenant_id": "tn_acme", "roles": ["researcher"],
  "mode": "live", "api_version": "v1",
  "quotas_summary": {"queued_runs": 1, "queued_runs_max": 10}
}
```

It never returns key material, hashes, or other actors. Invalid/revoked
bearer → `401 UNAUTHENTICATED`, which the dashboard treats as "no session".

### 4.3 Route authorization summary

| Route class | researcher | viewer | tenant_admin |
|---|---|---|---|
| `POST /v1/datasets`, `DELETE /v1/datasets/{id}` | ✓ | ✗ | ✓ |
| `POST /v1/runs`, cancel, retry, replay | ✓ | ✗ | ✓ |
| `POST …/overrides`, `…/overrides/{id}/revoke` | ✓ (role `researcher` required; override grant in §16.1) | ✗ | ✓ |
| `POST …/explanations` | ✓ | ✗ | ✓ |
| All `GET` (run, report, audit, dataset, list) | ✓ | ✓ | ✓ |
| `/v1/admin/*` | ✗ | ✗ | ✓ |

## 5. Tenant scoping rules

1. Every tenant-owned row carries `tenant_id`. Every query is implicitly
   `WHERE tenant_id = :principal_tenant`. There is no cross-tenant read path
   in any handler, worker, or report renderer.
2. A target ID that exists in another tenant is indistinguishable from a
   nonexistent ID: `404 NOT_FOUND`. Existence is never leaked via distinct
   error codes, timing-independent bodies, or list totals.
3. Creates referencing other-tenant objects (e.g. a run naming another
   tenant's `dataset_version_id`) fail with `404` on that reference after
   validation of shape (`422` only for malformed IDs).
4. Workers receive only IDs (never tenant credentials) and load blobs through
   the tenant-scoped store with an attempt-scoped capability (§10.2); a blob
   path escape is a worker contract violation (§12).
5. Cross-tenant isolation is a release test, not a convention: the build
   test list in §24 includes a two-tenant matrix over every route in §7.

## 6. Identifiers

| Kind | Format | Notes |
|---|---|---|
| `dataset_id`, `dataset_version_id` | `ds_<uuid4hex>` / `dsv_<uuid4hex>` | Version is immutable; a dataset may have many versions |
| `run_id` | `run_<uuid4hex>` | Stable across attempts, retries, replays lineage |
| `declaration_id` | `dec_<uuid4hex>` | One immutable declaration per run (replay mints a new one) |
| `evidence_snapshot_id` | `evs_<uuid4hex>` | Hash-addressed evidence set (§15) |
| `override_id`, `explanation_id`, `audit_id` | `ovr_…`, `exp_…`, `aud_…` | Append-only records |
| `attempt_token` | `att_<uuid4hex>` (secret) | Fencing token, §13; never returned in run JSON |
| `request_id` | `req_<uuid4hex>` | Echoed as `X-Request-Id`; in every error and audit event |

IDs are random, carry no tenant/actor/model information, and are never
sequential (no enumeration oracle).

## 7. HTTP conventions and route table

### 7.1 Conventions

* Base path `/v1`. JSON bodies `application/json` (except dataset upload,
  §8.1, and HTML report, §18).
* Errors are problem objects (§23), always with `request_id` and `code`.
* Mutating `POST`s **require** `Idempotency-Key: <uuid>` (§14.3).
  Responses echo `X-Request-Id`; run responses include `ETag` derived from
  `(status, attempt_no, evidence_hash, override_state)`.
* Lists: `?limit=1..100` (default 50) + `?offset`, ordered `created_at` desc;
  envelope `{items:[…], total, limit, offset}`. `total` is tenant-scoped.
* `GET /v1/runs/{run_id}` is the polling baseline (PLAN): clients poll at
  their own interval; no SSE/websocket in v1. `Retry-After` is not used.
* Unknown fields in request bodies: rejected with `422` listing the fields
  (strict schemas), so client typos cannot silently drop research-design
  choices.

### 7.2 Routes

Shared live-mode seam (PLAN, normative):

| # | Route | Success |
|---|---|---|
| 1 | `POST /v1/datasets` | `201` dataset version |
| 2 | `POST /v1/runs` | `202` run (queued) |
| 3 | `GET /v1/runs/{run_id}` | `200` run + current evidence index |
| 4 | `POST /v1/runs/{run_id}/cancel` | `202` cancelling/cancelled |
| 5 | `POST /v1/runs/{run_id}/overrides` | `201` override |
| 6 | `POST /v1/runs/{run_id}/explanations` | `201` explanation |
| 7 | `GET /v1/runs/{run_id}/report` | `200` report (`?format=json\|html`) |

Hosted-owned additions (reconciled at integration):

| Route | Purpose |
|---|---|
| `GET /v1/datasets/{dataset_version_id}` | Dataset version metadata + preview |
| `DELETE /v1/datasets/{dataset_version_id}` | Tombstone + purge (§19) |
| `GET /v1/runs` | Tenant run list (`?status=`, `?dataset_version_id=`) |
| `POST /v1/runs/{run_id}/retry` | New linked run for a `failed` run (§14.1) |
| `DELETE /v1/runs/{run_id}` | Tombstone a terminal run and purge its artifacts (§19) |
| `POST /v1/runs/{run_id}/replay` | New run from the same declaration (§14.2) |
| `POST /v1/runs/{run_id}/overrides/{override_id}/revoke` | Revoke override (§16.4) |
| `GET /v1/runs/{run_id}/audit` | Audit trail (§19.2) |
| `GET /v1/capabilities` | Engine/variant availability, pins, quotas (§20) |
| `GET /v1/session` | Dashboard session info (§4.4) |
| `GET /v1/health`, `GET /v1/ready` | Liveness; readiness = DB + blob store + ≥1 worker slot reporting |
| `POST /v1/admin/api-keys`, `DELETE /v1/admin/api-keys/{key_id}` | tenant_admin only |

The UI consumer must not invent transitions or fields beyond this table;
methodological vocabulary (dispositions, rule IDs) comes from leaf 1.1 and is
only *carried* here.

## 8. Datasets and uploads

### 8.1 Upload contract

`POST /v1/datasets` is `multipart/form-data`:

| Part | Required | Content |
|---|---|---|
| `file` | yes | CSV bytes (UTF-8). Raw CSV is *not* accepted as JSON/base64 — multipart keeps large uploads streamable and avoids JSON escaping ambiguity. |
| `meta` | yes | JSON: `{dataset_label?, declared_encoding:"utf-8", decimal_separator:"."}`. Only `utf-8` in v1 ([03](issues/03-analysis-run-input.md)); non-default decimal/date formats require explicit fields, never sniffing. |
| `Idempotency-Key` header | yes | §14.3 |

### 8.2 Validation and lifecycle

States: `uploading → validating → ready | rejected` (terminal `deleted`
after purge, §19). Validation (structural only; role/calendar semantics are
checked at run creation):

* size ≤ tenant quota (§21), ≤ 200,000 data rows;
* valid UTF-8; header row present; column names unique and nonblank after
  trimming; identifiers preserved verbatim (`001` stays `001` — type
  inference is display-only and never rewrites stored values);
* malformed quoting/ragged rows → `rejected` with `422` + row-level error
  list (first 20 errors, each `{row, column?, problem}`).

On `ready`, an immutable **dataset version** is stored:

```json
{
  "dataset_version_id": "dsv_9f2c…",
  "dataset_id": "ds_41ab…",
  "tenant_id": "tn_acme",
  "status": "ready",
  "content_sha256": "3b8f…",
  "size_bytes": 184203, "row_count": 412, "column_count": 7,
  "columns": [{"name": "firm", "inferred_kind": "identifier"},
              {"name": "quarter", "inferred_kind": "period"},
              {"name": "y", "inferred_kind": "numeric"}],
  "preview": {"rows": [["001", "2024Q1", "1.20"]], "truncated_cells": 0},
  "created_by": "actor_erin", "created_at": "2026-12-11T03:55:00Z"
}
```

Preview holds at most 5 rows × 64 chars per cell, tenant-scoped, and is
**never** included in explanation snapshots (§17). The blob is stored
content-addressed by `content_sha256`; identical bytes in the same tenant
dedupe to one blob, still referenced by distinct versions.

### 8.3 Deletion of a dataset version

`DELETE` tombstones immediately (reads → `404`), purges blob and preview in
the same tenant transaction, redacts row-level lineage of referencing runs
(their `Effective Sample` hashes remain, row keys do not, §15.2), and writes
an audit event. Deleting while a non-terminal run references the version →
`409 DATASET_IN_USE`. See §19 for the full lifecycle.

## 9. Run Declaration binding

A run is created only from a researcher-confirmed **Run Declaration**
([03](issues/03-analysis-run-input.md)); the hosted layer validates shape and
references, the pipeline validates method compatibility (§11).

### 9.1 `POST /v1/runs` request

```json
{
  "dataset_version_id": "dsv_9f2c…",
  "model_variant_id": "fixed_effects",
  "data_type": "panel",
  "roles": {
    "dependent": "y",
    "regressors": ["x1", "x2"],
    "entity_key": "firm",
    "time_key": "quarter",
    "frequency": "quarterly"
  },
  "settings": {
    "significance_level": 0.05,
    "deterministic_terms": ["constant"],
    "entity_effects": true, "time_effects": false,
    "lag_order": null
  },
  "preparation_policy": {
    "missing": "report_only",
    "outlier_screen": "flag_only",
    "transformations_authorized": []
  }
}
```

### 9.2 Field rules (hosted enforcement)

| Field | Rule |
|---|---|
| `dataset_version_id` | Must resolve in-tenant with `status=ready`; else `404`/`409 DATASET_NOT_READY` |
| `model_variant_id` | Must be one of the 32 catalog IDs (§20.2) and reported available by capabilities; unknown → `422`; known-but-unavailable (e.g. PMG without adapter) → `422 UNSUPPORTED_VARIANT` |
| `roles.*` | Column names must exist in the version's header; role sets required per variant kind (cross-section / single series / system / panel) — missing role → `422` with field errors. Hosted checks presence/existence only; econometric adequacy (rank, instruments, censoring rule) is pipeline/Sentinel evidence, not a transport rejection. |
| `data_type`, keys, `frequency` | `panel` requires `entity_key`+`time_key`; `time_series` requires `time_key`+`frequency`; `cross_section` forbids both. Duplicate/invalid keys are **pipeline evidence** (stage-1 `not_run` reasons), not silent aggregation — the hosted layer never deduplicates. |
| `settings.significance_level` | Default `0.05`; must be in `(0, 0.5)`. Unsupported-per-test levels surface later as evidence, never coerced here ([05](issues/05-pipeline-evidence.md)). |
| `preparation_policy.missing` | Enum: `report_only` (default) \| `complete_case`. Any exclusion/imputation/winsorization beyond these requires the policy naming an approved method recorded in settings; hosted rejects unknown enum values (`422`). `report_only` is the only policy that alters no rows. |
| `transformations_authorized` | Subset of `{first_difference, natural_log, detrend}`; empty = pass-through only. Authorization here is necessary, not sufficient — stage 6 still checks domain/calendar rules ([05](issues/05-pipeline-evidence.md)). |

The declaration is persisted immutably (`dec_…`) with a canonical-JSON
`declaration_hash`; workers receive the hash and the stored row, never the
client's second copy. Suggestions from any UI/AI are not declarations: only
this confirmed body creates a run.

### 9.3 Run creation response (`202`)

```json
{
  "run_id": "run_7d1e…", "declaration_id": "dec_55aa…",
  "tenant_id": "tn_acme", "status": "queued", "attempt_no": 0,
  "dataset_version_id": "dsv_9f2c…", "model_variant_id": "fixed_effects",
  "data_type": "panel", "created_by": "actor_erin",
  "created_at": "2026-12-11T04:00:00Z",
  "links": {"self": "/v1/runs/run_7d1e…", "report": "/v1/runs/run_7d1e…/report"}
}
```

Quota check happens before enqueue (§21): over quota → `429` and no run row.

## 10. Job lifecycle, attempts, and leases

### 10.1 State machine (job lifecycle only)

```
                 claim (lease granted)
 queued ───────────────────────────────▶ running ──┬─▶ succeeded   (terminal)
   │                                               ├─▶ failed      (terminal)
   │ cancel                                        └─▶ cancelling ─┬─▶ cancelled (terminal)
   └───────────────────────────────────────────────▶ cancelled ◀──┘ (worker ack)
                                                           running ──lease expiry──▶ queued (new attempt, §14.1)
```

* `queued → running` only via lease claim (§10.2). `cancelled` from `queued`
  is immediate; from `running` it goes through `cancelling` until the worker
  acknowledges or the result-write race resolves (§13).
* Terminal states (`succeeded`, `failed`, `cancelled`) never transition.
  `retry`/`replay` create new attempts/runs (§14), never resurrect a row.
* `failed` means infrastructure/engine failure prevented a result. A
  statistically non-estimable model is **not** `failed`: the job `succeeded`
  with blocked evidence and an abstention/block disposition (§15–§16).

### 10.2 Lease claim protocol (reference queue)

SQLite table `runs` is the queue. A supervisor loop:

1. `UPDATE runs SET status='running', attempt_no=attempt_no+1,
   attempt_token=:new_token, lease_expires_at=now+30s, worker_id=:id
   WHERE run_id = (SELECT run_id FROM runs WHERE status='queued'
     AND tenant concurrent-running count < quota ORDER BY created_at LIMIT 1)
   RETURNING …` — single statement, so two workers cannot claim one run.
2. Worker heartbeats every 10 s: `lease_expires_at = now+30s WHERE
   run_id AND attempt_token AND status='running'`.
3. Lease expiry without completion → status back to `queued`, `attempt_no`
   retained, audit `lease_expired`; the old token is fenced (§13) so a
   zombie worker's late write is rejected.
4. The worker loads declaration + dataset blob via attempt capability:
   `GET`-equivalent internal call presenting `(run_id, attempt_token)`;
   the store checks token freshness and tenant match before releasing bytes.

The `JobQueue` adapter interface (`claim(worker_id)`, `heartbeat(token)`,
`complete(token, payload)`, `fail(token, error)`) is the only queue surface;
the reference implementation is the SQL above. No broker is required to run
(`hidden external dependency` rule, §1.5).

### 10.3 Run JSON (polling response)

```json
{
  "run_id": "run_7d1e…", "status": "running", "attempt_no": 1,
  "model_variant_id": "fixed_effects", "data_type": "panel",
  "sentinel_disposition": null,
  "current_iteration": 1,
  "evidence_snapshot_id": null, "evidence_hash": null,
  "active_override_id": null, "watermark": null,
  "error": null,
  "diagnostics_summary": {"completed": 9, "not_run": 3, "error": 0,
                          "pass": 5, "fail": 2, "inconclusive": 2},
  "created_at": "…", "started_at": "…", "finished_at": null
}
```

`sentinel_disposition` is `null` until the run terminates with a decision;
it is the 1.1 vocabulary carried verbatim (e.g. `endorsed`, `abstain`,
`hard_blocked` — final tokens reconciled at integration, §25).
`watermark` is `"User-Overridden Model"` iff an **active** (promoted)
override exists; pending overrides appear as `pending_override_id` with
`watermark: null`.

**Progress (length/title-based, reconciliation decision):** the run JSON
also carries `progress: {completed_stages: [int], current_stage: int|null,
stage_title: string|null}` where `stage_title` is the server-published
title for `current_stage` from the six-stage vocabulary of
[05](issues/05-pipeline-evidence.md) (1 "Cleaning and normality",
2 "Stationarity", 3 "Cointegration and long run", 4 "Structural breaks",
5 "Pre-model diagnostics", 6 "Transformation"). The dashboard renders
length/title from these fields verbatim and must not maintain its own
stage-title table; stage numbers stay integers so titles can be reworded
server-side without breaking clients.

## 11. Worker contract — Python pipeline

### 11.1 Result payload (`worker-result/v1`)

Workers never write HTTP responses. They commit one payload through the
fenced completion call (§13). Shape (abridged; full schema is a build
artifact validated in CI):

```json
{
  "schema": "worker-result/v1",
  "run_id": "run_7d1e…", "attempt_token_ref": "att_…",
  "declaration_hash": "…", "dataset_content_sha256": "…",
  "iterations": [{
    "iteration_no": 1,
    "effective_sample_id": "es_…",
    "diagnostics": [ /* §15 records */ ],
    "candidate_fits": [ {"fit_id": "fit_…", "model_variant_id": "…",
      "converged": true, "engine_provenance": {…}} ],
    "final_fit_id": "fit_…"
  }],
  "sentinel_decision": { /* §15.3, emitted by deterministic Sentinel */ },
  "engine_provenance": {
    "python": "3.12.x", "statsmodels": "0.15.0", "linearmodels": "7.1",
    "arch": "<installed>", "pydynpd": "0.2.2", "r": null
  }
}
```

Rules:

* Engines are pinned by lockfile; the *installed* versions found at runtime
  are recorded per result (research skew, e.g. `arch` docs 4.13 vs PyPI
  9.0.0, is resolved by recording what actually ran —
  [estimators](research/estimators.md), [diagnostics](research/diagnostics.md) §5).
* Every diagnostic/fit references its `effective_sample_id` and, where
  applicable, `fit_id` (preliminary fits are marked `preliminary: true` and
  are never final fits).
* The Sentinel decision is computed by the deterministic pipeline module
  (1.1 rules) and committed as data; the hosted layer stores and projects
  it but contains no decision logic.
* Partial iteration results are **not** committed: a run completes with one
  atomic payload per iteration (§13). A worker that dies mid-iteration
  leaves the run `running` until lease expiry, then retries (§14.1).

### 11.2 Stage execution obligations

The pipeline executes the six ordered stages of
[05](issues/05-pipeline-evidence.md) (cleaning/normality; stationarity;
cointegration; breaks; pre-model; transformation), records all six in every
iteration, runs a diagnostic only when `applicable` and eligible, and
enforces: at most one automatic stage-6 transition per declaration; no
evidence reuse across samples/fits; no stage reads another tenant/run's data;
auxiliary fits pass their own prerequisites or their dependents are `not_run`
with reasons. Hosted transport adds: each stage's records are committed with
the iteration atomically, so a polled run never shows half an iteration as
current.

## 12. Worker contract — R adapter and subprocess isolation

### 12.1 When R is used

Only variants/diagnostics with vetted R candidates from
[04](issues/04-model-variants.md) / [diagnostics](research/diagnostics.md):
Tobit (`AER::tobit`), Structural VECM (`vars::SVEC` with compatible `urca`
inputs), Panel VAR (`panelvar::pvargmm`), dynamic Panel Logit
(`lme4::glmer` likelihood primitive inside a validated composition —
*vetted adapter composition, not a turnkey estimator*), Bai–Perron dating
(`strucchange::breakpoints`, with dating/count/inference kept separate),
Engle–Ng volatility-leverage (`rugarch` sign/news-impact as oracle).
EViews is a **comparison oracle only** in v1; no hosted EViews adapter
(licensing/automation review required, [04](issues/04-model-variants.md)).

### 12.2 Invocation contract

One R job = one subprocess. The Python worker:

1. creates a fresh per-job directory `<worker_root>/<run_id>/<attempt>/<job_id>/`
   (mode `0700` POSIX; ACL-restricted on Windows to the worker service
   account), containing only: `input.csv` (the exact Effective Sample extract,
   header + rows), `manifest.json`, and an empty `outbox/`.
2. scrubs the environment to an allowlist (`PATH`, `R_HOME`/`R_LIBS`,
   `TMPDIR=<jobdir>`, `TZ=UTC`, `LC_ALL=C`); secrets, API keys, and tenant
   config are absent by construction;
3. runs `Rscript worker.R --manifest manifest.json` with stdin closed,
   stdout/stderr teed through a 1 MiB ring buffer (truncation flagged),
   wall-timeout and CPU/memory caps (§12.4), process-tree kill on cancel;
4. reads exactly one `outbox/result.json` (schema `r-result/v1`, §12.3),
   deletes the job directory, and folds the result into the Python payload.

`manifest.json` (the entire R-facing contract):

```json
{
  "schema": "r-manifest/v1",
  "job_id": "rjob_…", "run_id": "run_7d1e…", "iteration_no": 1,
  "task": "tobit_fit",
  "model_variant_id": "tobit",
  "input": {"file": "input.csv", "sha256": "…", "rows": 412},
  "roles": {"dependent": "y", "regressors": ["x1"], "censoring": {"lower": 0}},
  "settings": {"significance_level": 0.05},
  "limits": {"wall_seconds": 120, "max_output_bytes": 1048576},
  "engine_pin": {"r": "4.x", "packages": {"AER": "…", "urca": "…", "vars": "…"}}
}
```

No free-form code, no file paths outside the job dir, no network directives
are accepted in a manifest; unknown fields → the Python side refuses to
launch (`422`-equivalent internal `R_MANIFEST_INVALID`, terminal, no retry).

### 12.3 Exit codes and result schema

| Exit | Meaning | Hosted handling |
|---|---|---|
| `0` | result written | fold into payload; record `engine_provenance.r` + package versions |
| `2` | statistical non-estimability (rank/identification/convergence) | emit diagnostic/fit record with `execution=completed, finding=null` and `non_estimable_reason`, or a blocked fit record; job continues; **no retry** |
| `3` | input contract violation | terminal `failed` with `R_INPUT_INVALID`; no retry (declaration/data problem) |
| `75` | transient infrastructure (OOM-kill of nothing statistical, temp failure) | counts against auto-retry budget (§14.1) |
| other / no result | engine error | diagnostic `execution=error` with truncated stderr digest; job-level policy per §14.1 |

`r-result/v1` carries `{task, status, records[…], provenance{r_version,
package_versions, seed}}`. R-side randomness (if any) must use the manifest
seed and echo it; unseeded randomness in an adapter is a release defect.
Package versions are pinned by an `renv.lock`-equivalent manifest at build
time; runtime verifies installed versions against the pin and refuses
mismatched adapters (`R_PIN_MISMATCH`, surfaced in capabilities as
unavailable).

### 12.4 Isolation and testable safe constraints

| Constraint | Reference mechanism | Build test that proves it |
|---|---|---|
| Filesystem confinement | per-job dir; worker opens `input.csv`/`outbox/result.json` by basename only; `..`, absolute paths, symlinks rejected pre-launch | manifest with `../` and symlink input → launch refused |
| Credential absence | env allowlist (§12.2); worker service account holds no API keys | job env dump contains no `*_KEY`/`*TOKEN*`; sweep test |
| Resource caps | wall timeout (manifest, ≤ quota), CPU-time cap, memory cap via OS job object / `setrlimit` where available, ≤2 child processes | infinite-loop R script killed at timeout; run reaches `cancelling→cancelled` or `failed` with `WORKER_TIMEOUT` |
| Output bounds | 1 MiB ring on stdout/stderr; result JSON ≤ 4 MiB | noisy adapter truncated + flagged, other jobs unaffected |
| Network | reference profile: no credentials + scrubbed env + dedicated unprivileged account; network egress blocking is **only guaranteed in `container` profile** (network namespace). This limitation is stated, not hidden. | container profile: adapter attempting egress fails; reference profile: test asserts no egress *configuration* is provisioned |
| Cross-job leakage | fresh dir + fresh process per job; no shared R session/state | two concurrent R jobs, disjoint outputs; leftover-file scan after completion |
| Python worker parity | same caps apply to the Python pipeline process; statsmodels etc. run in the worker, never in FastAPI | FastAPI process holds no estimator imports; request latency test under load |

## 13. Cancellation and final-write race control

Entities: `runs.status`, `runs.cancel_requested_at`,
`runs.attempt_token`, `runs.attempt_no`, `runs.lease_expires_at`.

* **Cancel request** (`POST /v1/runs/{run_id}/cancel`, researcher+):
  one transaction —
  `UPDATE runs SET status=CASE WHEN status='queued' THEN 'cancelled'
  WHEN status='running' THEN 'cancelling' END, cancel_requested_at=now
  WHERE run_id=:id AND tenant_id=:t AND status IN ('queued','running')`.
  Rowcount 0 → `409 ALREADY_TERMINAL` with current status. Response `202`
  with the resulting status. Audit `run.cancel_requested`.
* **Worker observation:** heartbeat response includes `cancel_requested`;
  the worker stops at the next stage boundary, kills any R subprocess tree,
  then commits terminal state via CAS:
  `UPDATE runs SET status='cancelled', finished_at=now WHERE run_id AND
  attempt_token=:tok AND status='cancelling'` → audit `run.cancelled`.
* **Result commit (the race):** the completion transaction inserts evidence
  and `UPDATE runs SET status='succeeded', … WHERE run_id AND
  attempt_token=:tok AND status='running' AND cancel_requested_at IS NULL`.
  Exactly one of {cancel CAS, completion CAS} can win:
  * cancel wins → completion rowcount 0 → payload discarded (stored only as
    a hash in audit `write_rejected_after_cancel`), worker exits quietly;
  * completion wins first → cancel's UPDATE matches 0 rows → `409` with the
    succeeded run. No partial evidence is ever current on a cancelled run.
* **Queued cancel** never launches a worker; if a claim races the cancel,
  the claim's `WHERE status='queued'` fails for the cancelled row.
* **Zombie fencing:** lease expiry mints a new token on reclaim; any write
  bearing an old token matches 0 rows. Discard + audit, never an error to
  the client.
* Cancellation is a job-lifecycle act: it does not create a Sentinel
  disposition. Reports (§18) on `cancelled`/`failed` return `200` with
  `status` and whatever committed iterations exist (possibly none), clearly
  without a decision. Only `queued`/`running`/`cancelling` →
  `409 RUN_NOT_TERMINAL`.

## 14. Retries, replay, idempotency

### 14.1 Retry (same run, new attempt)

* **Auto-retry** (worker/supervisor only): lease expiry, worker crash, R
  exit `75`. Budget: 2 auto attempts (3 total), backoff 5 s then 15 s
  (deterministic; recorded in audit). Statistical outcomes (non-estimable,
  `execution=error` from a deterministic engine path, exit `2`/`3`) are
  **never** auto-retried — they are results or declaration defects.
* **Manual retry** (`POST /v1/runs/{run_id}/retry`): only from `failed`
  (else `409`). Creates a new queued `run_id` with an immutable copy of the
  same declaration and `retries_run_id` lineage. The failed run and its
  evidence remain unchanged. The dataset must still be ready.

### 14.2 Replay (new run, same declaration)

`POST /v1/runs/{run_id}/replay` creates a **new** run with a copied
declaration (new `declaration_id`, same values + `declaration_hash` check),
`replays_run_id` lineage, fresh evidence. Replay never copies results,
decisions, or overrides. Source must be terminal; dataset deleted →
`409 DATASET_DELETED`. Replay is the mechanism to re-run after engine-pin
upgrades; retry is the mechanism to recover from infrastructure failure.

### 14.3 Idempotency

Mutating POSTs require `Idempotency-Key`. Server stores
`(tenant_id, actor_id, method, target, key, payload_sha256, response_status, response_body, created_at)` for 24 h. Authorize the actor and target before looking up a replay. The hash covers canonical JSON or multipart metadata and bytes; scope replay to the actor and target, and invalidate cached payloads on tombstone. Store the effect and success record atomically:

* same key + same payload → stored response replayed verbatim (same
  `run_id`/`override_id`), `Idempotent-Replay: true` header;
* same key + different payload → `409 IDEMPOTENCY_CONFLICT`;
* missing key on a mutating POST → `422 IDEMPOTENCY_KEY_REQUIRED`;
* keys are tenant-scoped; another tenant's key is invisible.

Explanations are idempotent too: same key returns the same `explanation_id`
even if the AI renderer would now answer differently (evidence-bound, §17).

## 15. Evidence records

### 15.1 Diagnostic record (field table)

| Field | Type / enum | Notes |
|---|---|---|
| `diagnostic_id` | `diag_…` | stable |
| `run_id`, `iteration_no`, `stage` | `1..6` | six ordered stages ([05](issues/05-pipeline-evidence.md)) |
| `test_id`, `test_version` | e.g. `adf`, `johansen_trace` | engine-independent IDs; version = spec version of the test definition |
| `applicability` | `applicable \| not_applicable` | independent axis |
| `execution` | `not_run \| completed \| error` | independent axis; `not_run_reason` enum when applicable (`prerequisite_missing`, `unsupported_level`, `insufficient_observations`, `cancelled`, `non_estimable_preliminary`) |
| `finding` | `pass \| fail \| inconclusive \| null` | `null` unless `completed` with a conclusion |
| `null_hypothesis` / `criterion` | string / `{kind, level}` | e.g. KPSS null is stationarity — rejection direction is opposite to ADF; kept verbatim, never normalized away |
| `scope` | `raw_series \| transformed_series \| design \| auxiliary_fit \| final_fit \| candidate_fit` | what the result refers to |
| `effective_sample_id` | `es_…` | §15.2; always present |
| `reused_from` | `{run_id, iteration_no, diagnostic_id} \| null` | set only when an unchanged diagnostic is legitimately reused (§15.4); otherwise `null` |
| `fit_id` | `fit_… \| null` | preliminary fits flagged `preliminary: true` |
| `statistic`, `nobs` | number | as computed |
| `inference` | tagged union | `{kind:"p_value", value, construction:"asymptotic_chi2\|mac(mackinnon)\|monte_carlo\|exact_conditional"}` \| `{kind:"p_bound", bound:"le_0.01\|ge_0.10\|…", critical_values:[…]}` \| `{kind:"critical_values", levels:[0.10,0.05,0.01], statistic}` (Johansen: **no p-value exists or is fabricated**) \| `{kind:"none", reason:"vif_has_no_p_value"}` |
| `settings` | object | lags/bandwidth/deterministics/trim/ddof/model_df — everything needed to reproduce |
| `warnings` | `[{code, message}]` | |
| `engine_provenance` | object | §11.1 |
| `currency` | `current \| superseded` + `superseded_by_iteration` | superseded stays inspectable, never current |

### 15.2 Effective Sample identity

`effective_sample_id = es_<sha256>` over: dataset `content_sha256`, ordered
row-key list (entity–period or period keys), transformation chain, and
exclusion set. Stored record: `{effective_sample_id, run_id, iteration_no,
dataset_version_id, row_count, row_keys_sha256, exclusions:[{row_key_hash,
reason, policy_ref}], transformations:[…], parent_effective_sample_id}`.
Row-level lineage is tenant-scoped, purged on dataset deletion (§8.3), and
**excluded from explanation snapshots** ([03](issues/03-analysis-run-input.md)).
Equal `row_count` never implies equal identity.

### 15.3 Sentinel Decision (hosted binding)

Store the immutable decision using the fields in §2.2 of the [Sentinel contract](spec-sentinel.md). HTTP includes it as `sentinel_decision` without renaming its fields. At the run projection level, `sentinel_disposition` echoes its `run_disposition`. `hard_block` and `eligible_for_override` are enforced projections of the same stored decision and exact candidate; they are not independent client inputs. In the override request, `sentinel_decision_id` must equal the stored `decision_id`.

`evidence_hash = sha256(canonical JSON of the snapshot's diagnostic/fit
records)`. The hosted layer computes the hash only to bind overrides and
explanations; it never derives `disposition`.

### 15.4 Reuse and currency

A diagnostic may be reused in a later iteration only with identical inputs
(sample, scope, settings) and still-valid assumptions, recorded via
`reused_from`; reuse across different Effective Samples or fit identities is
prohibited ([05](issues/05-pipeline-evidence.md)). Superseded records remain
inspectable but are never `current`; acting on a superseded snapshot is
`409 STALE_EVIDENCE` (§16–§17).

### 15.5 Evidence snapshot

After a run terminates, the server freezes `evs_…` = the current iteration's
records + decision + fit summaries. Overrides (§16) and explanations (§17)
bind to `(evidence_snapshot_id, evidence_hash)`. A later iteration or retry
mints a new snapshot; acting on a superseded one → `409 STALE_EVIDENCE`.

## 16. Expert Override transport

Eligibility *semantics* (which dispositions, hard blocks, robustness plan)
are owned by leaf 1.1 / issue 08 — the **Sentinel owns methodological
override eligibility and promotion**. This section is the enforceable
transport: whatever 1.1 permits, hosted mechanics below make it auditable,
evidence-bound, and watermarked. Hosted code re-checks the stored decision —
it never trusts client assertions of eligibility, and it never promotes an
override itself: submission creates a `pending` override; only completed
required robustness on the same candidate/decision promotes it to `active`
(§16.2), and incomplete robustness is an audited rejection — never a silent
activation.

### 16.1 Create (`POST /v1/runs/{run_id}/overrides`)

Request:

```json
{
  "sentinel_decision_id": "sen_…",
  "evidence_snapshot_id": "evs_…",
  "evidence_hash": "9be1…",
  "justification": "Levels specification retained for comparability with the pre-registered design; see robustness plan ref.",
  "acknowledgement_code": "ACK_OVERRIDE_ROBUSTNESS_REQUIRED",
  "robustness_plan_ref": "plan_note_…"
}
```

Server checks, in order (first failure wins, each audited):

1. run exists in-tenant, terminal `succeeded` → else `409 RUN_NOT_TERMINAL`
   / `404`;
2. snapshot + hash match stored current snapshot → else
   `409 STALE_EVIDENCE`;
3. decision is for this run/iteration and `hard_block = false` → else
   `422 HARD_BLOCK` (rank deficiency, missing identification, failed fit —
   the override can never waive these, per [GLOSSARY](../../GLOSSARY.md));
4. `eligible_for_override = true` on the stored decision → else
   `422 NOT_ELIGIBLE`;
5. `justification` ≥ 20 chars and `acknowledgement_code` exactly equals the
   code published for this exact decision and selected override class (e.g. `acknowledge_spurious_levels_risk`, with allowed codes enumerated by `GET /v1/capabilities`)
   → else `422` (a boolean acknowledgement is not accepted);
6. actor holds override grant: role `researcher` and not under a tenant
   policy requiring a distinct approver. Tenant setting
   `override.distinct_approver` (default `false` in the single-host
   reference so a solo researcher is not locked out; `true` recommended for
   multi-researcher tenants): when `true`, `actor_id` must differ from the
   run's `created_by`. Self-override when allowed is recorded as
   `self_override: true` — visible, never silent.

On success (`201`): immutable override record `{override_id, run_id,
sentinel_decision_id, evidence_snapshot_id, evidence_hash, actor_id,
justification, acknowledgement_code, self_override, robustness_plan_ref,
status: "pending", created_at}`; **no watermark yet** — a pending override
is visible as `pending_override_id` only; audit `override.created`
(`pending`) with both hashes. A second pending-or-active override on the
same decision → `409 OVERRIDE_EXISTS` (revoke first, §16.4).

### 16.2 Robustness follow-up and promotion (Sentinel-owned)

Creation enqueues robustness work keyed to the original candidate fit and decision snapshot. The required check list comes from the stored decision; a request cannot replace it. A sensitivity fit may have its own representation and sample, but it never replaces the bound disputed candidate. Promotion rules, enforced server-side and audited:

* **Promote** (`status: pending → active`, watermark appears in run/report/
  exports) only when *every* required robustness check completes with a
  recorded finding on that same candidate/decision; audit
  `override.promoted`. The decision's own disposition is unchanged — the
  watermark marks the **User-Overridden Model**, it does not rewrite the
  Sentinel Decision.
* **Reject** (audited `override.rejected_incomplete`, status terminal,
  reason recorded) if robustness cannot complete, times out past budget, or
  completes against any other evidence identity. No watermark ever appears
  for a rejected override; the run's report states the rejection.
* A valid completed check may have an adverse or statistically inconclusive finding; it remains exactly that in the report. An ineligible, errored, or unrun required check cannot activate the override. A declared sensitivity fit with changed representation or sample is linked as separate evidence, never confused with the original candidate.

### 16.3 Persistence through derivations and exports

The watermark (published verbatim by the server as
`watermark: "User-Overridden Model"`, §18) and links `{override_id,
sentinel_decision_id}` propagate while the override is `active` to: run
JSON, report (§18, JSON and HTML), HTML export, and any derived replay
lineage display (replay of an overridden run shows
`source_had_active_override: true` — the replay itself starts
un-overridden and needs its own pending → promoted override). A `pending`
override propagates only its pending state, never the watermark text.

### 16.4 Revoke

`POST …/overrides/{override_id}/revoke` `{reason}` (researcher+; distinct-
approver policy does not apply to revocation). Applies to `pending` and
`active` overrides (else `409`); creates a revocation event; override
`status → revoked`; newly generated current projections omit the disputed fit rather than removing its watermark. Any retained historical view or export still showing that fit remains marked. Prior reports retain the
watermark they were generated with. Audit `override.revoked`.
Re-overriding after revoke creates a fresh `pending` override record bound
to the then-current snapshot.

## 17. Explanation seam (hosted transport)

Semantics owned by 1.1/issue 09; transport contract here. The explanation
endpoint is a **pure projection**: it can read a frozen snapshot and return
a *presentation plan* (§17.1); it cannot mutate runs, decisions, overrides,
or evidence (no write path exists from this handler to those tables). There
is **no free-text AI response on the wire and no forwarded chat**: no raw
model output is ever stored or returned; rendering happens locally from a
checked enum plan.

### 17.1 Request / response

`POST /v1/runs/{run_id}/explanations`
`{evidence_snapshot_id, evidence_hash, mode: "deterministic" | "ai_assisted", intent: "decision" | "diagnostics" | "model_choice" | "robustness" | "override"} (default intent `decision`; raw text is not accepted).`

```json
{
  "explanation_id": "exp_…", "run_id": "run_7d1e…",
  "renderer": "deterministic_template", "template_version": "tpl-3",
  "fallback_reason": null,
  "plan": {
    "blocks": [
      {"kind": "disposition", "rule_ids": ["R-…"]},
      {"kind": "diagnostic", "evidence_ref": "diag_…", "field": "inference"},
      {"kind": "watermark_note"}
    ]
  },
  "citations": [{"evidence_ref": "diag_…", "field": "inference"}],
  "fact_validation": {"status": "pass", "checked_numbers": 6},
  "evidence_snapshot_id": "evs_…", "evidence_hash": "9be1…",
  "created_at": "…"
}
```

The wire object is a **presentation plan**: a list of blocks whose `kind`
is a closed enum (`disposition`, `diagnostic`, `integration_class`,
`fit_summary`, `watermark_note`, `robustness_note`, `abstention_reason`)
and whose references point at allowlisted evidence fields. Human-readable
text is rendered **locally** (server template or dashboard renderer) from
the plan; the API never returns AI prose.

* `mode:"deterministic"` (default): the plan is built deterministically
  from the snapshot. Always available, no external call — survives an AI
  outage unchanged.
* `mode:"ai_assisted"`: the deterministic plan is always built first. If an
  AI renderer is configured (§17.3), it receives **only** the allowlisted
  snapshot (§17.2) and may *propose* a plan; the proposal is validated
  against the closed block enum, evidence references, and fact rules
  (§17.4), or discarded in favour of the deterministic plan with
  `fallback_reason:"validation_failed"`. Proposed plans carry no free text
  beyond enum tokens and references — anything else fails validation.

### 17.2 Allowlisted snapshot (the only thing an AI may see)

Decision (`disposition`, `rule_ids`), per-diagnostic `{test_id, stage,
applicability, execution, finding, statistic, inference (tagged), nobs,
significance_level}`, integration classification, candidate/final-fit
summaries `{model_variant_id, converged, criteria}`, override state
(pending/active/revoked enum — never the justification free text).
**Excluded:** raw rows, row identifiers/lineage, filenames, dataset
preview, other tenants anything, client headers, API keys, and **column
names without exception** — no tenant flag may include declared column
names in the provider payload. Role labels (`dependent`, `regressor_1`, …)
are the only variable references ever sent.

### 17.3 AI renderer configuration (reference: disabled)

Env-gated (`EXPLAINER_AI_ENDPOINT`, `EXPLAINER_AI_MODEL`); empty = disabled,
`ai_assisted` then deterministically falls back (`fallback_reason:
"ai_not_configured"`). When enabled: 10 s timeout, 1 attempt, no retries;
request carries the snapshot + a system instruction fixing it to the
snapshot and requiring a plan-shaped reply; response ≤ 8 KiB, parsed
strictly as a plan (any prose fails validation). This is the only outbound
network call in the system and is off in the reference deployment.

### 17.4 Fact validation and negative case

Validator over plans: closed `kind` enum only; every `evidence_ref`
resolves in the snapshot; every rendered number (at local render time)
traces to a snapshot number within rounding; disposition/rule/rank/override
tokens must match the decision exactly; unknown fields → reject. Failure →
deterministic plan + audit `explanation.validation_failed`. Negative case
(from issue 09, normative test): an AI-proposed plan asserting a second
cointegrating relation or a changed override disposition → validator
rejects (rank/override token mismatch), deterministic plan returned, run
and decision byte-identical afterwards (asserted in tests, §24).

## 18. Reports and exports

`GET /v1/runs/{run_id}/report?format=json|html`:

* Generated **from stored records only** — never recomputes statistics,
  never calls workers or AI. `ETag` over `(evidence_hash, override_state,
  format)`; `If-None-Match` → `304`.
* JSON: `{run, declaration_hash, iterations[].diagnostics[], fits[],
  sentinel_decision, override?, robustness?, watermark?, audit_refs}` where
  `watermark`, when present, is the exact server-published string
  `"User-Overridden Model"` — the dashboard displays it verbatim and never
  constructs its own override label.
* HTML: server-rendered, fully escaped (all stored strings escaped;
  no client-script trust in stored text), same content, watermark banner
  when overridden. Standalone dashboard rendering is leaf 1.3's contract;
  this HTML is the transport-level export.
* Non-terminal run → `409 RUN_NOT_TERMINAL`; `failed`/`cancelled` → `200`
  with committed iterations (possibly empty) and `sentinel_disposition:
  null`.

## 19. Audit, retention, deletion

### 19.1 Audit events

Append-only table; one row per state-changing act, written in the **same
transaction** as the change:

```
{audit_id, tenant_id, actor_id, actor_role, action, run_id?,
 target_refs{}, request_id, evidence_hash?, prev_status?, new_status?,
 prev_hash, entry_hash, created_at}
```

`entry_hash = sha256(prev_hash ‖ canonical(entry))` — a tamper-evident chain
per tenant (cheap; no external service). Actions (closed enum):
`dataset.created/rejected/deleted`, `run.created/claimed/lease_expired/
succeeded/failed/cancel_requested/cancelled/write_rejected_after_cancel/
retried/replayed`, `override.created`, `override.promoted`,
`override.rejected_incomplete`, `override.revoked`,
`explanation.created/validation_failed`, `key.issued/revoked`,
`quota.policy_changed`. There is no audit mutation or delete endpoint;
`GET /v1/runs/{run_id}/audit` is tenant-scoped and ordered.

### 19.2 Retention and deletion lifecycle

```
active ──DELETE──▶ tombstoned (reads 404, blobs purged, lineage redacted)
                      │ tenant retention expires (default 30 d)
                      ▼
                    purged (row removed; audit hashes remain)
```

* Dataset delete blocked while referenced by a non-terminal run
  (`409 DATASET_IN_USE`); run delete (tenant_admin/researcher) only from
  terminal states. Purge is synchronous for blobs/preview in the reference
  profile; the tombstone row expires after `retention_days` (tenant config,
  default 30).
* Audit entries survive purge with payloads reduced to hashes (row keys,
  justifications text, and previews are not retained past tombstone).
* Replay/retry against a deleted dataset → `409 DATASET_DELETED`; against a
  purged run → `404`.

## 20. Capabilities, health, engine routing

### 20.1 `GET /v1/capabilities`

```json
{
  "mode": "live", "api_version": "v1", "spec_version": "hosted-1",
  "engines": {"python": "3.12.x", "statsmodels": "0.15.0",
    "linearmodels": "7.1", "arch": "9.0.0", "pydynpd": "0.2.2",
    "r": "4.4.x | null"},
  "variants": [{"model_variant_id": "tobit", "available": true,
                "engine": "R AER::tobit"},
               {"model_variant_id": "panel_ardl_pmg", "available": false,
                "engine": null, "gap": "no_vetted_pmg_adapter"}],
  "quotas": { … §21 … },
  "explanation_ai_configured": false,
  "override_acknowledgement_codes": ["ACK_OVERRIDE_ROBUSTNESS_REQUIRED"]
}
```

A variant is `available` only if its adapter is installed **and** pin-verified
(§12.3). Unavailable variants are refused at run creation (§9.2) — never
silently substituted ([04](issues/04-model-variants.md) rule).

### 20.2 Variant → engine routing (32 catalog IDs)

Python worker (statsmodels 0.15.0 / linearmodels 7.1 / arch / pydynpd 0.2.2
unless noted): `ols`, `wls`, `iv_2sls` (linearmodels IV2SLS), `iv_liml`
(labeled LIML), `logit`, `probit`, `poisson`,
`negative_binomial_nb2`, `quantile_regression`, `ar`, `ma`, `arma`,
`arima`, `sarima`, `arch`, `garch`, `tarch` (arch `power=1.0` conditional),
`egarch`, `gjr_garch` (arch asymmetric `power=2.0` conditional), `var`,
`svar` (A/B restricted), `varx`, `vecm`, `pooled_ols`, `fixed_effects`,
`random_effects`, `arellano_bond` (pydynpd difference GMM — not generic
IV-GMM).

R subprocess (§12): `tobit` (AER), `structural_vecm` (vars::SVEC),
`panel_var` (panelvar::pvargmm), `panel_logit_dynamic_cre` (validated
lme4-based composition). Diagnostics via R where no truthful Python
interface exists: Bai–Perron (`strucchange`), Engle–Ng sign-bias (`rugarch`).

Gap: `panel_ardl_pmg` — no vetted callable found ([04](issues/04-model-variants.md));
`available:false` until an independently validated PMG adapter passes the
1.4 parity gates (EViews/Stata-xtpmg-matched). Hosted code contains no PMG
substitute.

## 21. Quotas and resource caps (per tenant, defaults)

| Quota | Default | Enforcement point | Excess |
|---|---|---|---|
| Dataset upload size | 25 MiB | upload stream | `413 PAYLOAD_TOO_LARGE` |
| Rows per dataset | 200,000 | validation | `422` (rejected version) |
| Concurrent running runs | 2 | claim query (§10.2) | runs wait `queued` |
| Queued runs | 10 | create | `429 QUOTA_EXCEEDED` |
| Run wall time | 600 s | worker supervisor kill | `failed` `WORKER_TIMEOUT`, retryable |
| R subprocess per job | 120 s | §12.4 | result `WORKER_TIMEOUT` evidence |
| Candidate fits per iteration | 64 | pipeline budget | search stops, abstention path |
| Storage (blobs) | 1 GiB | upload/create | `429 QUOTA_EXCEEDED` |
| API requests | 600 / min / actor | middleware counters (DB) | `429` + `Retry-After` |
| Explanation AI calls | 60 / h / tenant | §17.3 gate | deterministic fallback |

Counters live in SQLite (no external limiter service). Quota values are
tenant-configurable by `tenant_admin` (`quota.policy_changed` audited) and
echoed in capabilities.

## 22. Local reference deployment (no cloud accounts)

Prerequisites on one host (Windows or Linux): Python 3.12+, R 4.x with pinned
packages (only if R variants are exercised), ~1 GiB disk. Build-time steps
may fetch the pinned lockfiles (`pip` wheels, CRAN snapshot) **once** during
provisioning; runtime makes no outbound calls except optional §17.3.

1. Provision venv; install from lockfile (statsmodels 0.15.0, linearmodels
   7.1, arch `<pinned>`, pydynpd 0.2.2, FastAPI/uvicorn `<pinned>`).
2. `python -m app init-db` → SQLite WAL at `<root>/state/app.db`; blob root
   `<root>/blobs/`; worker root `<root>/work/`.
3. `python -m app.admin create-key --tenant <id> --actor <id> --role tenant_admin`
   (repeat per actor/role).
4. Start: `uvicorn app.main:app --host 127.0.0.1 --port 8000` and
   `python -m app.worker` (×N slots) under one supervisor (OS service or a
   single launcher process). The reference exercise binds loopback only. A deployment beyond loopback requires TLS for all client access and an operator-verified proxy/TLS profile; serving plaintext bearer authentication remotely is not supported.
5. Verify: `GET /v1/ready` ok; `GET /v1/capabilities` shows installed pins;
   smoke upload → run → poll → report (fixture CSVs are 1.4-owned).

No money, accounts, DNS, or external services are involved. The `container`
profile packages the same steps; its added value is worker network
namespaces (§12.4), not a different contract.

## 23. Error catalogue (problem object)

Shape: `{type:"about:blank", title, status, code, detail, request_id,
field_errors?:[{field, problem}]}`.

| HTTP | `code` | When |
|---|---|---|
| 401 | `UNAUTHENTICATED` | missing/invalid/revoked key |
| 403 | `FORBIDDEN` | role lacks grant (viewer mutating, non-admin admin route) |
| 404 | `NOT_FOUND` | unknown **or cross-tenant** ID |
| 409 | `ALREADY_TERMINAL`, `RUN_NOT_TERMINAL`, `STALE_EVIDENCE`, `OVERRIDE_EXISTS`, `DATASET_IN_USE`, `DATASET_DELETED`, `DATASET_NOT_READY`, `IDEMPOTENCY_CONFLICT` | state-machine conflicts (§10, §13, §16, §19) |
| 413 | `PAYLOAD_TOO_LARGE` | upload size quota |
| 422 | `VALIDATION_FAILED`, `HARD_BLOCK`, `NOT_ELIGIBLE`, `UNSUPPORTED_VARIANT`, `IDEMPOTENCY_KEY_REQUIRED` | §9.2, §16.1 |
| 429 | `QUOTA_EXCEEDED` | §21 (+`Retry-After` where meaningful) |
| 500 | `INTERNAL` | unexpected; never includes stack/secrets |
| 503 | `NOT_READY` | `/v1/ready` failing dependency |

## 24. Verification — manual gate evidence (leaf 1.2, M1)

Oracle: *contracts admit legal success, refusal, cancellation, deletion,
replay and failure sequences; reject cross-tenant access; and isolate
Python/R execution from request lifetimes and AI explanation.*
Each row is a sequence a reviewer can walk through this document; build-phase
tests must mechanize them (owner: 1.4 gates).

| # | Sequence | Contract clauses | Verdict |
|---|---|---|---|
| S-1 success | upload → ready → declare → queued → claimed → succeeded with decision endorsed → report 200 | §8.2, §9, §10, §11, §18 | admissible |
| S-2 refusal (hard block) | non-estimable fit → succeeded job, `hard_block:true` → override attempt | §10.1, §16.1(3) | `422 HARD_BLOCK`, watermark impossible |
| S-3 refusal (ineligible) | endorsed decision → override attempt | §16.1(4) | `422 NOT_ELIGIBLE` |
| S-4 cancellation (queued) | create → cancel before claim | §13 | immediate `cancelled`, worker never sees it |
| S-5 cancellation race | running → cancel CAS vs completion CAS | §13 | exactly one wins; loser discarded/`409`; no half-evidence current |
| S-6 zombie worker | lease expires, token rotates, old worker writes | §10.2, §13 | write fenced, audited, run unaffected |
| S-7 deletion | terminal run's dataset DELETE; replay after | §8.3, §19.2, §14.2 | tombstone+purge; replay `409 DATASET_DELETED` |
| S-8 deletion-blocked | DELETE dataset of running run | §19.2 | `409 DATASET_IN_USE` |
| S-9 replay | terminal run → replay | §14.2 | new run/declaration, no copied evidence/override |
| S-10 failure+retry | worker crash → lease expiry → auto-retry ×2 → manual retry from `failed` | §10.2, §14.1 | bounded attempts; statistical outcomes never retried |
| S-11 cross-tenant | tenant B key GETs tenant A run/dataset; creates run on A dataset | §5 | `404` everywhere; no existence leak |
| S-12 override legal path | rejected_recommendation + stored override class + estimable candidate → override submit (`pending`, exact `acknowledgement_code`, hash verified) → required robustness completes on same candidate → promoted → watermark in run/report/HTML | §16, §18, §20.1 | admissible only at promotion; stale-hash variant → `409 STALE_EVIDENCE`; wrong code → `422` |
| S-12b override incomplete | robustness cannot complete / inconclusive required check | §16.2 | audited `override.rejected_incomplete`; no watermark ever |
| S-12c session | enter bearer (memory only) → `GET /v1/session` → dashboard shows server actor/roles; reload → re-enter | §4.4 | no persisted client credential; invalid key → `401` |
| S-13 explanation bound | AI-proposed plan invents 2nd cointegrating relation / flips override / contains prose | §17.1, §17.4 | validator rejects → deterministic plan; decision unchanged; no AI prose stored or returned |
| S-14 AI outage | `ai_assisted` with renderer down/unconfigured | §17.1, §17.3 | deterministic plan, `fallback_reason` recorded |
| S-15 R isolation | path-traversal manifest; env-sweep; timeout kill; concurrent R jobs | §12.2–12.4 | refused/killed/isolated per table |
| S-16 quota | 11th queued run; 26 MiB upload; burst requests | §21 | `429`/`413`, no partial rows |
| S-17 idempotency | same key+payload, same key≠payload, missing key | §14.3 | replay / `409` / `422` |
| S-18 PMG gap | create run `panel_ardl_pmg` on reference build | §9.2, §20.2 | `422 UNSUPPORTED_VARIANT`, no substitute fit |

Isolation from request lifetimes: handlers in §7 only touch DB/blob/job rows
(§10–§11); estimation lives in worker processes holding attempt tokens; AI
explanation holds no write path to run/decision tables (§17). A FastAPI
restart therefore loses no run state (lease expiry + reclaim, §10.2) — the
isolation claim a build test must demonstrate by killing the web process
mid-run.

## 25. Reconciliation notes for integration (not open design space)

* The Sentinel contract owns exact disposition/rule tokens and the vendor's closed `explanation-plan/1.0` proposal schema. The hosted response `plan.blocks` is a distinct locally produced presentation projection, never the raw provider response. Populate `hard_block` and `eligible_for_override` from the exact stored decision (§15.3). The `overridden_disputed` disposition is a presentation projection of the retained original decision plus an active override, not a rewrite.
* `POST /v1/runs` carries `mode` (`declared_model` by default, or `model_search`) and a finite researcher-confirmed `settings.search_candidates` in search mode. Candidate IDs derive from canonical specifications. Unsupported variants or malformed candidates are refused, not silently omitted. At most 64 candidate fits per iteration. A worker cannot publish an endorsement when it has not finished the agreed comparison set within budget.
* Dashboard (1.3) consumes §7 routes and §10.3/§15 projections only; it must
  not derive dispositions, construct declarations server-side, or call
  workers.
* Verification (1.4) owns fixture datasets, R/EViews parity fixtures, and
  mechanizing §24; this file owns the transport those fixtures travel over.
* Unresolved-by-design: production identity provider, multi-host queue/blob
  adapters, TLS termination — adapter seams named (§2, §4.1, §10.2), none
  required by the reference deployment.
