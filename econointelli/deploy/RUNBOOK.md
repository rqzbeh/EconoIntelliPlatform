# EconoIntelliPlatform — VPS deployment runbook (Ubuntu, Nginx, systemd)

Reproducible, staged deployment of the hosted reference server to an
existing Ubuntu x86_64 VPS. **Authorization boundary:** the operator
confirmed Nginx 1.31.10 is already installed and separately authorized
a later deployment *only after a verified release*. This runbook is
written so that deployment can be executed exactly once, by hand, with
rollback at every step. Nothing here connects to the VPS by itself;
every command is run by the operator on the box.

Artifacts in this directory (the only files this deployment adds):

| File | Purpose |
|---|---|
| `econointelli.service` | systemd unit template (loopback upstream, unprivileged, `/var/lib` state) |
| `nginx-econointelli.conf.template` | dedicated TLS reverse-proxy vhost (never touches the default vhost) |
| `requirements.lock.txt` | hash-locked Python deps (Linux x86_64, CPython 3.12) — see `requirements.notes.md` |
| `R-packages.txt` | provisional R package targets — see §R (honest gap, not a lock) |
| `build-release.sh` | build host: staged tarball + checksum from a verified tree |
| `install-release.sh` | VPS (root): verify → stage → venv → smoke staged tree → cut over; `--rollback` |
| `bootstrap_admin.py` | one-shot first `tenant_admin` key (store API; prints once) |
| `smoke.sh` | post-install end-to-end check (health, session, upload→run→report, dashboard) |

Topology after install:

```
client ──HTTPS──▶ Nginx :443 (dedicated vhost, this app only)
                      │ plain HTTP, loopback only
                      ▼
              systemd econointelli ──▶ /var/lib/econointelli (SQLite WAL + blobs)
                      │                     ▲
                      └─ subprocess children (Python worker, Rscript)
                             scratch: /run/econointelli/worker-scratch (tmpfs)
```

Placeholders used in templates (`__SERVER_NAME__`, `__CERT__`, `__KEY__`,
`__PYTHON__`, `__APP_ROOT__`, `__UPSTREAM_PORT__`, `__RSCRIPT__`,
`__R_LIBS_USER__`, `__TENANT__`, `__ACTOR__`) are substituted **at install
time on the VPS**. No hostname, IP, username, key path, or secret is
embedded in any artifact in this directory. Grep before shipping:

```
grep -RInE '([0-9]{1,3}\.){3}[0-9]{1,3}|/home/|/Users/|id_rsa|BEGIN .*PRIVATE KEY' econointelli/deploy/
# expect: only loopback literals (127.0.0.1) and comments; review any hit.
```

---

## 0. Verified-release gate (do not skip)

Deploy **only** a tree that has passed the project's release suites on
the build host. The packaging in this directory does not upgrade the
claim: it freezes whatever tree it is handed. Before step 1, confirm:

- the release verifier suites pass for the tree being packaged
  (hosted lifecycle H-01…H-12 included — `tests/release_hosted.py`
  exercises the real subprocess worker; a tree that only passes unit
  tests is not a verified release);
- `requirements.lock.txt` was regenerated *after* the last
  `requirements.in` change (see `requirements.notes.md`);
- the tarball checksum (step 4) verifies on the VPS.

If any of these is false, stop. Fix the tree, rebuild the lock, rerun.

## 1. Prerequisites on the VPS (existing host; do not reinstall)

- Ubuntu with systemd, x86_64. (This runbook was written for the
  operator-confirmed Nginx 1.31.10; commands assume `systemctl`,
  `nginx`, `curl`, `tar`, `sha256sum` exist — verify, don't assume.)
- CPython **3.12** with venv support: `python3.12 --version`,
  `python3.12 -m venv --help`. Ubuntu 24.04 ships 3.12; on other
  releases install `python3.12 python3.12-venv` (or a managed 3.12)
  **without** disturbing the system `python3` other services may use.
- ~2 GiB free disk for venv + releases (keep the previous release for
  rollback), plus state growth headroom (default store quota 1 GiB of
  dataset blobs per tenant; see §Limits).
- R is **optional** (§R). Python-only deployment is fully supported:
  R variants report `available:false, gap:r_runtime_unavailable`.

## 2. Layout (created by `install-release.sh`; shown so you can audit)

```
/opt/econointelli/releases/<release-id>/   immutable staged trees (root-owned)
/opt/econointelli/current                  symlink -> current release (atomic flip)
/var/lib/econointelli/                     persistent state, mode 0700, owner econointelli
    state/app.db                           SQLite WAL (metadata, queue, audit chain)
    blobs/<tenant>/<aa>/<sha256>           content-addressed dataset blobs
/run/econointelli/worker-scratch/         tmpfs scratch (RuntimeDirectory, 0700)
                                          <run_id>/attempt-<n>/job/{job.json,outbox/,cwd/}
```

State is never inside the release tree, so code rollback never touches
data. Scratch is never state: losing it only fences the in-flight
attempt (lease expiry requeues it; the store's fenced commit discards
any zombie write — spec-hosted §10–13, `worker.py`).

## 3. Build the release tarball (build host)

```
cd <workspace>/econointelli
bash deploy/build-release.sh ./dist            # prints release_id + paths
# ship BOTH files to the VPS (scp/rsync/manual copy — operator's channel):
#   dist/econointelli-<release-id>.tar.gz
#   dist/econointelli-<release-id>.tar.gz.sha256
```

The tarball contains `econo/`, `dashboard.html`, `requirements.in`,
`runtime-versions.md`, and `deploy/` — no venv, no state, no tests, no
`__pycache__`. Release id = UTC timestamp + 12-char tree hash, so a
rebuild of the same tree is recognizable and a collision with a
different tree is detectable.

## 4. Stage + install on the VPS (root)

First install (also mints the first admin key — do it in one sitting):

```
sudo bash deploy/install-release.sh \
  /path/to/econointelli-<release-id>.tar.gz <release-id> \
  --server-name <public-dns-name> \
  --cert <fullchain.pem> --key <key.pem> \
  --tenant <tenant-id> --actor <admin-actor-id>
# prints the one-time tenant_admin API key -> copy into password manager NOW
```

What it does, in order (each step fails closed):

1. verifies the tarball sha256 before touching the system;
2. creates the `econointelli` system user + `/var/lib/econointelli` (0700);
3. stages the tree at `/opt/econointelli/releases/<id>/` (root-owned);
4. builds `<id>/venv` from `requirements.lock.txt` with
   `--require-hashes --only-binary :all:` + `pip check`;
5. smokes the **staged** tree on loopback :18765 with throwaway
   store/scratch — a broken venv/import never cuts over;
6. renders `/etc/systemd/system/econointelli.service` (placeholders →
   `current` symlink paths, so rollback needs no unit rewrite) and the
   dedicated Nginx vhost; runs `nginx -t`;
7. flips `current` atomically, daemon-reloads, enables + restarts the
   service, waits for `/v1/ready`;
8. bootstraps the first `tenant_admin` key if `--tenant/--actor` given
   and the store is fresh (refuses cleanly on later releases).

Subsequent releases: same command with the new tarball/id **without**
`--tenant/--actor`. New releases stage alongside the old; only the
symlink flip changes what runs.

## 5. Nginx: dedicated vhost, coexistence with existing sites

The template installs to `/etc/nginx/conf.d/econointelli.conf` as its
own `server_name` vhost. It does **not** own, replace, or modify the
default vhost (`default_server` on 80/443) or any existing site:

- Pick a distinct `__SERVER_NAME__` (subdomain recommended, e.g.
  `app.<your-domain>`). Two vhosts sharing a `server_name` = operator
  error; `nginx -t` + the installer's render check catch placeholders,
  not collisions — check `nginx -T` output yourself before reload.
- The port-80 block for this name only redirects to HTTPS for this
  name. Other names are unaffected.
- `client_max_body_size 26m` lives **inside this server block only**.
- Logs are dedicated files (`econointelli.access.log` /
  `econointelli.error.log`); the installer never truncates other logs.

Enable/reload discipline:

```
sudo nginx -t && sudo systemctl reload nginx   # never `restart` blindly
curl -I https://<existing-site>/               # confirm neighbours still serve
```

Rollback of the vhost alone: remove
`/etc/nginx/conf.d/econointelli.conf`, `nginx -t`, reload. The app
keeps serving on loopback throughout.

### TLS paths — pick one, on purpose

- **A. Nginx terminates (template default).** `__CERT__`/`__KEY__` are
  the real cert (e.g. Let's Encrypt for `__SERVER_NAME__`). Upstream
  stays plain HTTP on loopback — loopback traffic never leaves the
  host, and the app *refuses* non-loopback plaintext binds outright
  (`web.py` transport policy). This is the supported shape.
- **B. Cloudflare in front.** Cloudflare terminates edge TLS; the
  question is only the Cloudflare→origin leg:
  - **B1 (recommended):** origin pull over HTTPS. Keep this template;
    set `__CERT__`/`__KEY__` to a Cloudflare Origin CA cert for the
    name, and set the Cloudflare SSL mode to **Full (Strict)**. Edge
    and origin certs differ; that is normal and correct.
  - **B2 (tunnel/private leg only):** Cloudflare Tunnel (or a private
    interface/firewall rule) delivers traffic to Nginx on loopback/
    private addresses only. Then replace the `listen 443 ssl` block
    with a loopback/private plain listener per your tunnel setup and
    **firewall the origin so only the tunnel/proxy can reach it**.
    Never run B2 as plain HTTP on `0.0.0.0`. If in doubt, use B1.

In all paths: dashboard bearer keys transit client→edge→origin→Nginx→
app. The app trusts no `X-Forwarded-*` header for auth (tenant scope
comes from the authenticated principal), so header spoofing cannot
escalate privileges; the proxy headers in the template exist for
logging/audit and are trustworthy only because this vhost is the
terminator clients reach (or B1's strict origin leg). See §Cloudflare.

Existing TLS on the box (other vhosts' certs) is untouched by this
install: new files only, new `server_name`, reload not restart.

## 6. systemd service notes (what the template enforces and why)

- **Unprivileged:** `User=econointelli` (system user, nologin shell);
  code tree root-owned read-only; only `/var/lib/econointelli` +
  `/run/econointelli` writable (`ProtectSystem=strict` +
  `ReadWritePaths`, `StateDirectory`/`RuntimeDirectory` mode 0700).
- **Loopback upstream:** `ExecStart` binds `127.0.0.1:8765` via
  `python -m econo --worker-scratch …`. No `--ssl-*` flags: TLS is
  Nginx's job. The app refuses to start on a non-loopback bind without
  app-level TLS, and separately refuses to start without a worker
  scratch root — both refusals are deliberate; do not work around them
  by binding wider or dropping the scratch argument.
- **Subprocess + cancellation preserved:** the worker spawns a fresh
  Python child per attempt (`python -m econo.worker`, `start_new_session`)
  which may in turn spawn `Rscript` via `subprocess.run`; cancellation
  kills the child's process group (`os.killpg`) and the store fence
  discards late writes. The unit keeps plain same-uid fork/exec intact:
  `PrivateTmp`, `NoNewPrivileges`, `PrivateDevices`, `ProtectKernel*`
  do not break that; `KillMode=control-group` is only the stop-time
  backstop (a leaked grandchild cannot outlive the service).
  `MemoryDenyWriteExecute=no` is required by the numerical stack
  (numpy/R shared libs) — do not tighten without Linux validation.
- **Resources:** `MemoryMax=2G` (web + ≤2 concurrent pipeline children
  + nested R), `TasksMax=256`, `LimitNOFILE=4096`. Per-attempt caps
  live in code (worker wall 120 s default, 1 MiB output rings, 4 MiB
  result bound; R 120 s). Raise `MemoryMax` on bigger hosts; never
  remove it — an unbounded estimator loop must not starve Nginx or
  co-hosted sites. (`CPUQuota` is intentionally unset: throttling the
  supervisor distorts heartbeat/lease timing.)
- **Logs:** journald (`SyslogIdentifier=econointelli`). Keys/tokens are
  never logged by the app; still treat journal excerpts as sensitive
  when sharing them.
- **Stop semantics:** `TimeoutStopSec=35s` > store lease (30 s) +
  child-teardown waits, so a deploy restart lets the supervisor
  reconcile the in-flight attempt instead of racing SIGKILL mid-commit.
  In-flight runs lease-expire and retry after restart; nothing is
  lost silently (fenced writes are discarded, never half-applied).

## 7. First admin key + day-2 key management

- First install with `--tenant/--actor` prints the key once (argon2id
  hash is all the store keeps). Store it in a password manager; issue
  per-person keys afterwards via a `tenant_admin` principal
  (`store.create_api_key`) — there is no public signup by design.
- Keys are bearer credentials shown to the dashboard in page memory
  only (§4.4: never localStorage/cookies/files). A reload requires
  re-entry. Revoke via the admin API path when a key is lost; the
  audit chain records issuance/revocation without key material.
- Rotating the *first* key after bootstrap: mint a new `tenant_admin`
  key with the old one, confirm it works (`/v1/session`), then revoke
  the old one. Never edit `app.db` by hand.

## 8. Smoke + acceptance (after every install and every rollback)

```
# loopback-only quick check (no key needed):
bash deploy/smoke.sh
# full check through the public vhost with a researcher key:
SMOKE_BASE_URL=https://<server-name> SMOKE_API_KEY=<researcher-key> \
  bash deploy/smoke.sh
```

`smoke.sh` asserts: `/v1/ready` + `worker_online=true`; public vhost
readiness; `/v1/session` + `/v1/capabilities`; a real
upload→run→poll→`succeeded`→report cycle through the subprocess worker
under the systemd sandbox; dashboard serves live mode (no preview
marker). Record `engines` from `/v1/capabilities` (python + libs + `r`
boolean) in the deploy log — that, not this runbook, is the evidence
of what actually ran.

**R acceptance (only if R was provisioned):** create a trivial Tobit
run via the API and confirm it reaches a terminal state (succeeded
with an R engine label, or an honest refusal) rather than
`r_runtime_unavailable`. Python-only smokes do not prove R.

**Cancellation acceptance (recommended once per host):** start a
long-running variant, cancel it, confirm terminal `cancelled` with no
published payload and no orphan scratch/job dirs under
`/run/econointelli/worker-scratch`. This is the check that the
sandbox preserved process-group cancellation (§6).

## 9. Upgrade + rollback

Upgrade = step 4 with a new tarball/id (stage → venv → staged smoke →
flip → restart → §8 smoke). Keep at least the previous release dir.

Rollback (code):

```
sudo bash deploy/install-release.sh --rollback            # newest non-current
sudo bash deploy/install-release.sh --rollback <release-id>
bash deploy/smoke.sh                                       # re-verify readiness
```

Rollback flips `current`, re-renders the unit for the target, restarts,
and re-checks `/v1/ready`. **State is kept.** Caveat that matters: if
the newer release *migrated* state incompatibly, code rollback alone
cannot undo it — restore the pre-upgrade state backup (below) and roll
the code back to match. The store schema in this codebase is created
with `CREATE TABLE IF NOT EXISTS` and no migration runner; treat any
future schema change as a paired state+code rollback event and update
this section when one lands.

Backups (operator policy; commands are examples, not automation):

```
# consistent SQLite backup (WAL-aware; run while service is up is fine):
sudo -u econointelli python3 -c "import sqlite3; sqlite3.connect('/var/lib/econointelli/state/app.db').backup(sqlite3.connect('/var/lib/econointelli/state/app.db.bak'))"
# plus a filesystem copy of blobs/ (content-addressed; copy is idempotent):
sudo cp -a /var/lib/econointelli/blobs /var/backups/econointelli-blobs-$(date +%F)/
```

Take a backup immediately before every upgrade. Restore = stop service,
replace `state/` + `blobs/`, start, smoke.

## 10. Cloudflare considerations (only if Cloudflare is in front)

- Use **Full (Strict)** with an Origin CA cert (path B1, §5). Flexible
  mode encrypts only client→Cloudflare; bearer keys would cross
  Cloudflare→origin in plaintext. Do not use Flexible for this app.
- Cloudflare may cache/set headers: this app sets dashboard CSP +
  `Cache-Control: no-store` itself; add a Cloudflare Page Rule /
  Cache Rule to bypass cache for `/v1/*` and `/` on this hostname so
  authenticated JSON is never edge-cached. (The app does not rely on
  CDN caching for correctness, but a cached authenticated response
  would be a confidentiality bug.)
- `X-Forwarded-For` at the origin will then name Cloudflare egress
  IPs, not real clients (unless you enable Cloudflare's
  `CF-Connecting-IP` and proxy that instead). The app does not auth
  by IP, so this is a logging/rate-limit concern only — note it, don't
  "fix" it by trusting arbitrary client headers.
- Uploads: Cloudflare free-tier request-body limits (~100 MB) sit well
  above this app's 26 MB edge cap, so no tuning needed; if you are on a
  tier with a lower limit, it becomes the effective cap — still safe,
  just earlier 413s.
- WebSocket/SSE: none. The API is request/response + client polling
  (`GET /v1/runs/{id}`), which traverses any CDN/proxy unchanged.
  Long-polling is not used; proxy timeouts in the template (300 s)
  exceed worker wall defaults, and run creation returns immediately.

## 11. §R — R provisioning (optional, provisional pins)

R variants (`tobit`, `structural_vecm`, `panel_var`,
`panel_logit_dynamic_cre`, plus strucchange/sandwich diagnostics) need
`Rscript` + packages. The adapters probe honestly: missing R/packages
→ variants `available:false` with a gap reason, **never** a silent
Python substitution. Python-only operation is therefore a valid
deployment; R is additive coverage.

Provisioning sketch (adjust paths to your image; record exact versions):

```
# Ubuntu: CRAN apt repo (cran.r-project.org/bin/linux/ubuntu) or distro r-base.
Rscript --version
Rscript -e 'install.packages(c("jsonlite","AER","vars","urca","panelvar","lme4","strucchange","sandwich"), repos="https://cloud.r-project.org")'
# pin/verify against deploy/R-packages.txt targets; then:
sudo bash deploy/install-release.sh --with-r …   # or verify manually:
Rscript -e 'for (p in c("jsonlite","AER","vars","urca","panelvar","lme4","strucchange","sandwich")) cat(p, as.character(packageVersion(p)), "\n")'
```

If R lives off the default PATH, set `ECONO_RSCRIPT` in the unit
(template line provided). If packages live in a dedicated library,
set `R_LIBS_USER` likewise. Both are forwarded to Python/R children
by the adapters' allowlist scrubbing (`worker.py` `_ENV_KEEP` includes
them); secrets are never forwarded.

Honest gap: `R-packages.txt` targets were observed on the Windows
probe (R 4.6.2, `runtime-versions.md`); no Linux R library has been
built yet. Before claiming R reproducibility on the VPS: install,
record versions, run R-variant smokes (§8), then replace
`R-packages.txt` with a snapshot (Posit Package Manager dated snapshot
or `renv.lock`) and review the diff. Until then, R coverage on Linux
is *provisioned*, not *verified*.

## 12. Limits (defaults you are deploying; change consciously)

| Knob | Default | Where enforced |
|---|---|---|
| Dataset upload (HTTP) | 10 MiB streamed | `web.py` `max_dataset_bytes` |
| Dataset upload (store quota) | 25 MiB | `store.DEFAULT_QUOTAS` |
| Nginx edge body cap | 26 m | this vhost only |
| Queued / concurrent runs | 10 / 2 per tenant | store quotas (claim query) |
| Per-attempt wall time | 120 s (Worker default) | `worker.py` supervisor kill |
| R subprocess per job | 120 s | `r_bridge` / `r_diagnostics` |
| Child output / result | 1 MiB ring / 4 MiB result | `worker.py` |
| Service memory ceiling | 2 GiB (cgroup) | this unit (`MemoryMax`) |

Note the HTTP 10 MiB stream cap is tighter than the 25 MiB store
quota: uploads between 10–25 MiB will 413 at the app today. Raising
`max_dataset_bytes` requires a code/config change (it is a
`create_app` argument, currently defaulted in `__main__.py`); if you
raise it, raise the Nginx cap in step and re-smoke. Do not silently
diverge the three numbers.

## 13. Troubleshooting (first moves)

- Service down / crash-loop: `systemctl status econointelli`,
  `journalctl -u econointelli -n 100`. Usual causes: missing
  CPython 3.12 for the venv; `ECONO_WORKER_SCRATCH` unset (template
  sets it — a hand-edited unit that drops it will refuse to start, by
  design); state dir perms (must be `econointelli`-owned 0700).
- `/v1/ready` ok but runs stay `queued`: `worker_online` false means
  no worker attached — check you started via `python -m econo` (real
  worker) not a bare app factory; check scratch dir exists/writable.
- 502 from Nginx: upstream down or wrong port — template and unit
  must agree on 8765; `curl http://127.0.0.1:8765/v1/ready` on the box
  distinguishes app-down from vhost-down.
- 413 on upload: check the three caps in §12 (Nginx 26m → app 10MiB →
  store 25MiB); the tightest wins.
- R variant `422` at run creation: expected honest refusal when
  R/packages are absent — see `/v1/capabilities` gap reason. Not a
  crash; provision §R or choose a Python variant.
- Cancel does not stop a run promptly: confirm the run is `cancelling`
  (worker ack pending) vs `queued`; check for orphan processes under
  the service cgroup (`systemd-cgtop`); `SIGKILL` of the service
  (`systemctl kill`) is the last resort and lease expiry still fences
  any zombie commit.

## 14. What was NOT verified by packaging (read before claiming)

- **No Linux execution.** These artifacts were statically reviewed and
  the Python lock was resolved for Linux x86_64 on the (Windows) build
  host, but no Linux `pip install`, systemd start, Nginx reload, R run,
  or VPS connection was performed by the packaging step. The first
  real install (§4 + §8) is the Linux validation event; record its
  output (versions, smoke results) with the release.
- **Nginx 1.31.10** is operator-confirmed for the target host; the
  template avoids version-fragile directives (`http2 on;` needs
  ≥1.25.1 — flagged inline for older builds).
- **Ubuntu/systemd versions** vary (e.g. `StateDirectoryMode`,
  `MemoryMax` semantics are stable across supported releases, but
  confirm `systemd-analyze verify` passes on the target before enable).
- **R on Linux** is provisional (§11). Python-only is the verified
  shape until §R completes.
- **State migrations:** none exist today; if one is added, §9's caveat
  becomes operational — update this runbook in the same change.

Ship checklist: verified tree (§0) → rebuilt lock → tarball+sha256 →
`install-release.sh` → `smoke.sh` full pass → record versions → keep
previous release + pre-upgrade backup until the new one is boring.
