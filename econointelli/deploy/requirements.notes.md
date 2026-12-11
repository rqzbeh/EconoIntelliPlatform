# Python lock — provenance, regeneration, and honest limits

## What `requirements.lock.txt` is

A fully resolved, hash-locked dependency set for **CPython 3.12 on
Linux x86_64**, generated from `../requirements.in` (the direct pins)
with:

```
uv pip compile econointelli/requirements.in \
  --python-version 3.12 \
  --python-platform x86_64-unknown-linux-gnu \
  --only-binary :all: --generate-hashes \
  --output-file econointelli/deploy/requirements.lock.txt
```

(uv 0.13.12, PyPI index, resolved 2026-12-11 on the Windows build host;
46 packages.) Every entry carries `--hash=sha256:...` lines, and the
installer enforces them (`pip install --require-hashes --only-binary
:all:`). `--only-binary :all:` matches the resolution: all distributions
are wheels for the target platform, so an install either uses a pinned
wheel or fails loudly — it never silently builds from an sdist.

The lock is committed next to the templates so the VPS install is
offline-deterministic apart from PyPI availability. It is **not** a
platform-independent lock: hashes cover many wheels, but pip selects
the `manylinux x86_64` wheel for each package at install time on the
VPS. (If you later need ARM64 or musl, regenerate for that platform —
do not reuse this file.)

## Regeneration (when `requirements.in` changes)

```
# from workspace root, with uv available:
uv pip compile econointelli/requirements.in \
  --python-version 3.12 \
  --python-platform x86_64-unknown-linux-gnu \
  --only-binary :all: --generate-hashes \
  --output-file econointelli/deploy/requirements.lock.txt
git diff econointelli/deploy/requirements.lock.txt   # review every bump
```

Notes:

- Do **not** add `--exclude-newer` casually: several current pins
  (e.g. `scipy==1.18.1`) postdate 2026-01-01 in this workspace's index
  timeline, and an arbitrary cutoff makes the resolve unsatisfiable.
  If you need a time-pinned index, pick a cutoff after the newest
  direct pin you require.
- Transitive bumps (e.g. `fastapi` pulling a newer `starlette`) are
  expected in a re-resolve. Treat any resolved-version change in a
  numerical package (`numpy/pandas/scipy/statsmodels/linearmodels/arch/
  pydynpd`) as a statistical-review event: re-run the release suites
  before shipping (see RUNBOOK "verified release" gate).
- `httpx`/`pytest` are in the lock because they are in `requirements.in`
  (local tests). They install into the production venv harmlessly; a
  future hardening pass may split a runtime-only lock. Do not hand-edit
  the lock — regenerate.

## What the lock does not cover

- **System libraries.** Wheels bundle most C libraries, but the VPS
  still needs a working glibc + libstdc++ (any Ubuntu 22.04+ image has
  them). `python3.12-venv` (or equivalent) must be present to create
  the venv.
- **R.** R and its packages are provisioned separately (see
  `RUNBOOK.md` §R). The Python lock cannot pin them. The app probes
  Rscript/packages honestly and reports R variants unavailable rather
  than substituting Python fits, so a missing R pin degrades coverage,
  never correctness.
- **The interpreter itself.** CPython 3.12.x point releases are not
  pinned by pip. Record the installed `python3.12 --version` in the
  release log (RUNBOOK step 8); the app records `engines.python` per
  result provenance.

## Verification performed for this lock (build host, Windows)

- `uv pip compile` resolved cleanly for the Linux target with hashes.
- Direct pins in `requirements.in` are preserved verbatim in the lock
  (check with `grep -E '^(numpy|pandas|scipy|statsmodels|linearmodels|arch|pydynpd|fastapi|uvicorn|python-multipart|argon2-cffi)=='`).
- **Not** performed: an actual Linux `pip install --require-hashes`
  (no Linux host was available to this packaging step). The first VPS
  install therefore includes a staged-venv build + `pip check` + a
  loopback smoke of the staged tree before cutover
  (`install-release.sh`), and the runbook requires the full smoke
  suite after cutover. Do not claim Linux-install validation until
  that VPS run has happened.
