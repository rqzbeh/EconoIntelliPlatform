# EconoIntelliPlatform

An econometrics workbench with a dark dashboard, Python and R estimators, an ordered diagnostic pipeline, and a deterministic Sentinel. The system logic and model definitions are in the [specification](.scratch/econointelliplatform/spec.md) and [logic map](.scratch/econointelliplatform/system-logic-map.md).

**Status: development preview.** The 32 model labels are not a claim that every estimator and applicable diagnostic has passed release acceptance. Unavailable methods and inconclusive evidence must remain distinguishable from statistical failures. Results are conditional on the declared data and assumptions, not proof of model optimality.

## Preview the dashboard

Open [dashboard.html](econointelli/dashboard.html) in a browser to explore the synthetic preview. It does not estimate models or upload data. The live dashboard is served by the Python application and requires a tenant API key.

## Run the local reference application

From the repository root, use a CPython 3.12 virtual environment. Install the [Python dependencies](econointelli/requirements.in) and follow the [R runtime notes](econointelli/runtime-versions.md) for R-backed methods. Then run from the `econointelli` directory:

```sh
python -m econo --host 127.0.0.1 --port 8765 --store-root ../.local/reference-live --worker-scratch ../.local/reference-live/work
```

The entry point requires a real worker and does not create credentials. For an isolated **local preview only**, stop the above application and run `python -m scripts.reference_server --root ../.local/reference-live --port 8765` instead. It prints a generated researcher key to its local terminal. Keep the key and the entire data directory private. Visit `http://127.0.0.1:8765`.

## Verify

From the repository root with the same environment active:

```sh
python -m pytest -q econointelli/tests
node econointelli/tests/test_dashboard.mjs
```

[Release acceptance](.scratch/econointelliplatform/spec-verification.md) is stricter than the regular suite. Do not deploy based on the development tests alone. The local subprocess worker and SQLite profile are not, by themselves, a public multi-tenant production sandbox.
