"""Start a local reference server and print one researcher key, never reuse it."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Local EconoIntelliPlatform reference server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", default=".local/reference-live")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    from econo.store import ReferenceStore
    from econo.web import create_app
    from econo.worker import Worker
    import uvicorn
    store = ReferenceStore(root)
    principal = store.create_api_key(None, tenant_id="local-researcher", actor_id="local-researcher", roles=["researcher"])
    print(f"REFERENCE_URL=http://127.0.0.1:{args.port}", flush=True)
    print(f"REFERENCE_API_KEY={principal['api_key']}", flush=True)
    worker = Worker(store, root / "work", worker_id="local-reference-worker")
    uvicorn.run(create_app(store, worker=worker), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
