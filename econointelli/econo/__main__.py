"""``python -m econo`` — serve the hosted transport with a REAL worker.

Importing this module creates no persistent state and opens no server.
``main()`` builds a fresh ``ReferenceStore`` under ``--store-root`` (default
``$ECONO_DATA_ROOT`` or ``econointelli-data``), attaches a real
``econo.worker.Worker`` (subprocess child per attempt, pipeline
``econo.pipeline:analyze``) rooted at ``--worker-scratch`` (default
``$ECONO_WORKER_SCRATCH``), and runs uvicorn. Without a scratch root the
server REFUSES to start rather than silently queueing runs forever.
Key bootstrap (first tenant_admin key) is the caller's responsibility via
the store API; the CLI never prints secrets.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m econo", description="EconoIntelli hosted reference server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--store-root", default=None,
                   help="Store root directory (default: $ECONO_DATA_ROOT or ./econointelli-data)")
    p.add_argument("--dashboard", default=None, help="Dashboard HTML path override")
    p.add_argument("--ssl-certfile", default=None,
                   help="TLS certificate (required for any non-loopback bind)")
    p.add_argument("--ssl-keyfile", default=None,
                   help="TLS private key (required for any non-loopback bind)")
    p.add_argument("--worker-scratch", default=None,
                   help="Worker scratch root for subprocess attempts "
                        "(default: $ECONO_WORKER_SCRATCH; required to serve)")
    args = p.parse_args(argv)

    from econo.store import ReferenceStore
    from econo.web import _enforce_transport_policy, create_app
    from econo.worker import Worker

    # Credential transport policy (hosted 4.3/5): plaintext HTTP is
    # loopback-only; a remote bind without TLS refuses to start.
    _enforce_transport_policy(args.host, ssl_certfile=args.ssl_certfile,
                              ssl_keyfile=args.ssl_keyfile)
    scratch = args.worker_scratch or os.environ.get("ECONO_WORKER_SCRATCH")
    if not scratch:
        raise SystemExit(
            "Refusing to serve without a real worker: pass --worker-scratch "
            "DIR or set ECONO_WORKER_SCRATCH. Runs execute through "
            "econo.worker.Worker in subprocess children; an offline "
            "transport would leave every run queued forever."
        )
    root = Path(args.store_root) if args.store_root else Path(
        os.environ.get("ECONO_DATA_ROOT", "econointelli-data"))
    store = ReferenceStore(root)
    worker = Worker(store, Path(scratch), worker_id="web-worker")
    app = create_app(store, dashboard_path=args.dashboard, worker=worker)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port,
                ssl_certfile=args.ssl_certfile, ssl_keyfile=args.ssl_keyfile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
