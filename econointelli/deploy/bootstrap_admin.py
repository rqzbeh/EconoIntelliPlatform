"""One-shot first tenant_admin bootstrap CLI for the VPS install.

Why this exists: ``python -m econo`` deliberately never issues keys
(__main__.py: "Key bootstrap ... is the caller's responsibility via the
store API; the CLI never prints secrets" — i.e. the *server* CLI does not
print them). The runbook therefore needs a tiny operator-run helper that
uses the same store API, prints the minted key exactly once to the
operator's terminal (never to journald / a file), and refuses to run once
the tenant already has keys (store BOOTSTRAP_CLOSED).

Usage (as the service user, after the release tree is installed):

    sudo -u econointelli /opt/econointelli/current/venv/bin/python \
        /opt/econointelli/current/deploy/bootstrap_admin.py \
        --store-root /var/lib/econointelli \
        --tenant __TENANT__ --actor __ACTOR__

Replace __TENANT__/__ACTOR__ with the real ids at run time; nothing is
embedded in this artifact. Exits non-zero with the store's own error code
if bootstrap is already closed — re-running cannot mint extra admins.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="bootstrap_admin.py",
        description="Mint the first tenant_admin API key (one per tenant, once).",
    )
    p.add_argument("--store-root", required=True,
                   help="Store root (state/app.db lives at <root>/state/app.db)")
    p.add_argument("--tenant", required=True, help="Tenant id to bootstrap")
    p.add_argument("--actor", required=True, help="Actor id for the admin principal")
    args = p.parse_args(argv)

    # The installed tree puts the econo package beside dashboard.html;
    # run as `venv/bin/python <deploy>/bootstrap_admin.py` from any cwd.
    app_root = Path(__file__).resolve().parent.parent
    if str(app_root) not in sys.path:
        sys.path.insert(0, str(app_root))

    from econo.store import ReferenceStore, StoreError

    store = ReferenceStore(Path(args.store_root))
    try:
        issued = store.create_api_key(
            None, tenant_id=args.tenant, actor_id=args.actor,
            roles=["tenant_admin"],
        )
    except StoreError as exc:
        # BOOTSTRAP_CLOSED (tenant already has keys), UNAUTHENTICATED, etc.
        print(f"Bootstrap refused ({exc.code}): {exc.message}", file=sys.stderr)
        return 1
    finally:
        store.close()

    # Shown once, to the operator's TTY. The operator pastes it into the
    # dashboard's in-memory bearer prompt (§4.4) or a password manager —
    # never into this repo, a unit file, or a shell history file. The
    # store persists only the argon2id hash.
    print(f"key_id={issued['key_id']}")
    print("Store this API key now (shown once; only its hash is kept):")
    print(issued["api_key"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
