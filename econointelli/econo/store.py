"""Reference tenant/job store: scoped SQLite persistence, auth, jobs, audit.

Leaf 1.9 (``.unlazy/econointelliplatform-build/gates/leaf-1.9.md``). This
module owns *storage only*: no HTTP, no subprocess, no statistical imports
(standard library plus ``argon2-cffi`` for key hashing).

Normative sources:
- ``.scratch/econointelliplatform/spec-hosted.md`` (hosted execution spec:
  §4 auth, §5 tenant scoping, §6 identifiers, §8 datasets, §9 run
  declaration, §10-14 jobs/leases/cancellation/retries/idempotency, §19
  audit/retention, §21 quotas, §23 error catalogue).
- ``.unlazy/econointelliplatform-build/module-interfaces.md`` §"Hosted
  persistence seam" (binding amendment).

Layout under ``root`` (private local app state)::

    <root>/state/app.db                 SQLite WAL metadata/queue/audit
    <root>/blobs/<tenant>/<aa>/<sha256>  content-addressed dataset blobs

Security defaults:
- API keys are 256-bit random secrets shown once; only an ``argon2id``
  hash is persisted. Attempt tokens are secrets too; only their SHA-256
  digest is persisted and they are never returned in run projections.
- Every tenant-owned query is scoped by the principal's ``tenant_id``;
  cross-tenant or tombstoned targets are indistinguishable from missing
  (``NOT_FOUND``).
- All SQL binds parameters; no user value is ever interpolated.
- Audit entries form a per-tenant hash chain written in the same
  transaction as the change they describe. They never contain key
  material, tokens, or free-text justifications.
- Conditional idempotency: when a caller supplies ``idempotency_key``
  it is scoped to ``(tenant_id, actor_id, method, target)`` with a
  payload hash, 24 h TTL, and the effect + response record committed
  atomically. (The HTTP adapter enforces "required on mutating POST";
  the store honours the key whenever one is supplied.)

Follow-up seam (documented per amendment): Expert Override and
explanation transport are integrated later by the hosting leaf. This
store already persists worker completion payloads opaquely, extracts
``sentinel_disposition`` / evidence ids at completion, and freezes
terminal runs (terminal states never transition; overrides can only
bind to a completed run's stored payload). Atomic override state
methods (create/promote/revoke) are the narrow follow-up interface;
no schema change to ``runs`` is needed for them.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:  # argon2-cffi is a declared runtime dependency (requirements.in).
    from argon2 import PasswordHasher
    from argon2.exceptions import InvalidHashError, VerificationError
except ImportError as exc:  # pragma: no cover - dependency contract violation
    raise ImportError(
        "econo.store requires argon2-cffi (argon2-cffi==25.1.0); "
        "install the locked requirements before importing the store."
    ) from exc

__all__ = ["DEFAULT_QUOTAS", "ReferenceStore", "StoreError"]

DEFAULT_QUOTAS: dict[str, int] = {
    "queued_runs_max": 10,
    "concurrent_running_max": 2,
    "storage_bytes_max": 1_073_741_824,
    "dataset_bytes_max": 26_214_400,
    "retention_days": 30,
}

_IDEMPOTENCY_TTL_SECONDS = 86_400
_GENESIS_HASH = "0" * 64
_TERMINAL = ("succeeded", "failed", "cancelled")
_ROLE_RANK = {"viewer": 1, "researcher": 2, "tenant_admin": 3}
_TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
_MAX_ERROR_CHARS = 2_000

_HTTP_STATUS = {
    "UNAUTHENTICATED": 401,
    "FORBIDDEN": 403,
    "BOOTSTRAP_CLOSED": 403,
    "NOT_FOUND": 404,
    "ALREADY_TERMINAL": 409,
    "RUN_NOT_TERMINAL": 409,
    "DATASET_IN_USE": 409,
    "DATASET_DELETED": 409,
    "DATASET_NOT_READY": 409,
    "IDEMPOTENCY_CONFLICT": 409,
    "NOT_RETRYABLE": 409,
    "FENCED": 409,
    "PAYLOAD_TOO_LARGE": 413,
    "VALIDATION_FAILED": 422,
    "QUOTA_EXCEEDED": 429,
    "BLOB_MISSING": 500,
    "STORE_CLOSED": 503,
}


class StoreError(Exception):
    """Typed store refusal with a machine ``code`` and HTTP mapping."""

    def __init__(self, code: str, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status if http_status is not None else _HTTP_STATUS.get(code, 500)


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise StoreError(
            "VALIDATION_FAILED",
            "Value cannot be encoded as canonical JSON.",
        ) from exc


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_safe_copy(value: Any, what: str = "value") -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise StoreError("VALIDATION_FAILED", f"{what} contains a non-finite number.")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe_copy(v, what) for v in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise StoreError("VALIDATION_FAILED", f"{what} object keys must be strings.")
            out[k] = _json_safe_copy(v, what)
        return out
    raise StoreError(
        "VALIDATION_FAILED",
        f"{what} of type {type(value).__name__} is not JSON-safe.",
    )


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _require_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or value == "":
        raise StoreError("VALIDATION_FAILED", f"{field} must be a non-empty string.")
    return value


def _primary_role(roles: list[str]) -> str:
    best = "viewer"
    for role in roles:
        if _ROLE_RANK.get(role, 0) > _ROLE_RANK.get(best, 0):
            best = role
    return best


def _validate_tenant_id(tenant_id: Any) -> str:
    if (
        not isinstance(tenant_id, str)
        or not _TENANT_RE.match(tenant_id)
        or ".." in tenant_id
    ):
        raise StoreError(
            "VALIDATION_FAILED",
            "tenant_id must match [A-Za-z0-9][A-Za-z0-9_.-]{0,127} without '..'.",
        )
    return tenant_id


def _validate_roles(roles: Any) -> list[str]:
    if roles is None:
        raise StoreError("VALIDATION_FAILED", "roles is required.")
    if isinstance(roles, str):
        roles = [roles]
    if not isinstance(roles, (list, tuple)) or not roles:
        raise StoreError("VALIDATION_FAILED", "roles must be a non-empty list.")
    out: list[str] = []
    for role in roles:
        if role not in _ROLE_RANK:
            raise StoreError("VALIDATION_FAILED", f"Unknown role '{role}'.")
        if role not in out:
            out.append(role)
    return out


def _principal_parts(principal: Any) -> tuple[str, str, list[str]]:
    """Extract (tenant_id, actor_id, roles) or raise UNAUTHENTICATED."""
    if not isinstance(principal, dict):
        raise StoreError("UNAUTHENTICATED", "A valid principal is required.")
    tenant_id = principal.get("tenant_id")
    actor_id = principal.get("actor_id")
    if not isinstance(tenant_id, str) or not tenant_id:
        raise StoreError("UNAUTHENTICATED", "Principal has no tenant_id.")
    if not isinstance(actor_id, str) or not actor_id:
        raise StoreError("UNAUTHENTICATED", "Principal has no actor_id.")
    roles_raw = principal.get("roles")
    if roles_raw is None and principal.get("role") is not None:
        roles_raw = [principal.get("role")]
    if isinstance(roles_raw, str):
        roles_raw = [roles_raw]
    if not isinstance(roles_raw, (list, tuple)) or not roles_raw:
        raise StoreError("UNAUTHENTICATED", "Principal has no roles.")
    roles = [r for r in roles_raw if isinstance(r, str) and r in _ROLE_RANK]
    if not roles:
        raise StoreError("UNAUTHENTICATED", "Principal roles are not recognized.")
    return tenant_id, actor_id, roles


def _require_role(principal: Any, minimum: str) -> tuple[str, str, list[str]]:
    tenant_id, actor_id, roles = _principal_parts(principal)
    if max(_ROLE_RANK[r] for r in roles) < _ROLE_RANK[minimum]:
        raise StoreError("FORBIDDEN", f"This operation requires role '{minimum}' or above.")
    return tenant_id, actor_id, roles


def _validate_limit_offset(limit: Any, offset: Any) -> tuple[int, int]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= 100):
        raise StoreError("VALIDATION_FAILED", "limit must be an integer in 1..100.")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise StoreError("VALIDATION_FAILED", "offset must be a non-negative integer.")
    return limit, offset


_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenant_quotas (
    tenant_id TEXT PRIMARY KEY,
    queued_runs_max INTEGER NOT NULL,
    concurrent_running_max INTEGER NOT NULL,
    storage_bytes_max INTEGER NOT NULL,
    dataset_bytes_max INTEGER NOT NULL,
    retention_days INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    updated_by TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY,
    key_hash TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    roles_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked_at TEXT,
    last_used_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys(tenant_id);
CREATE TABLE IF NOT EXISTS datasets (
    dataset_version_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ready', 'tombstoned')),
    content_sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    row_count INTEGER NOT NULL,
    column_count INTEGER NOT NULL,
    columns_json TEXT NOT NULL,
    preview_json TEXT,
    metadata_json TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    deleted_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_datasets_tenant ON datasets(tenant_id, created_at);
CREATE INDEX IF NOT EXISTS idx_datasets_blob ON datasets(tenant_id, content_sha256);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    declaration_id TEXT NOT NULL UNIQUE,
    tenant_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN
        ('queued','running','cancelling','succeeded','failed','cancelled')),
    attempt_no INTEGER NOT NULL DEFAULT 0,
    attempt_token_hash TEXT,
    worker_id TEXT,
    lease_expires_at TEXT,
    lease_expires_epoch REAL,
    cancel_requested_at TEXT,
    dataset_version_id TEXT NOT NULL,
    model_variant_id TEXT NOT NULL,
    data_type TEXT NOT NULL,
    declaration_json TEXT NOT NULL,
    declaration_hash TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    tombstoned_at TEXT,
    error_json TEXT,
    result_payload_json TEXT,
    result_sha256 TEXT,
    sentinel_disposition TEXT,
    evidence_snapshot_id TEXT,
    evidence_hash TEXT,
    retries_run_id TEXT,
    replays_run_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_tenant_status
    ON runs(tenant_id, status, created_at);
CREATE TABLE IF NOT EXISTS idempotency (
    tenant_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    method TEXT NOT NULL,
    target TEXT NOT NULL,
    idem_key TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_epoch REAL NOT NULL,
    PRIMARY KEY (tenant_id, actor_id, method, target, idem_key)
);
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_id TEXT NOT NULL UNIQUE,
    tenant_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    action TEXT NOT NULL,
    run_id TEXT,
    target_refs_json TEXT NOT NULL,
    request_id TEXT,
    evidence_hash TEXT,
    prev_status TEXT,
    new_status TEXT,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_tenant ON audit(tenant_id, seq);
"""


class ReferenceStore:
    """Tenant-scoped SQLite reference store (see module docstring)."""

    def __init__(
        self,
        root: Path | str,
        *,
        clock: Callable[[], Any] | None = None,
        lease_seconds: float = 30,
        max_auto_attempts: int = 3,
        quotas: dict | None = None,
        argon2_time_cost: int | None = None,
        argon2_memory_cost: int | None = None,
        argon2_parallelism: int | None = None,
        busy_timeout_ms: int = 5000,
    ) -> None:
        """Open (creating if needed) the store rooted at ``root``.

        ``max_auto_attempts`` is the *total* claim budget per run
        (hosted §14.1: 1 initial claim + 2 automatic retries = 3 by
        default). Lease expiry / retryable failure requeues only while
        ``attempt_no < max_auto_attempts``; a claim at the budget limit
        that expires or fails retryably terminates the run as ``failed``.
        """
        if lease_seconds <= 0:
            raise StoreError("VALIDATION_FAILED", "lease_seconds must be positive.")
        if max_auto_attempts < 1:
            raise StoreError("VALIDATION_FAILED", "max_auto_attempts must be >= 1.")
        self._root = Path(root)
        self._state_dir = self._root / "state"
        self._blob_root = self._root / "blobs"
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._blob_root.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._lease_seconds = float(lease_seconds)
        self._max_auto_attempts = int(max_auto_attempts)
        self._constructor_quotas = _validate_quota_overrides(quotas) if quotas else {}
        hasher_kwargs: dict[str, Any] = {}
        if argon2_time_cost is not None:
            hasher_kwargs["time_cost"] = int(argon2_time_cost)
        if argon2_memory_cost is not None:
            hasher_kwargs["memory_cost"] = int(argon2_memory_cost)
        if argon2_parallelism is not None:
            hasher_kwargs["parallelism"] = int(argon2_parallelism)
        self._hasher = PasswordHasher(**hasher_kwargs)
        self._lock = threading.RLock()
        self._closed = False
        db_path = self._state_dir / "app.db"
        self._db_path = db_path
        self._conn = sqlite3.connect(
            str(db_path), check_same_thread=False, isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    def __enter__(self) -> "ReferenceStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise StoreError("STORE_CLOSED", "The store is closed.")

    # -- clock -------------------------------------------------------------

    def _now(self) -> tuple[float, str]:
        raw = self._clock() if self._clock is not None else datetime.now(timezone.utc)
        if isinstance(raw, datetime):
            dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
            epoch = dt.timestamp()
        elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
            epoch = float(raw)
        else:
            raise StoreError(
                "VALIDATION_FAILED",
                "clock must return a datetime or epoch seconds.",
            )
        dt = datetime.fromtimestamp(epoch, tz=timezone.utc)
        return epoch, dt.isoformat().replace("+00:00", "Z")

    def _iso(self, epoch: float) -> str:
        return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")

    # -- transactions ------------------------------------------------------

    def _txn(self):
        store = self

        class _Txn:
            def __enter__(self_inner):
                store._ensure_open()
                store._lock.acquire()
                try:
                    store._conn.execute("BEGIN IMMEDIATE")
                except BaseException:
                    store._lock.release()
                    raise
                return store._conn

            def __exit__(self_inner, exc_type, exc, tb):
                try:
                    if exc_type is None:
                        store._conn.execute("COMMIT")
                    else:
                        store._conn.execute("ROLLBACK")
                finally:
                    store._lock.release()
                return False

        return _Txn()

    # -- audit -------------------------------------------------------------

    def _audit(
        self, conn: sqlite3.Connection, *, tenant_id: str, actor_id: str,
        actor_role: str, action: str, run_id: str | None = None,
        target_refs: dict | None = None, request_id: str | None = None,
        evidence_hash: str | None = None, prev_status: str | None = None,
        new_status: str | None = None,
    ) -> str:
        _, now_iso = self._now()
        row = conn.execute(
            "SELECT entry_hash FROM audit WHERE tenant_id=? ORDER BY seq DESC LIMIT 1",
            (tenant_id,),
        ).fetchone()
        prev_hash = row["entry_hash"] if row else _GENESIS_HASH
        audit_id = _new_id("aud")
        refs = target_refs or {}
        entry = {
            "audit_id": audit_id, "tenant_id": tenant_id, "actor_id": actor_id,
            "actor_role": actor_role, "action": action, "run_id": run_id,
            "target_refs": refs, "request_id": request_id,
            "evidence_hash": evidence_hash, "prev_status": prev_status,
            "new_status": new_status, "prev_hash": prev_hash, "created_at": now_iso,
        }
        entry_hash = _sha256_text(prev_hash + _canonical_json(entry))
        conn.execute(
            "INSERT INTO audit (audit_id, tenant_id, actor_id, actor_role, action,"
            " run_id, target_refs_json, request_id, evidence_hash, prev_status,"
            " new_status, prev_hash, entry_hash, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                audit_id, tenant_id, actor_id, actor_role, action, run_id,
                _canonical_json(refs), request_id, evidence_hash, prev_status,
                new_status, prev_hash, entry_hash, now_iso,
            ),
        )
        return audit_id

    # -- quotas ------------------------------------------------------------

    def _quotas_for(self, conn: sqlite3.Connection, tenant_id: str) -> dict[str, int]:
        merged = dict(DEFAULT_QUOTAS)
        merged.update(self._constructor_quotas)
        row = conn.execute(
            "SELECT * FROM tenant_quotas WHERE tenant_id=?", (tenant_id,),
        ).fetchone()
        if row is not None:
            for key in DEFAULT_QUOTAS:
                merged[key] = int(row[key])
        return merged

    def get_quotas(self, principal: dict) -> dict[str, int]:
        tenant_id, _, _ = _principal_parts(principal)
        with self._lock:
            self._ensure_open()
            return self._quotas_for(self._conn, tenant_id)

    def set_tenant_quotas(
        self, principal: dict, *, queued_runs_max: int | None = None,
        concurrent_running_max: int | None = None,
        storage_bytes_max: int | None = None, dataset_bytes_max: int | None = None,
        retention_days: int | None = None, request_id: str | None = None,
    ) -> dict[str, int]:
        tenant_id, actor_id, roles = _require_role(principal, "tenant_admin")
        overrides = _validate_quota_overrides({
            k: v for k, v in {
                "queued_runs_max": queued_runs_max,
                "concurrent_running_max": concurrent_running_max,
                "storage_bytes_max": storage_bytes_max,
                "dataset_bytes_max": dataset_bytes_max,
                "retention_days": retention_days,
            }.items() if v is not None
        })
        with self._txn() as conn:
            current = self._quotas_for(conn, tenant_id)
            current.update(overrides)
            _, now_iso = self._now()
            conn.execute(
                "INSERT INTO tenant_quotas (tenant_id, queued_runs_max,"
                " concurrent_running_max, storage_bytes_max, dataset_bytes_max,"
                " retention_days, updated_at, updated_by)"
                " VALUES (?,?,?,?,?,?,?,?)"
                " ON CONFLICT(tenant_id) DO UPDATE SET"
                " queued_runs_max=excluded.queued_runs_max,"
                " concurrent_running_max=excluded.concurrent_running_max,"
                " storage_bytes_max=excluded.storage_bytes_max,"
                " dataset_bytes_max=excluded.dataset_bytes_max,"
                " retention_days=excluded.retention_days,"
                " updated_at=excluded.updated_at, updated_by=excluded.updated_by",
                (
                    tenant_id, current["queued_runs_max"],
                    current["concurrent_running_max"], current["storage_bytes_max"],
                    current["dataset_bytes_max"], current["retention_days"],
                    now_iso, actor_id,
                ),
            )
            self._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="quota.policy_changed",
                request_id=request_id,
                target_refs={"quotas": dict(current)},
            )
            return dict(current)

    # -- idempotency ---------------------------------------------------------

    def _idem_lookup(
        self, conn: sqlite3.Connection, *, tenant_id: str, actor_id: str,
        method: str, target: str, idem_key: str | None, payload: Any,
    ) -> tuple[dict | None, str | None]:
        """Return (stored_response, payload_hash); response None = proceed."""
        payload_hash = _sha256_text(_canonical_json(payload))
        if idem_key is None:
            return None, payload_hash
        _require_str(idem_key, "idempotency_key")
        now_epoch, _ = self._now()
        row = conn.execute(
            "SELECT * FROM idempotency WHERE tenant_id=? AND actor_id=?"
            " AND method=? AND target=? AND idem_key=?",
            (tenant_id, actor_id, method, target, idem_key),
        ).fetchone()
        if row is None:
            return None, payload_hash
        if now_epoch - float(row["created_epoch"]) > _IDEMPOTENCY_TTL_SECONDS:
            conn.execute(
                "DELETE FROM idempotency WHERE tenant_id=? AND actor_id=?"
                " AND method=? AND target=? AND idem_key=?",
                (tenant_id, actor_id, method, target, idem_key),
            )
            return None, payload_hash
        if not hmac.compare_digest(row["payload_sha256"], payload_hash):
            raise StoreError(
                "IDEMPOTENCY_CONFLICT",
                "Idempotency key was already used with a different payload.",
            )
        return json.loads(row["response_json"]), payload_hash

    def _idem_store(
        self, conn: sqlite3.Connection, *, tenant_id: str, actor_id: str,
        method: str, target: str, idem_key: str | None, payload_hash: str | None,
        response: dict,
    ) -> None:
        if idem_key is None or payload_hash is None:
            return
        now_epoch, _ = self._now()
        conn.execute(
            "INSERT INTO idempotency (tenant_id, actor_id, method, target,"
            " idem_key, payload_sha256, response_json, created_epoch)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (
                tenant_id, actor_id, method, target, idem_key, payload_hash,
                _canonical_json(response), now_epoch,
            ),
        )

    # -- auth ----------------------------------------------------------------

    def create_api_key(
        self, principal: dict | None, *, tenant_id: str, actor_id: str,
        roles: list[str], request_id: str | None = None,
    ) -> dict[str, Any]:
        tenant_id = _validate_tenant_id(tenant_id)
        actor_id = _require_str(actor_id, "actor_id")
        clean_roles = _validate_roles(roles)
        key_id = _new_id("key")
        secret = secrets.token_urlsafe(32)
        key_hash = self._hasher.hash(secret)
        with self._txn() as conn:
            if principal is None:
                count = conn.execute(
                    "SELECT COUNT(*) AS n FROM api_keys WHERE tenant_id=?",
                    (tenant_id,),
                ).fetchone()["n"]
                if count:
                    raise StoreError(
                        "BOOTSTRAP_CLOSED",
                        "Bootstrap is closed: the tenant already has keys.",
                    )
                audit_actor, audit_role = "bootstrap", "tenant_admin"
            else:
                p_tenant, p_actor, p_roles = _require_role(principal, "tenant_admin")
                if p_tenant != tenant_id:
                    raise StoreError(
                        "FORBIDDEN",
                        "tenant_admin may only issue keys for their own tenant.",
                    )
                audit_actor, audit_role = p_actor, _primary_role(p_roles)
            _, now_iso = self._now()
            conn.execute(
                "INSERT INTO api_keys (key_id, key_hash, tenant_id, actor_id,"
                " roles_json, created_at) VALUES (?,?,?,?,?,?)",
                (key_id, key_hash, tenant_id, actor_id, _canonical_json(clean_roles), now_iso),
            )
            self._audit(
                conn, tenant_id=tenant_id, actor_id=audit_actor, actor_role=audit_role,
                action="key.issued", request_id=request_id,
                target_refs={"key_id": key_id, "subject_actor_id": actor_id,
                             "roles": clean_roles},
            )
            return {
                "key_id": key_id,
                "api_key": f"{key_id}.{secret}",
                "tenant_id": tenant_id,
                "actor_id": actor_id,
                "roles": clean_roles,
                "created_at": now_iso,
            }

    def revoke_api_key(
        self, principal: dict, key_id: str, *, request_id: str | None = None,
    ) -> dict[str, Any]:
        tenant_id, actor_id, roles = _require_role(principal, "tenant_admin")
        key_id = _require_str(key_id, "key_id")
        with self._txn() as conn:
            row = conn.execute(
                "SELECT * FROM api_keys WHERE key_id=? AND tenant_id=?",
                (key_id, tenant_id),
            ).fetchone()
            if row is None:
                raise StoreError("NOT_FOUND", "API key not found.")
            if row["revoked_at"] is not None:
                return {
                    "key_id": key_id, "revoked": True,
                    "already_revoked": True, "revoked_at": row["revoked_at"],
                }
            _, now_iso = self._now()
            conn.execute(
                "UPDATE api_keys SET revoked_at=? WHERE key_id=?",
                (now_iso, key_id),
            )
            self._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="key.revoked",
                request_id=request_id, target_refs={"key_id": key_id},
            )
            return {"key_id": key_id, "revoked": True,
                    "already_revoked": False, "revoked_at": now_iso}

    def authenticate(self, api_key: str) -> dict[str, Any] | None:
        """Resolve a bearer key to a principal, or None (never raises)."""
        with self._lock:
            self._ensure_open()
            if not isinstance(api_key, str) or "." not in api_key:
                return None
            key_id, _, secret = api_key.partition(".")
            if not key_id or not secret:
                return None
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key_id=?", (key_id,),
            ).fetchone()
            if row is None or row["revoked_at"] is not None:
                return None
            try:
                ok = self._hasher.verify(row["key_hash"], secret)
            except (VerificationError, InvalidHashError):
                return None
            if not ok:
                return None
            _, now_iso = self._now()
            # Last-used touch: single autocommit UPDATE on the shared conn.
            self._conn.execute(
                "UPDATE api_keys SET last_used_at=? WHERE key_id=?",
                (now_iso, key_id),
            )
            return {
                "tenant_id": row["tenant_id"],
                "actor_id": row["actor_id"],
                "roles": json.loads(row["roles_json"]),
            }

    def session_info(self, principal: dict) -> dict[str, Any]:
        tenant_id, actor_id, roles = _principal_parts(principal)
        with self._lock:
            self._ensure_open()
            conn = self._conn
            quotas = self._quotas_for(conn, tenant_id)
            queued = conn.execute(
                "SELECT COUNT(*) AS n FROM runs WHERE tenant_id=?"
                " AND status='queued' AND tombstoned_at IS NULL",
                (tenant_id,),
            ).fetchone()["n"]
            running = conn.execute(
                "SELECT COUNT(*) AS n FROM runs WHERE tenant_id=?"
                " AND status IN ('running','cancelling') AND tombstoned_at IS NULL",
                (tenant_id,),
            ).fetchone()["n"]
            storage = self._storage_used(conn, tenant_id)
            return {
                "actor_id": actor_id,
                "tenant_id": tenant_id,
                "roles": list(roles),
                "mode": "live",
                "api_version": "v1",
                "quotas_summary": {
                    "queued_runs": int(queued),
                    "queued_runs_max": quotas["queued_runs_max"],
                    "running_runs": int(running),
                    "concurrent_running_max": quotas["concurrent_running_max"],
                    "storage_bytes_used": storage,
                    "storage_bytes_max": quotas["storage_bytes_max"],
                },
            }

    def health(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_open()
            try:
                self._conn.execute("SELECT 1").fetchone()
                ready = True
            except sqlite3.Error:
                ready = False
            return {
                "ready": ready, "mode": "live", "api_version": "v1",
                "database": "sqlite-wal",
            }

    # -- blobs ---------------------------------------------------------------

    def _blob_path(self, tenant_id: str, content_sha256: str) -> Path:
        return self._blob_root / tenant_id / content_sha256[:2] / content_sha256

    def _write_blob(self, tenant_id: str, content_sha256: str, content: bytes) -> None:
        path = self._blob_path(tenant_id, content_sha256)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(content)
        os.replace(tmp, path)

    def _maybe_unlink_blob(self, conn: sqlite3.Connection, tenant_id: str,
                           content_sha256: str) -> None:
        refs = conn.execute(
            "SELECT COUNT(*) AS n FROM datasets WHERE tenant_id=?"
            " AND content_sha256=? AND status='ready'",
            (tenant_id, content_sha256),
        ).fetchone()["n"]
        if refs == 0:
            try:
                self._blob_path(tenant_id, content_sha256).unlink(missing_ok=True)
            except OSError:
                pass

    def _storage_used(self, conn: sqlite3.Connection, tenant_id: str) -> int:
        row = conn.execute(
            "SELECT COALESCE(SUM(size_bytes),0) AS total FROM"
            " (SELECT DISTINCT content_sha256, size_bytes FROM datasets"
            "  WHERE tenant_id=? AND status='ready')",
            (tenant_id,),
        ).fetchone()
        return int(row["total"])

    # -- datasets --------------------------------------------------------------

    def put_dataset_version(
        self, principal: dict, *, content: bytes, headers: list[str],
        row_count: int, column_count: int | None = None,
        columns: list[dict] | None = None, preview: dict | None = None,
        metadata: dict | None = None, dataset_id: str | None = None,
        idempotency_key: str | None = None, request_id: str | None = None,
    ) -> dict[str, Any]:
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        if isinstance(content, (bytearray, memoryview)):
            content = bytes(content)
        if not isinstance(content, bytes):
            raise StoreError("VALIDATION_FAILED", "content must be bytes.")
        if not isinstance(headers, (list, tuple)) or not headers:
            raise StoreError("VALIDATION_FAILED", "headers must be a non-empty list.")
        clean_headers: list[str] = []
        seen: set[str] = set()
        for header in headers:
            if not isinstance(header, str) or header.strip() == "":
                raise StoreError("VALIDATION_FAILED", "headers must be non-blank strings.")
            trimmed = header.strip()
            if trimmed in seen:
                raise StoreError("VALIDATION_FAILED", f"Duplicate header '{trimmed}'.")
            seen.add(trimmed)
            clean_headers.append(trimmed)
        if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 0:
            raise StoreError("VALIDATION_FAILED", "row_count must be a non-negative integer.")
        if column_count is None:
            column_count = len(clean_headers)
        if column_count != len(clean_headers):
            raise StoreError(
                "VALIDATION_FAILED", "column_count must equal len(headers).",
            )
        clean_columns = (
            _json_safe_copy(columns, "columns") if columns is not None
            else [{"name": h} for h in clean_headers]
        )
        clean_preview = _json_safe_copy(preview, "preview") if preview is not None else None
        clean_metadata = _json_safe_copy(metadata, "metadata") if metadata is not None else {}
        if dataset_id is not None:
            dataset_id = _require_str(dataset_id, "dataset_id")
        content_sha256 = hashlib.sha256(content).hexdigest()
        payload = {
            "content_sha256": content_sha256, "headers": clean_headers,
            "row_count": row_count, "columns": clean_columns,
            "preview": clean_preview, "metadata": clean_metadata,
            "dataset_id": dataset_id,
        }
        with self._txn() as conn:
            stored, payload_hash = self._idem_lookup(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="put_dataset_version", target="datasets",
                idem_key=idempotency_key, payload=payload,
            )
            if stored is not None:
                return stored
            quotas = self._quotas_for(conn, tenant_id)
            if len(content) > quotas["dataset_bytes_max"]:
                raise StoreError(
                    "PAYLOAD_TOO_LARGE",
                    "Dataset exceeds the tenant upload size quota.",
                )
            already = conn.execute(
                "SELECT COUNT(*) AS n FROM datasets WHERE tenant_id=?"
                " AND content_sha256=? AND status='ready'",
                (tenant_id, content_sha256),
            ).fetchone()["n"]
            extra = 0 if already else len(content)
            if self._storage_used(conn, tenant_id) + extra > quotas["storage_bytes_max"]:
                raise StoreError(
                    "QUOTA_EXCEEDED", "Dataset would exceed the tenant storage quota.",
                )
            self._write_blob(tenant_id, content_sha256, content)
            _, now_iso = self._now()
            version_id = _new_id("dsv")
            ds_id = dataset_id or _new_id("ds")
            conn.execute(
                "INSERT INTO datasets (dataset_version_id, dataset_id, tenant_id,"
                " status, content_sha256, size_bytes, row_count, column_count,"
                " columns_json, preview_json, metadata_json, created_by, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    version_id, ds_id, tenant_id, "ready", content_sha256,
                    len(content), row_count, column_count,
                    _canonical_json(clean_columns),
                    _canonical_json(clean_preview) if clean_preview is not None else None,
                    _canonical_json(clean_metadata), actor_id, now_iso,
                ),
            )
            self._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="dataset.created",
                request_id=request_id,
                target_refs={"dataset_version_id": version_id, "dataset_id": ds_id,
                             "content_sha256": content_sha256,
                             "size_bytes": len(content), "row_count": row_count},
            )
            response = {
                "dataset_version_id": version_id,
                "dataset_id": ds_id,
                "tenant_id": tenant_id,
                "status": "ready",
                "content_sha256": content_sha256,
                "size_bytes": len(content),
                "row_count": row_count,
                "column_count": column_count,
                "columns": clean_columns,
                "preview": clean_preview,
                "metadata": clean_metadata,
                "created_by": actor_id,
                "created_at": now_iso,
            }
            self._idem_store(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="put_dataset_version", target="datasets",
                idem_key=idempotency_key, payload_hash=payload_hash,
                response=response,
            )
            return copy.deepcopy(response)

    def _dataset_row(self, conn: sqlite3.Connection, tenant_id: str,
                     dataset_version_id: str) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM datasets WHERE dataset_version_id=? AND tenant_id=?"
            " AND status='ready'",
            (dataset_version_id, tenant_id),
        ).fetchone()
        if row is None:
            raise StoreError("NOT_FOUND", "Dataset version not found.")
        return row

    @staticmethod
    def _dataset_projection(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "dataset_version_id": row["dataset_version_id"],
            "dataset_id": row["dataset_id"],
            "tenant_id": row["tenant_id"],
            "status": row["status"],
            "content_sha256": row["content_sha256"],
            "size_bytes": row["size_bytes"],
            "row_count": row["row_count"],
            "column_count": row["column_count"],
            "columns": json.loads(row["columns_json"]),
            "preview": json.loads(row["preview_json"]) if row["preview_json"] else None,
            "metadata": json.loads(row["metadata_json"]),
            "created_by": row["created_by"],
            "created_at": row["created_at"],
        }

    def get_dataset_version(self, principal: dict, dataset_version_id: str) -> dict[str, Any]:
        tenant_id, _, _ = _principal_parts(principal)
        dataset_version_id = _require_str(dataset_version_id, "dataset_version_id")
        with self._lock:
            self._ensure_open()
            return self._dataset_projection(
                self._dataset_row(self._conn, tenant_id, dataset_version_id)
            )

    def read_dataset_blob(self, principal: dict, dataset_version_id: str) -> bytes:
        tenant_id, _, _ = _principal_parts(principal)
        dataset_version_id = _require_str(dataset_version_id, "dataset_version_id")
        with self._lock:
            self._ensure_open()
            row = self._dataset_row(self._conn, tenant_id, dataset_version_id)
            path = self._blob_path(tenant_id, row["content_sha256"])
            if not path.exists():
                raise StoreError("BLOB_MISSING", "Dataset blob is missing.")
            return path.read_bytes()

    def list_dataset_versions(
        self, principal: dict, *, dataset_id: str | None = None,
        limit: int = 50, offset: int = 0,
    ) -> dict[str, Any]:
        tenant_id, _, _ = _principal_parts(principal)
        limit, offset = _validate_limit_offset(limit, offset)
        if dataset_id is not None:
            dataset_id = _require_str(dataset_id, "dataset_id")
        with self._lock:
            self._ensure_open()
            conn = self._conn
            where = "tenant_id=? AND status='ready'"
            params: list[Any] = [tenant_id]
            if dataset_id is not None:
                where += " AND dataset_id=?"
                params.append(dataset_id)
            total = conn.execute(
                f"SELECT COUNT(*) AS n FROM datasets WHERE {where}", params,
            ).fetchone()["n"]
            rows = conn.execute(
                f"SELECT * FROM datasets WHERE {where}"
                " ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            return {
                "items": [self._dataset_projection(r) for r in rows],
                "total": int(total), "limit": limit, "offset": offset,
            }

    def delete_dataset_version(
        self, principal: dict, dataset_version_id: str, *,
        idempotency_key: str | None = None, request_id: str | None = None,
    ) -> dict[str, Any]:
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        dataset_version_id = _require_str(dataset_version_id, "dataset_version_id")
        with self._txn() as conn:
            stored, payload_hash = self._idem_lookup(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="delete_dataset_version", target=dataset_version_id,
                idem_key=idempotency_key, payload={"dataset_version_id": dataset_version_id},
            )
            if stored is not None:
                return stored
            row = conn.execute(
                "SELECT * FROM datasets WHERE dataset_version_id=? AND tenant_id=?"
                " AND status='ready'",
                (dataset_version_id, tenant_id),
            ).fetchone()
            if row is None:
                raise StoreError("NOT_FOUND", "Dataset version not found.")
            in_use = conn.execute(
                "SELECT COUNT(*) AS n FROM runs WHERE tenant_id=?"
                " AND dataset_version_id=? AND tombstoned_at IS NULL"
                " AND status IN ('queued','running','cancelling')",
                (tenant_id, dataset_version_id),
            ).fetchone()["n"]
            if in_use:
                raise StoreError(
                    "DATASET_IN_USE",
                    "A non-terminal run references this dataset version.",
                )
            _, now_iso = self._now()
            conn.execute(
                "UPDATE datasets SET status='tombstoned', deleted_at=?,"
                " preview_json=NULL WHERE dataset_version_id=?",
                (now_iso, dataset_version_id),
            )
            # Redact row-level lineage of referencing runs: payloads are
            # purged, hashes (result/evidence) remain for provenance.
            conn.execute(
                "UPDATE runs SET result_payload_json=NULL WHERE tenant_id=?"
                " AND dataset_version_id=? AND result_payload_json IS NOT NULL",
                (tenant_id, dataset_version_id),
            )
            self._maybe_unlink_blob(conn, tenant_id, row["content_sha256"])
            self._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="dataset.deleted",
                request_id=request_id,
                target_refs={"dataset_version_id": dataset_version_id,
                             "content_sha256": row["content_sha256"]},
            )
            response = {
                "dataset_version_id": dataset_version_id,
                "tenant_id": tenant_id,
                "status": "tombstoned",
                "deleted_at": now_iso,
            }
            self._idem_store(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="delete_dataset_version", target=dataset_version_id,
                idem_key=idempotency_key, payload_hash=payload_hash,
                response=response,
            )
            return copy.deepcopy(response)

    # -- runs ------------------------------------------------------------------

    def _run_row(self, conn: sqlite3.Connection, tenant_id: str,
                 run_id: str) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM runs WHERE run_id=? AND tenant_id=?"
            " AND tombstoned_at IS NULL",
            (run_id, tenant_id),
        ).fetchone()
        if row is None:
            raise StoreError("NOT_FOUND", "Run not found.")
        return row

    @staticmethod
    def _run_projection(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": row["run_id"],
            "declaration_id": row["declaration_id"],
            "tenant_id": row["tenant_id"],
            "status": row["status"],
            "attempt_no": row["attempt_no"],
            "dataset_version_id": row["dataset_version_id"],
            "model_variant_id": row["model_variant_id"],
            "data_type": row["data_type"],
            "declaration": json.loads(row["declaration_json"]),
            "declaration_hash": row["declaration_hash"],
            "created_by": row["created_by"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "cancel_requested_at": row["cancel_requested_at"],
            "lease_expires_at": row["lease_expires_at"],
            "worker_id": row["worker_id"],
            "error": json.loads(row["error_json"]) if row["error_json"] else None,
            "sentinel_disposition": row["sentinel_disposition"],
            "evidence_snapshot_id": row["evidence_snapshot_id"],
            "evidence_hash": row["evidence_hash"],
            "result_payload": (
                json.loads(row["result_payload_json"])
                if row["result_payload_json"] else None
            ),
            "result_sha256": row["result_sha256"],
            "retries_run_id": row["retries_run_id"],
            "replays_run_id": row["replays_run_id"],
        }

    def _check_queued_quota(self, conn: sqlite3.Connection, tenant_id: str) -> None:
        quotas = self._quotas_for(conn, tenant_id)
        queued = conn.execute(
            "SELECT COUNT(*) AS n FROM runs WHERE tenant_id=?"
            " AND status='queued' AND tombstoned_at IS NULL",
            (tenant_id,),
        ).fetchone()["n"]
        if int(queued) >= quotas["queued_runs_max"]:
            raise StoreError(
                "QUOTA_EXCEEDED", "Tenant queued-run quota exceeded.",
            )

    def _insert_run(
        self, conn: sqlite3.Connection, *, tenant_id: str, actor_id: str,
        declaration: dict[str, Any], declaration_hash: str,
        retries_run_id: str | None, replays_run_id: str | None,
    ) -> sqlite3.Row:
        _, now_iso = self._now()
        run_id = _new_id("run")
        declaration_id = _new_id("dec")
        conn.execute(
            "INSERT INTO runs (run_id, declaration_id, tenant_id, status,"
            " dataset_version_id, model_variant_id, data_type, declaration_json,"
            " declaration_hash, created_by, created_at, retries_run_id,"
            " replays_run_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id, declaration_id, tenant_id, "queued",
                declaration["dataset_version_id"], declaration["model_variant_id"],
                declaration["data_type"], _canonical_json(declaration),
                declaration_hash, actor_id, now_iso, retries_run_id, replays_run_id,
            ),
        )
        return conn.execute(
            "SELECT * FROM runs WHERE run_id=?", (run_id,),
        ).fetchone()

    def create_run(
        self, principal: dict, *, declaration: dict,
        idempotency_key: str | None = None, request_id: str | None = None,
    ) -> dict[str, Any]:
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        if not isinstance(declaration, dict):
            raise StoreError("VALIDATION_FAILED", "declaration must be a mapping.")
        clean_decl = _json_safe_copy(declaration, "declaration")
        for field in ("dataset_version_id", "model_variant_id", "data_type"):
            _require_str(clean_decl.get(field), f"declaration.{field}")
        declaration_hash = _sha256_text(_canonical_json(clean_decl))
        with self._txn() as conn:
            stored, payload_hash = self._idem_lookup(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="create_run", target="runs",
                idem_key=idempotency_key, payload=clean_decl,
            )
            if stored is not None:
                return stored
            ds = conn.execute(
                "SELECT status FROM datasets WHERE dataset_version_id=?"
                " AND tenant_id=?",
                (clean_decl["dataset_version_id"], tenant_id),
            ).fetchone()
            if ds is None:
                raise StoreError("NOT_FOUND", "Dataset version not found.")
            if ds["status"] != "ready":
                raise StoreError(
                    "DATASET_DELETED", "Dataset version has been deleted.",
                )
            self._check_queued_quota(conn, tenant_id)
            row = self._insert_run(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                declaration=clean_decl, declaration_hash=declaration_hash,
                retries_run_id=None, replays_run_id=None,
            )
            self._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="run.created",
                run_id=row["run_id"], request_id=request_id,
                new_status="queued",
                target_refs={"declaration_id": row["declaration_id"],
                             "declaration_hash": declaration_hash,
                             "dataset_version_id": row["dataset_version_id"]},
            )
            response = self._run_projection(row)
            self._idem_store(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="create_run", target="runs",
                idem_key=idempotency_key, payload_hash=payload_hash,
                response=response,
            )
            return copy.deepcopy(response)

    def get_run(self, principal: dict, run_id: str) -> dict[str, Any]:
        tenant_id, _, _ = _principal_parts(principal)
        run_id = _require_str(run_id, "run_id")
        with self._lock:
            self._ensure_open()
            return self._run_projection(self._run_row(self._conn, tenant_id, run_id))

    def list_runs(
        self, principal: dict, *, status: str | None = None,
        dataset_version_id: str | None = None, limit: int = 50, offset: int = 0,
    ) -> dict[str, Any]:
        tenant_id, _, _ = _principal_parts(principal)
        limit, offset = _validate_limit_offset(limit, offset)
        if status is not None and status not in (
            "queued", "running", "cancelling", *_TERMINAL,
        ):
            raise StoreError("VALIDATION_FAILED", f"Unknown run status '{status}'.")
        with self._lock:
            self._ensure_open()
            conn = self._conn
            where = "tenant_id=? AND tombstoned_at IS NULL"
            params: list[Any] = [tenant_id]
            if status is not None:
                where += " AND status=?"
                params.append(status)
            if dataset_version_id is not None:
                where += " AND dataset_version_id=?"
                params.append(_require_str(dataset_version_id, "dataset_version_id"))
            total = conn.execute(
                f"SELECT COUNT(*) AS n FROM runs WHERE {where}", params,
            ).fetchone()["n"]
            rows = conn.execute(
                f"SELECT * FROM runs WHERE {where}"
                " ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            return {
                "items": [self._run_projection(r) for r in rows],
                "total": int(total), "limit": limit, "offset": offset,
            }

    def cancel_run(
        self, principal: dict, run_id: str, *,
        idempotency_key: str | None = None, request_id: str | None = None,
    ) -> dict[str, Any]:
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        run_id = _require_str(run_id, "run_id")
        with self._txn() as conn:
            stored, payload_hash = self._idem_lookup(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="cancel_run", target=run_id,
                idem_key=idempotency_key, payload={"run_id": run_id},
            )
            if stored is not None:
                return stored
            row = self._run_row(conn, tenant_id, run_id)
            prev = row["status"]
            if prev in _TERMINAL:
                raise StoreError(
                    "ALREADY_TERMINAL",
                    f"Run is already terminal ({prev}).",
                )
            _, now_iso = self._now()
            if prev == "queued":
                conn.execute(
                    "UPDATE runs SET status='cancelled', cancel_requested_at=?,"
                    " finished_at=? WHERE run_id=? AND status='queued'",
                    (now_iso, now_iso, run_id),
                )
                new_status = "cancelled"
            elif prev == "running":
                conn.execute(
                    "UPDATE runs SET status='cancelling', cancel_requested_at=?"
                    " WHERE run_id=? AND status='running'",
                    (now_iso, run_id),
                )
                new_status = "cancelling"
            else:  # already cancelling: report current state, no new CAS
                new_status = "cancelling"
            if prev != "cancelling":
                self._audit(
                    conn, tenant_id=tenant_id, actor_id=actor_id,
                    actor_role=_primary_role(roles),
                    action="run.cancel_requested",
                    run_id=run_id, request_id=request_id,
                    prev_status=prev, new_status=new_status,
                )
            if new_status == "cancelled":
                self._audit(
                    conn, tenant_id=tenant_id, actor_id=actor_id,
                    actor_role=_primary_role(roles), action="run.cancelled",
                    run_id=run_id, request_id=request_id,
                    prev_status=prev, new_status="cancelled",
                )
            response = self._run_projection(
                conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            )
            self._idem_store(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="cancel_run", target=run_id,
                idem_key=idempotency_key, payload_hash=payload_hash,
                response=response,
            )
            return copy.deepcopy(response)

    def _spawn_from(
        self, conn: sqlite3.Connection, *, tenant_id: str, actor_id: str,
        roles: list[str], source: sqlite3.Row, action: str,
        retries_run_id: str | None, replays_run_id: str | None,
        request_id: str | None,
    ) -> dict[str, Any]:
        declaration = json.loads(source["declaration_json"])
        row = self._insert_run(
            conn, tenant_id=tenant_id, actor_id=actor_id,
            declaration=declaration,
            declaration_hash=source["declaration_hash"],
            retries_run_id=retries_run_id, replays_run_id=replays_run_id,
        )
        self._audit(
            conn, tenant_id=tenant_id, actor_id=actor_id,
            actor_role=_primary_role(roles), action=action,
            run_id=row["run_id"], request_id=request_id, new_status="queued",
            target_refs={"source_run_id": source["run_id"],
                         "declaration_hash": source["declaration_hash"]},
        )
        return self._run_projection(row)

    def _require_source_dataset_ready(
        self, conn: sqlite3.Connection, tenant_id: str, source: sqlite3.Row,
    ) -> None:
        ds = conn.execute(
            "SELECT status FROM datasets WHERE dataset_version_id=?"
            " AND tenant_id=?",
            (source["dataset_version_id"], tenant_id),
        ).fetchone()
        if ds is None:
            raise StoreError("NOT_FOUND", "Dataset version not found.")
        if ds["status"] != "ready":
            raise StoreError("DATASET_DELETED", "Dataset version has been deleted.")

    def retry_run(
        self, principal: dict, run_id: str, *,
        idempotency_key: str | None = None, request_id: str | None = None,
    ) -> dict[str, Any]:
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        run_id = _require_str(run_id, "run_id")
        with self._txn() as conn:
            stored, payload_hash = self._idem_lookup(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="retry_run", target=run_id,
                idem_key=idempotency_key, payload={"run_id": run_id},
            )
            if stored is not None:
                return stored
            source = self._run_row(conn, tenant_id, run_id)
            if source["status"] != "failed":
                raise StoreError(
                    "NOT_RETRYABLE",
                    "Only a failed run can be retried.",
                )
            self._require_source_dataset_ready(conn, tenant_id, source)
            self._check_queued_quota(conn, tenant_id)
            response = self._spawn_from(
                conn, tenant_id=tenant_id, actor_id=actor_id, roles=roles,
                source=source, action="run.retried",
                retries_run_id=run_id, replays_run_id=None,
                request_id=request_id,
            )
            self._idem_store(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="retry_run", target=run_id,
                idem_key=idempotency_key, payload_hash=payload_hash,
                response=response,
            )
            return copy.deepcopy(response)

    def replay_run(
        self, principal: dict, run_id: str, *,
        idempotency_key: str | None = None, request_id: str | None = None,
    ) -> dict[str, Any]:
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        run_id = _require_str(run_id, "run_id")
        with self._txn() as conn:
            stored, payload_hash = self._idem_lookup(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="replay_run", target=run_id,
                idem_key=idempotency_key, payload={"run_id": run_id},
            )
            if stored is not None:
                return stored
            source = self._run_row(conn, tenant_id, run_id)
            if source["status"] not in _TERMINAL:
                raise StoreError(
                    "RUN_NOT_TERMINAL",
                    "Only a terminal run can be replayed.",
                )
            self._require_source_dataset_ready(conn, tenant_id, source)
            self._check_queued_quota(conn, tenant_id)
            response = self._spawn_from(
                conn, tenant_id=tenant_id, actor_id=actor_id, roles=roles,
                source=source, action="run.replayed",
                retries_run_id=None, replays_run_id=run_id,
                request_id=request_id,
            )
            self._idem_store(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="replay_run", target=run_id,
                idem_key=idempotency_key, payload_hash=payload_hash,
                response=response,
            )
            return copy.deepcopy(response)

    def delete_run(
        self, principal: dict, run_id: str, *,
        idempotency_key: str | None = None, request_id: str | None = None,
    ) -> dict[str, Any]:
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        run_id = _require_str(run_id, "run_id")
        with self._txn() as conn:
            stored, payload_hash = self._idem_lookup(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="delete_run", target=run_id,
                idem_key=idempotency_key, payload={"run_id": run_id},
            )
            if stored is not None:
                return stored
            row = self._run_row(conn, tenant_id, run_id)
            if row["status"] not in _TERMINAL:
                raise StoreError(
                    "RUN_NOT_TERMINAL",
                    "Only a terminal run can be deleted.",
                )
            _, now_iso = self._now()
            conn.execute(
                "UPDATE runs SET tombstoned_at=?, result_payload_json=NULL,"
                " error_json=NULL WHERE run_id=?",
                (now_iso, run_id),
            )
            self._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="run.deleted",
                run_id=run_id, request_id=request_id,
                prev_status=row["status"], new_status="tombstoned",
                evidence_hash=row["evidence_hash"],
                target_refs={"result_sha256": row["result_sha256"]},
            )
            response = {
                "run_id": run_id, "tenant_id": tenant_id,
                "status": "tombstoned", "tombstoned_at": now_iso,
            }
            self._idem_store(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="delete_run", target=run_id,
                idem_key=idempotency_key, payload_hash=payload_hash,
                response=response,
            )
            return copy.deepcopy(response)

    # -- worker / job surface ---------------------------------------------------

    def _token_matches(self, row: sqlite3.Row, attempt_token: Any) -> bool:
        stored = row["attempt_token_hash"]
        if not stored or not isinstance(attempt_token, str) or not attempt_token:
            return False
        candidate = hashlib.sha256(attempt_token.encode("utf-8")).hexdigest()
        return hmac.compare_digest(stored, candidate)

    def _lease_fresh(self, row: sqlite3.Row) -> bool:
        if row["lease_expires_epoch"] is None:
            return False
        now_epoch, _ = self._now()
        return float(row["lease_expires_epoch"]) >= now_epoch

    def claim_next_job(
        self, worker_id: str, *, tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        worker_id = _require_str(worker_id, "worker_id")
        if tenant_id is not None:
            tenant_id = _validate_tenant_id(tenant_id)
        with self._txn() as conn:
            self._reap_locked(conn, worker_id)
            query = (
                "SELECT * FROM runs WHERE status='queued'"
                " AND tombstoned_at IS NULL"
            )
            params: list[Any] = []
            if tenant_id is not None:
                query += " AND tenant_id=?"
                params.append(tenant_id)
            query += " ORDER BY created_at ASC, rowid ASC"
            candidates = conn.execute(query, params).fetchall()
            chosen: sqlite3.Row | None = None
            for cand in candidates:
                quotas = self._quotas_for(conn, cand["tenant_id"])
                running = conn.execute(
                    "SELECT COUNT(*) AS n FROM runs WHERE tenant_id=?"
                    " AND status IN ('running','cancelling')",
                    (cand["tenant_id"],),
                ).fetchone()["n"]
                if int(running) < quotas["concurrent_running_max"]:
                    chosen = cand
                    break
            if chosen is None:
                return None
            now_epoch, now_iso = self._now()
            lease_epoch = now_epoch + self._lease_seconds
            token = _new_id("att")
            token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
            cur = conn.execute(
                "UPDATE runs SET status='running', attempt_no=attempt_no+1,"
                " attempt_token_hash=?, worker_id=?, lease_expires_at=?,"
                " lease_expires_epoch=?, started_at=COALESCE(started_at, ?)"
                " WHERE run_id=? AND status='queued'",
                (token_hash, worker_id, self._iso(lease_epoch), lease_epoch,
                 now_iso, chosen["run_id"]),
            )
            if cur.rowcount != 1:
                return None
            fresh = conn.execute(
                "SELECT * FROM runs WHERE run_id=?", (chosen["run_id"],),
            ).fetchone()
            self._audit(
                conn, tenant_id=fresh["tenant_id"], actor_id=worker_id,
                actor_role="worker", action="run.claimed",
                run_id=fresh["run_id"], prev_status="queued",
                new_status="running",
                target_refs={"attempt_no": fresh["attempt_no"]},
            )
            return {
                "run_id": fresh["run_id"],
                "tenant_id": fresh["tenant_id"],
                "attempt_no": fresh["attempt_no"],
                "attempt_token": token,
                "lease_expires_at": fresh["lease_expires_at"],
                "worker_id": worker_id,
                "declaration": json.loads(fresh["declaration_json"]),
                "declaration_hash": fresh["declaration_hash"],
                "dataset_version_id": fresh["dataset_version_id"],
                "model_variant_id": fresh["model_variant_id"],
                "data_type": fresh["data_type"],
                "status": "running",
            }

    def heartbeat(
        self, run_id: str, attempt_token: str, *,
        worker_id: str | None = None, extend_seconds: float | None = None,
    ) -> dict[str, Any]:
        run_id = _require_str(run_id, "run_id")
        extend = self._lease_seconds if extend_seconds is None else float(extend_seconds)
        if extend <= 0:
            raise StoreError("VALIDATION_FAILED", "extend_seconds must be positive.")
        with self._txn() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id=? AND tombstoned_at IS NULL",
                (run_id,),
            ).fetchone()
            if row is None:
                return {"extended": False, "cancel_requested": False,
                        "status": None, "lease_expires_at": None}
            cancel_requested = row["cancel_requested_at"] is not None
            if (
                row["status"] != "running"
                or not self._token_matches(row, attempt_token)
                or not self._lease_fresh(row)
            ):
                return {
                    "extended": False,
                    "cancel_requested": cancel_requested,
                    "status": row["status"],
                    "lease_expires_at": row["lease_expires_at"],
                }
            now_epoch, _ = self._now()
            lease_epoch = now_epoch + extend
            if worker_id is not None and row["worker_id"] not in (None, worker_id):
                return {
                    "extended": False,
                    "cancel_requested": cancel_requested,
                    "status": row["status"],
                    "lease_expires_at": row["lease_expires_at"],
                }
            conn.execute(
                "UPDATE runs SET lease_expires_at=?, lease_expires_epoch=?"
                " WHERE run_id=? AND status='running'",
                (self._iso(lease_epoch), lease_epoch, run_id),
            )
            return {
                "extended": True,
                "cancel_requested": cancel_requested,
                "status": "running",
                "lease_expires_at": self._iso(lease_epoch),
            }

    def load_attempt_inputs(self, run_id: str, attempt_token: str) -> dict[str, Any]:
        run_id = _require_str(run_id, "run_id")
        with self._lock:
            self._ensure_open()
            conn = self._conn
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id=? AND tombstoned_at IS NULL",
                (run_id,),
            ).fetchone()
            if (
                row is None
                or row["status"] != "running"
                or not self._token_matches(row, attempt_token)
                or not self._lease_fresh(row)
            ):
                raise StoreError(
                    "FENCED", "Attempt token is stale, expired, or unknown.",
                )
            ds = conn.execute(
                "SELECT * FROM datasets WHERE dataset_version_id=?"
                " AND tenant_id=? AND status='ready'",
                (row["dataset_version_id"], row["tenant_id"]),
            ).fetchone()
            if ds is None:
                raise StoreError("DATASET_DELETED", "Dataset version is not available.")
            path = self._blob_path(row["tenant_id"], ds["content_sha256"])
            if not path.exists():
                raise StoreError("BLOB_MISSING", "Dataset blob is missing.")
            return {
                "run_id": row["run_id"],
                "tenant_id": row["tenant_id"],
                "run_requester_id": row["created_by"],
                "attempt_no": row["attempt_no"],
                "declaration": json.loads(row["declaration_json"]),
                "declaration_hash": row["declaration_hash"],
                "dataset_version_id": row["dataset_version_id"],
                # Exact blob hash + the upload's parse metadata (declared
                # encoding / decimal separator / missing-value and date
                # declarations) so the worker can replay intake faithfully
                # (hosted §8.1-8.2, §10.2 step 4).
                "content_sha256": ds["content_sha256"],
                "metadata": json.loads(ds["metadata_json"]),
                "columns": json.loads(ds["columns_json"]),
                "content": path.read_bytes(),
            }

    def _fenced_write(
        self, conn: sqlite3.Connection, row: sqlite3.Row, *,
        worker_id: str | None, request_id: str | None, action_after_cancel: bool,
    ) -> None:
        action = (
            "run.write_rejected_after_cancel" if action_after_cancel
            else "run.write_rejected_fenced"
        )
        self._audit(
            conn, tenant_id=row["tenant_id"],
            actor_id=worker_id or row["worker_id"] or "worker",
            actor_role="worker", action=action, run_id=row["run_id"],
            request_id=request_id, new_status=row["status"],
            target_refs={"attempt_no": row["attempt_no"]},
        )

    def complete_job(
        self, run_id: str, attempt_token: str, *, payload: dict,
        worker_id: str | None = None, request_id: str | None = None,
    ) -> bool:
        run_id = _require_str(run_id, "run_id")
        if not isinstance(payload, dict):
            raise StoreError("VALIDATION_FAILED", "payload must be a mapping.")
        clean_payload = _json_safe_copy(payload, "payload")
        payload_canonical = _canonical_json(clean_payload)
        result_sha256 = _sha256_text(payload_canonical)
        with self._txn() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id=? AND tombstoned_at IS NULL",
                (run_id,),
            ).fetchone()
            if row is None:
                return False
            fenced = (
                row["status"] != "running"
                or row["cancel_requested_at"] is not None
                or not self._token_matches(row, attempt_token)
                or not self._lease_fresh(row)
            )
            if fenced:
                self._fenced_write(
                    conn, row, worker_id=worker_id, request_id=request_id,
                    action_after_cancel=row["status"] == "cancelling"
                    or row["cancel_requested_at"] is not None,
                )
                return False
            decision = clean_payload.get("sentinel_decision")
            disposition = None
            snapshot_id = clean_payload.get("evidence_snapshot_id")
            if isinstance(decision, dict):
                disposition = (
                    decision.get("run_disposition") or decision.get("disposition")
                )
                if snapshot_id is None:
                    snapshot_id = decision.get("evidence_snapshot_id")
            if disposition is not None and not isinstance(disposition, str):
                disposition = str(disposition)
            evidence_hash = clean_payload.get("evidence_hash")
            if not isinstance(evidence_hash, str) or not evidence_hash:
                evidence_hash = _sha256_text(_canonical_json({
                    "iterations": clean_payload.get("iterations"),
                    "sentinel_decision": decision,
                }))
            _, now_iso = self._now()
            cur = conn.execute(
                "UPDATE runs SET status='succeeded', finished_at=?,"
                " attempt_token_hash=NULL, lease_expires_at=NULL,"
                " lease_expires_epoch=NULL, result_payload_json=?,"
                " result_sha256=?, sentinel_disposition=?,"
                " evidence_snapshot_id=?, evidence_hash=?"
                " WHERE run_id=? AND status='running'"
                " AND attempt_token_hash=? AND cancel_requested_at IS NULL",
                (
                    now_iso, payload_canonical, result_sha256, disposition,
                    snapshot_id if isinstance(snapshot_id, str) else None,
                    evidence_hash, run_id, row["attempt_token_hash"],
                ),
            )
            if cur.rowcount != 1:
                self._fenced_write(
                    conn, row, worker_id=worker_id, request_id=request_id,
                    action_after_cancel=True,
                )
                return False
            self._audit(
                conn, tenant_id=row["tenant_id"],
                actor_id=worker_id or row["worker_id"] or "worker",
                actor_role="worker", action="run.succeeded", run_id=run_id,
                request_id=request_id, evidence_hash=evidence_hash,
                prev_status="running", new_status="succeeded",
                target_refs={"result_sha256": result_sha256,
                             "attempt_no": row["attempt_no"]},
            )
            return True

    def _normalize_error(self, error: Any) -> dict[str, Any]:
        if isinstance(error, str):
            return {"code": "WORKER_ERROR", "message": error[:_MAX_ERROR_CHARS]}
        if isinstance(error, dict):
            clean = _json_safe_copy(error, "error")
            message = clean.get("message")
            if isinstance(message, str) and len(message) > _MAX_ERROR_CHARS:
                clean["message"] = message[:_MAX_ERROR_CHARS]
            return clean
        raise StoreError("VALIDATION_FAILED", "error must be a mapping or string.")

    def fail_job(
        self, run_id: str, attempt_token: str, *, error: Any,
        retryable: bool = False, worker_id: str | None = None,
        request_id: str | None = None,
    ) -> bool:
        run_id = _require_str(run_id, "run_id")
        clean_error = self._normalize_error(error)
        with self._txn() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id=? AND tombstoned_at IS NULL",
                (run_id,),
            ).fetchone()
            if row is None:
                return False
            if (
                row["status"] != "running"
                or not self._token_matches(row, attempt_token)
                or not self._lease_fresh(row)
            ):
                self._fenced_write(
                    conn, row, worker_id=worker_id, request_id=request_id,
                    action_after_cancel=row["status"] == "cancelling",
                )
                return False
            _, now_iso = self._now()
            requeue = bool(retryable) and row["attempt_no"] < self._max_auto_attempts
            if requeue:
                conn.execute(
                    "UPDATE runs SET status='queued', attempt_token_hash=NULL,"
                    " lease_expires_at=NULL, lease_expires_epoch=NULL,"
                    " worker_id=NULL, error_json=? WHERE run_id=?"
                    " AND status='running'",
                    (_canonical_json(clean_error), run_id),
                )
                self._audit(
                    conn, tenant_id=row["tenant_id"],
                    actor_id=worker_id or row["worker_id"] or "worker",
                    actor_role="worker", action="run.requeued", run_id=run_id,
                    request_id=request_id, prev_status="running",
                    new_status="queued",
                    target_refs={"attempt_no": row["attempt_no"],
                                 "error_code": str(clean_error.get("code", ""))},
                )
                return True
            conn.execute(
                "UPDATE runs SET status='failed', finished_at=?,"
                " attempt_token_hash=NULL, lease_expires_at=NULL,"
                " lease_expires_epoch=NULL, error_json=? WHERE run_id=?"
                " AND status='running'",
                (now_iso, _canonical_json(clean_error), run_id),
            )
            self._audit(
                conn, tenant_id=row["tenant_id"],
                actor_id=worker_id or row["worker_id"] or "worker",
                actor_role="worker", action="run.failed", run_id=run_id,
                request_id=request_id, prev_status="running",
                new_status="failed",
                target_refs={"attempt_no": row["attempt_no"],
                             "error_code": str(clean_error.get("code", ""))},
            )
            return True

    def requeue_job(
        self, run_id: str, attempt_token: str, *,
        reason: str = "worker_requeue", worker_id: str | None = None,
        request_id: str | None = None,
    ) -> bool:
        run_id = _require_str(run_id, "run_id")
        reason = _require_str(reason, "reason")[:200]
        with self._txn() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id=? AND tombstoned_at IS NULL",
                (run_id,),
            ).fetchone()
            if row is None:
                return False
            if (
                row["status"] != "running"
                or not self._token_matches(row, attempt_token)
                or not self._lease_fresh(row)
            ):
                self._fenced_write(
                    conn, row, worker_id=worker_id, request_id=request_id,
                    action_after_cancel=row["status"] == "cancelling",
                )
                return False
            _, now_iso = self._now()
            exhausted = row["attempt_no"] >= self._max_auto_attempts
            if exhausted:
                error = {"code": "AUTO_RETRY_BUDGET_EXHAUSTED", "message": reason}
                conn.execute(
                    "UPDATE runs SET status='failed', finished_at=?,"
                    " attempt_token_hash=NULL, lease_expires_at=NULL,"
                    " lease_expires_epoch=NULL, error_json=? WHERE run_id=?"
                    " AND status='running'",
                    (now_iso, _canonical_json(error), run_id),
                )
                self._audit(
                    conn, tenant_id=row["tenant_id"],
                    actor_id=worker_id or row["worker_id"] or "worker",
                    actor_role="worker", action="run.failed", run_id=run_id,
                    request_id=request_id, prev_status="running",
                    new_status="failed",
                    target_refs={"attempt_no": row["attempt_no"], "reason": reason},
                )
                return True
            conn.execute(
                "UPDATE runs SET status='queued', attempt_token_hash=NULL,"
                " lease_expires_at=NULL, lease_expires_epoch=NULL,"
                " worker_id=NULL WHERE run_id=? AND status='running'",
                (run_id,),
            )
            self._audit(
                conn, tenant_id=row["tenant_id"],
                actor_id=worker_id or row["worker_id"] or "worker",
                actor_role="worker", action="run.requeued", run_id=run_id,
                request_id=request_id, prev_status="running", new_status="queued",
                target_refs={"attempt_no": row["attempt_no"], "reason": reason},
            )
            return True

    def acknowledge_cancel(
        self, run_id: str, attempt_token: str, *,
        worker_id: str | None = None, request_id: str | None = None,
    ) -> bool:
        run_id = _require_str(run_id, "run_id")
        with self._txn() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id=? AND tombstoned_at IS NULL",
                (run_id,),
            ).fetchone()
            if row is None:
                return False
            if row["status"] != "cancelling" or not self._token_matches(
                row, attempt_token,
            ):
                self._fenced_write(
                    conn, row, worker_id=worker_id, request_id=request_id,
                    action_after_cancel=row["status"] == "cancelling",
                )
                return False
            _, now_iso = self._now()
            cur = conn.execute(
                "UPDATE runs SET status='cancelled', finished_at=?,"
                " attempt_token_hash=NULL, lease_expires_at=NULL,"
                " lease_expires_epoch=NULL WHERE run_id=?"
                " AND status='cancelling' AND attempt_token_hash=?",
                (now_iso, run_id, row["attempt_token_hash"]),
            )
            if cur.rowcount != 1:
                return False
            self._audit(
                conn, tenant_id=row["tenant_id"],
                actor_id=worker_id or row["worker_id"] or "worker",
                actor_role="worker", action="run.cancelled", run_id=run_id,
                request_id=request_id, prev_status="cancelling",
                new_status="cancelled",
                target_refs={"attempt_no": row["attempt_no"]},
            )
            return True

    def _reap_locked(self, conn: sqlite3.Connection, worker_id: str) -> list[dict[str, Any]]:
        now_epoch, now_iso = self._now()
        rows = conn.execute(
            "SELECT * FROM runs WHERE status IN ('running','cancelling')"
            " AND lease_expires_epoch IS NOT NULL AND lease_expires_epoch < ?"
            " AND tombstoned_at IS NULL ORDER BY rowid ASC",
            (now_epoch,),
        ).fetchall()
        outcomes: list[dict[str, Any]] = []
        for row in rows:
            if row["status"] == "cancelling":
                conn.execute(
                    "UPDATE runs SET status='cancelled', finished_at=?,"
                    " attempt_token_hash=NULL, lease_expires_at=NULL,"
                    " lease_expires_epoch=NULL WHERE run_id=?"
                    " AND status='cancelling'",
                    (now_iso, row["run_id"]),
                )
                self._audit(
                    conn, tenant_id=row["tenant_id"], actor_id=worker_id,
                    actor_role="worker", action="run.cancelled",
                    run_id=row["run_id"], prev_status="cancelling",
                    new_status="cancelled",
                    target_refs={"attempt_no": row["attempt_no"],
                                 "reason": "lease_expired_during_cancelling"},
                )
                outcomes.append({"run_id": row["run_id"],
                                 "tenant_id": row["tenant_id"],
                                 "outcome": "cancelled",
                                 "attempt_no": row["attempt_no"]})
                continue
            exhausted = row["attempt_no"] >= self._max_auto_attempts
            if exhausted:
                error = {"code": "LEASE_EXPIRED",
                         "message": "Worker lease expired; auto-retry budget exhausted."}
                conn.execute(
                    "UPDATE runs SET status='failed', finished_at=?,"
                    " attempt_token_hash=NULL, lease_expires_at=NULL,"
                    " lease_expires_epoch=NULL, error_json=? WHERE run_id=?"
                    " AND status='running'",
                    (now_iso, _canonical_json(error), row["run_id"]),
                )
                self._audit(
                    conn, tenant_id=row["tenant_id"], actor_id=worker_id,
                    actor_role="worker", action="run.failed",
                    run_id=row["run_id"], prev_status="running",
                    new_status="failed",
                    target_refs={"attempt_no": row["attempt_no"],
                                 "reason": "lease_expired"},
                )
                outcomes.append({"run_id": row["run_id"],
                                 "tenant_id": row["tenant_id"],
                                 "outcome": "failed",
                                 "attempt_no": row["attempt_no"]})
            else:
                conn.execute(
                    "UPDATE runs SET status='queued', attempt_token_hash=NULL,"
                    " lease_expires_at=NULL, lease_expires_epoch=NULL,"
                    " worker_id=NULL WHERE run_id=? AND status='running'",
                    (row["run_id"],),
                )
                self._audit(
                    conn, tenant_id=row["tenant_id"], actor_id=worker_id,
                    actor_role="worker", action="run.lease_expired",
                    run_id=row["run_id"], prev_status="running",
                    new_status="queued",
                    target_refs={"attempt_no": row["attempt_no"]},
                )
                outcomes.append({"run_id": row["run_id"],
                                 "tenant_id": row["tenant_id"],
                                 "outcome": "requeued",
                                 "attempt_no": row["attempt_no"]})
        return outcomes

    def reap_expired_leases(self, *, worker_id: str | None = None) -> list[dict[str, Any]]:
        worker_id = worker_id or "supervisor"
        with self._txn() as conn:
            return self._reap_locked(conn, worker_id)

    # -- audit listing / verification / purge -----------------------------------

    def list_audit(
        self, principal: dict, *, run_id: str | None = None,
        limit: int = 50, offset: int = 0,
    ) -> dict[str, Any]:
        tenant_id, _, _ = _principal_parts(principal)
        limit, offset = _validate_limit_offset(limit, offset)
        with self._lock:
            self._ensure_open()
            conn = self._conn
            where = "tenant_id=?"
            params: list[Any] = [tenant_id]
            if run_id is not None:
                where += " AND run_id=?"
                params.append(_require_str(run_id, "run_id"))
            total = conn.execute(
                f"SELECT COUNT(*) AS n FROM audit WHERE {where}", params,
            ).fetchone()["n"]
            rows = conn.execute(
                f"SELECT * FROM audit WHERE {where} ORDER BY seq ASC"
                " LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            items = []
            for r in rows:
                items.append({
                    "audit_id": r["audit_id"],
                    "tenant_id": r["tenant_id"],
                    "actor_id": r["actor_id"],
                    "actor_role": r["actor_role"],
                    "action": r["action"],
                    "run_id": r["run_id"],
                    "target_refs": json.loads(r["target_refs_json"]),
                    "request_id": r["request_id"],
                    "evidence_hash": r["evidence_hash"],
                    "prev_status": r["prev_status"],
                    "new_status": r["new_status"],
                    "prev_hash": r["prev_hash"],
                    "entry_hash": r["entry_hash"],
                    "created_at": r["created_at"],
                    "seq": r["seq"],
                })
            return {"items": items, "total": int(total),
                    "limit": limit, "offset": offset}

    def verify_audit_chain(self, principal: dict) -> dict[str, Any]:
        tenant_id, _, _ = _principal_parts(principal)
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT * FROM audit WHERE tenant_id=? ORDER BY seq ASC",
                (tenant_id,),
            ).fetchall()
            prev_hash = _GENESIS_HASH
            valid = True
            for r in rows:
                if r["prev_hash"] != prev_hash:
                    valid = False
                    break
                entry = {
                    "audit_id": r["audit_id"], "tenant_id": r["tenant_id"],
                    "actor_id": r["actor_id"], "actor_role": r["actor_role"],
                    "action": r["action"], "run_id": r["run_id"],
                    "target_refs": json.loads(r["target_refs_json"]),
                    "request_id": r["request_id"],
                    "evidence_hash": r["evidence_hash"],
                    "prev_status": r["prev_status"],
                    "new_status": r["new_status"],
                    "prev_hash": r["prev_hash"], "created_at": r["created_at"],
                }
                expected = _sha256_text(prev_hash + _canonical_json(entry))
                if not hmac.compare_digest(expected, r["entry_hash"]):
                    valid = False
                    break
                prev_hash = r["entry_hash"]
            return {
                "tenant_id": tenant_id,
                "entries": len(rows),
                "valid": valid,
                "head_hash": prev_hash,
            }

    def purge_tombstones(
        self, principal: dict, *, retention_days: int | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        tenant_id, actor_id, roles = _require_role(principal, "tenant_admin")
        with self._txn() as conn:
            quotas = self._quotas_for(conn, tenant_id)
            days = quotas["retention_days"] if retention_days is None else retention_days
            if isinstance(days, bool) or not isinstance(days, int) or days < 0:
                raise StoreError(
                    "VALIDATION_FAILED", "retention_days must be a non-negative integer.",
                )
            now_epoch, _ = self._now()
            cutoff_iso = self._iso(now_epoch - days * 86_400)
            ds_rows = conn.execute(
                "SELECT * FROM datasets WHERE tenant_id=?"
                " AND status='tombstoned' AND deleted_at < ?",
                (tenant_id, cutoff_iso),
            ).fetchall()
            shas = {r["content_sha256"] for r in ds_rows}
            conn.execute(
                "DELETE FROM datasets WHERE tenant_id=?"
                " AND status='tombstoned' AND deleted_at < ?",
                (tenant_id, cutoff_iso),
            )
            for sha in shas:
                self._maybe_unlink_blob(conn, tenant_id, sha)
            run_rows = conn.execute(
                "SELECT COUNT(*) AS n FROM runs WHERE tenant_id=?"
                " AND tombstoned_at IS NOT NULL AND tombstoned_at < ?",
                (tenant_id, cutoff_iso),
            ).fetchone()["n"]
            conn.execute(
                "DELETE FROM runs WHERE tenant_id=?"
                " AND tombstoned_at IS NOT NULL AND tombstoned_at < ?",
                (tenant_id, cutoff_iso),
            )
            self._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="retention.purged",
                request_id=request_id,
                target_refs={"datasets": len(ds_rows), "runs": int(run_rows),
                             "cutoff": cutoff_iso},
            )
            _, now_iso = self._now()
            return {
                "tenant_id": tenant_id,
                "purged_datasets": len(ds_rows),
                "purged_runs": int(run_rows),
                "cutoff": cutoff_iso,
                "purged_at": now_iso,
            }


def _validate_quota_overrides(overrides: dict | None) -> dict[str, int]:
    if not overrides:
        return {}
    out: dict[str, int] = {}
    for key, value in overrides.items():
        if key not in DEFAULT_QUOTAS:
            raise StoreError("VALIDATION_FAILED", f"Unknown quota '{key}'.")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise StoreError(
                "VALIDATION_FAILED", f"Quota '{key}' must be a non-negative integer.",
            )
        if key in ("queued_runs_max", "concurrent_running_max") and value < 1:
            raise StoreError(
                "VALIDATION_FAILED", f"Quota '{key}' must be at least 1.",
            )
        out[key] = value
    return out
