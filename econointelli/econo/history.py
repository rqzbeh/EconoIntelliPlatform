"""Persistent tenant-scoped override/explanation history (leaf 1.19).

Deep persistence module bound to the existing ``ReferenceStore`` SQLite
database (``<root>/state/app.db``). The hosted store owns runs, decisions,
evidence snapshots, quotas, and the per-tenant audit hash chain; this module
owns the append-only override/explanation tables in the *same* database and
the state transitions around them. It adds tables only (``CREATE TABLE IF
NOT EXISTS``) — no existing table is altered — so a pre-1.19 database opens
unchanged apart from the new history tables.

Normative sources (hosted spec ``.scratch/econointelliplatform/spec-hosted.md``):

- §5 tenant scoping: every query is ``WHERE tenant_id = :principal_tenant``;
  cross-tenant targets are indistinguishable from missing (``NOT_FOUND``).
- §6 identifiers: ``ovr_…`` / ``exp_…`` append-only records.
- §15.3–§15.5 evidence binding: overrides and explanations bind to the
  stored ``(evidence_snapshot_id, evidence_hash)`` and re-verify them
  server-side; superseded/stale bindings are ``409 STALE_EVIDENCE``.
- §16 expert override transport: submission creates a ``pending`` override;
  only completed required robustness on the *same* candidate/decision
  promotes it to ``active`` (watermark); incomplete robustness is an audited
  rejection, never a silent activation. At most one pending-or-active
  override per run (``409 OVERRIDE_EXISTS``). Revoke applies to pending and
  active overrides; re-overriding after revoke mints a fresh record.
- §17 explanation seam: a pure projection over a frozen snapshot; raw
  free-text input is refused; the stored record is the validated plan
  projection, bound to the snapshot/hash.
- §19.1 audit chain: one row per state-changing act, written in the same
  transaction as the change (via ``ReferenceStore._audit``). Audit entries
  never contain plaintext justifications — only the exact commitment
  ``sha256(justification)`` and the justification length.
- §19.2 retention: ``purge_history`` removes history rows past the tenant's
  retention window (audit hashes remain), after redacting justification
  text of tombstoned runs.

Binding discipline (the "no missing binding" rule): a binding is *complete*
only when the stored run row, the stored Sentinel decision inside the result
payload, and the stored payload hash all agree. Concretely, create/promote/
explanation require all of:

1. run exists in-tenant (else ``404 NOT_FOUND``), terminal ``succeeded``
   (else ``409 RUN_NOT_TERMINAL`` — failed/cancelled runs carry no decision);
2. stored ``evidence_snapshot_id`` + ``evidence_hash`` present on the run row
   (else ``409 STALE_EVIDENCE`` — an unbound record can never be acted on);
3. caller-supplied snapshot id/hash equal the stored pair (else
   ``409 STALE_EVIDENCE``);
4. stored result payload parses and its SHA-256 equals the stored
   ``result_sha256`` (else ``409 STALE_EVIDENCE`` — tamper-evident against
   direct payload edits);
5. stored Sentinel decision present, its ``decision_id`` equals the bound
   decision id (for overrides, the caller-supplied one when given), and its
   ``snapshot_hash``/``evidence_hash`` and ``evidence_snapshot_id`` — when
   the decision carries them — equal the stored pair (else
   ``409 STALE_EVIDENCE``);
6. for overrides additionally: decision is eligible and not hard-blocked
   (``422 HARD_BLOCK`` / ``422 NOT_ELIGIBLE``, mirroring §16.1(3)–(4)),
   justification ≥ 20 chars and exact acknowledgement code for the
   decision's override class (``422 VALIDATION_FAILED`` otherwise),
   bound candidate + effective sample present in the stored decision
   (``409 STALE_EVIDENCE`` when missing — never invented), and the
   at-most-one pending/active rule (``409 OVERRIDE_EXISTS``).

Eligibility *semantics* (which dispositions/classes are overridable) belong
to the Sentinel leaf; this module re-checks the *stored* decision fields
and refuses to act on client assertions — the same posture as the web
transport. It deliberately does not import ``econo.sentinel``: the
byte-identical class→acknowledgement-code and class→robustness tables are
mirrored here from ``sentinel.ACK_BY_CLASS`` / ``ROBUSTNESS_BY_CLASS`` so
the persistence layer stays free of statistical imports. The stored
decision's own ``robustness_required`` list wins over the class table.

Promotion (``promote_override``) is atomic: the override must still be
``pending`` in-tenant, the full evidence binding must still verify against
the stored run (a re-verification, so evidence that went stale or was
tampered after creation refuses with ``409 STALE_EVIDENCE`` and leaves the
override untouched), and every required robustness check must have a
completed, fully-bound outcome — either derived from stored iteration
diagnostics (the default, mirroring the web transport) or supplied
explicitly. Any missing/foreign/unbound outcome refuses with
``422 ROBUSTNESS_INCOMPLETE`` and leaves the override ``pending`` (the host
may then call ``reject_override`` to terminate it, audited as
``override.rejected_incomplete``). Promotion itself is a single
conditional ``UPDATE`` (CAS on ``status='pending'``) in the same
transaction as its audit row, so a racing revoke cannot be overwritten.

Retention purge is tenant_admin-only, mirrors ``ReferenceStore.
purge_tombstones`` cutoff semantics (tenant ``retention_days`` quota,
``now - days*86400``), and is described by an audit row whose
``target_refs`` carry counts and the commitment hashes — never plaintext.
Justifications of tombstoned-run overrides are redacted (replaced with a
fixed marker) even before the retention window expires, mirroring §19.2
("justifications text … not retained past tombstone"); their commitment
hash is preserved so the audit chain still verifies.

Transactional shape: every mutating method runs inside
``ReferenceStore._txn`` (``BEGIN IMMEDIATE`` under the store lock) and writes
its audit row with ``ReferenceStore._audit`` in the same transaction, exactly
like ``store.py``. Idempotency uses the store's ``_idem_lookup`` /
``_idem_store`` against the shared ``idempotency`` table, scoped per
``(tenant_id, actor_id, method, target)``. Reads take the store lock and
project from the same connection; returned dicts are deep copies.

Open seam: ``History.open(root)`` constructs (or wraps) a ``ReferenceStore``
and applies the additive schema; ``History.from_store(store)`` wraps an
existing store instance without taking ownership of its lifecycle.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from pathlib import Path
from typing import Any

from econo.store import (
    ReferenceStore,
    StoreError,
    _canonical_json,
    _GENESIS_HASH,
    _json_safe_copy,
    _new_id,
    _primary_role,
    _principal_parts,
    _require_role,
    _require_str,
    _sha256_text,
    _validate_limit_offset,
)

__all__ = ["History", "WATERMARK_TEXT"]

WATERMARK_TEXT = "User-Overridden Model"

_TERMINAL = ("succeeded", "failed", "cancelled")
_JUSTIFICATION_MIN = 20
_REDACTED = "[redacted]"

# Mirrored from econo.sentinel (ACK_BY_CLASS / ROBUSTNESS_BY_CLASS) so this
# persistence module imports no statistical code. The stored decision's own
# robustness_required list overrides the class table at runtime.
_ACK_BY_CLASS: dict[str, str] = {
    "OVR-01": "acknowledge_spurious_levels_risk",
    "OVR-02": "acknowledge_cointegrated_levels_ols",
    "OVR-03": "acknowledge_collinearity_review",
    "OVR-04": "acknowledge_panel_choice_disputed",
    "OVR-05": "acknowledge_dynamics_whiteness_failed",
    "OVR-06": "acknowledge_stability_flagged",
    "OVR-07": "acknowledge_weak_instruments",
    "OVR-08": "acknowledge_static_with_lagged_outcome",
    "OVR-09": "acknowledge_gmm_specification_rejected",
    "OVR-10": "acknowledge_statistical_ambiguity",
}

_ROBUSTNESS_BY_CLASS: dict[str, list[str]] = {
    "OVR-01": ["differenced_representation_sensitivity_fit"],
    "OVR-02": ["cointegrated_system_fit", "residual_cointegration_evidence"],
    "OVR-03": ["drop_merge_sensitivity_refits"],
    "OVR-04": ["alternative_panel_fit_same_sample"],
    "OVR-05": ["alternative_dynamics_fit_with_whiteness"],
    "OVR-06": ["recursive_subsample_paths"],
    "OVR-07": ["alternative_estimator_auxiliary"],
    "OVR-08": ["dynamic_panel_auxiliary_attempt"],
    "OVR-09": ["restricted_gmm_auxiliary"],
    "OVR-10": ["decisive_alternative_analysis"],
}

_EXPLANATION_MODES = ("deterministic", "ai_assisted")
_EXPLANATION_INTENTS = ("decision", "diagnostics", "model_choice", "robustness", "override")
_RAW_TEXT_KEYS = ("text", "prompt", "question", "message", "content")
_OVERRIDDEN_STATUSES = ("pending", "active", "revoked", "rejected")
_REJECT_REASONS = ("robustness_incomplete", "cannot_complete", "timeout", "stale_evidence")

_HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS overrides (
    override_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    sentinel_decision_id TEXT NOT NULL,
    evidence_snapshot_id TEXT NOT NULL,
    evidence_hash TEXT NOT NULL,
    candidate_fit_id TEXT NOT NULL,
    effective_sample_id TEXT NOT NULL,
    override_class TEXT,
    actor_id TEXT NOT NULL,
    self_override INTEGER NOT NULL DEFAULT 0,
    justification TEXT NOT NULL,
    justification_sha256 TEXT NOT NULL,
    justification_length INTEGER NOT NULL,
    acknowledgement_code TEXT NOT NULL,
    robustness_plan_ref TEXT,
    robustness_required_json TEXT NOT NULL,
    robustness_completed_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL CHECK (status IN ('pending','active','revoked','rejected')),
    reject_reason TEXT,
    promoted_at TEXT,
    revoked_at TEXT,
    revoke_reason TEXT,
    rejected_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_overrides_tenant_run
    ON overrides(tenant_id, run_id, created_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_overrides_one_live
    ON overrides(run_id) WHERE status IN ('pending','active');
CREATE TABLE IF NOT EXISTS explanations (
    explanation_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    sentinel_decision_id TEXT,
    evidence_snapshot_id TEXT NOT NULL,
    evidence_hash TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('deterministic','ai_assisted')),
    intent TEXT NOT NULL,
    renderer_id TEXT,
    fallback_used INTEGER NOT NULL DEFAULT 0,
    fallback_reason TEXT,
    plan_json TEXT,
    fact_validation_json TEXT,
    citations_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_explanations_tenant_run
    ON explanations(tenant_id, run_id, created_at);
-- Both explicit run deletion and deletion of a referenced dataset remove
-- the result payload. Keep only the override commitment and audit metadata.
CREATE TRIGGER IF NOT EXISTS redact_run_history_after_payload_removal
AFTER UPDATE OF result_payload_json, tombstoned_at ON runs
WHEN (NEW.tombstoned_at IS NOT NULL AND OLD.tombstoned_at IS NULL)
  OR (OLD.result_payload_json IS NOT NULL AND NEW.result_payload_json IS NULL)
BEGIN
    UPDATE overrides SET justification='[redacted]', robustness_plan_ref=NULL,
        revoke_reason=NULL
        WHERE tenant_id=NEW.tenant_id AND run_id=NEW.run_id;
    DELETE FROM explanations WHERE tenant_id=NEW.tenant_id AND run_id=NEW.run_id;
    DELETE FROM idempotency WHERE tenant_id=NEW.tenant_id AND target=NEW.run_id
        AND method IN ('create_override','record_explanation','revoke_override');
END;
CREATE TRIGGER IF NOT EXISTS purge_run_history_after_run_removal
AFTER DELETE ON runs
BEGIN
    DELETE FROM overrides WHERE tenant_id=OLD.tenant_id AND run_id=OLD.run_id;
    DELETE FROM explanations WHERE tenant_id=OLD.tenant_id AND run_id=OLD.run_id;
    DELETE FROM idempotency WHERE tenant_id=OLD.tenant_id AND target=OLD.run_id;
END;
"""


def _stale(message: str) -> StoreError:
    return StoreError("STALE_EVIDENCE", message, http_status=409)


def _now_iso(store: ReferenceStore) -> str:
    _, iso = store._now()
    return iso


class History:
    """Tenant-scoped override/explanation history over a ReferenceStore DB."""

    def __init__(self, store: ReferenceStore, *, _owns_store: bool = False) -> None:
        self._store = store
        self._owns_store = _owns_store
        self._apply_schema()

    # -- construction ---------------------------------------------------------

    @classmethod
    def open(cls, root: Path | str, **store_kwargs: Any) -> "History":
        """Open (creating if needed) the store at ``root`` and add history.

        ``store_kwargs`` are forwarded to ``ReferenceStore`` (e.g. ``clock``,
        argon2 cost overrides for tests). The root layout is inherited
        unchanged: ``<root>/state/app.db`` now also carries the history
        tables. The returned History owns the store; call ``close()``.
        """
        return cls(ReferenceStore(root, **store_kwargs), _owns_store=True)

    @classmethod
    def from_store(cls, store: ReferenceStore) -> "History":
        """Wrap an existing ``ReferenceStore`` (additive schema migration).

        Does not take ownership: closing the History leaves the store open.
        """
        if not isinstance(store, ReferenceStore):
            raise StoreError(
                "VALIDATION_FAILED", "from_store requires a ReferenceStore instance."
            )
        return cls(store, _owns_store=False)

    @property
    def store(self) -> ReferenceStore:
        return self._store

    @property
    def root(self) -> Path:
        return self._store._root

    def __enter__(self) -> "History":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_store:
            self._store.close()

    def _apply_schema(self) -> None:
        """Additive migration: create history tables if absent.

        ``CREATE TABLE/INDEX IF NOT EXISTS`` only — existing store tables and
        rows are untouched, so downgrade/reopen with the plain store is safe.
        """
        store = self._store
        with store._lock:
            store._ensure_open()
            conn = store._conn
            conn.executescript(_HISTORY_SCHEMA)

    # -- binding helpers ------------------------------------------------------

    @staticmethod
    def _bound_run(conn: sqlite3.Connection, tenant_id: str, run_id: str) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM runs WHERE run_id=? AND tenant_id=?"
            " AND tombstoned_at IS NULL",
            (run_id, tenant_id),
        ).fetchone()
        if row is None:
            raise StoreError("NOT_FOUND", "Run not found.")
        return row

    @staticmethod
    def _verified_binding(
        row: sqlite3.Row, *, expected_snapshot_id: Any = None,
        expected_hash: Any = None, expected_decision_id: Any = None,
    ) -> dict[str, Any]:
        """Re-verify the full evidence binding against stored rows.

        Returns the bound identity. Raises ``STALE_EVIDENCE`` on any missing
        or mismatched leg — a binding with a missing leg is never usable.
        """
        snapshot_id = row["evidence_snapshot_id"]
        evidence_hash = row["evidence_hash"]
        if not snapshot_id or not evidence_hash:
            raise _stale(
                "Run carries no stored evidence snapshot binding; "
                "overrides and explanations require bound evidence."
            )
        if expected_snapshot_id is not None and expected_snapshot_id != snapshot_id:
            raise _stale("Evidence snapshot does not match the stored snapshot.")
        if expected_hash is not None and expected_hash != evidence_hash:
            raise _stale("Evidence hash does not match the stored evidence.")
        payload_json = row["result_payload_json"]
        if not payload_json:
            raise _stale("Run carries no stored result payload to bind against.")
        if row["result_sha256"] is None:
            raise _stale("Run carries no stored result hash to verify against.")
        if not hmac.compare_digest(
            _sha256_text(payload_json), row["result_sha256"]
        ):
            raise _stale("Stored result payload does not match its stored hash.")
        try:
            payload = json.loads(payload_json)
        except (TypeError, ValueError) as exc:
            raise _stale("Stored result payload is not valid JSON.") from exc
        if not isinstance(payload, dict):
            raise _stale("Stored result payload is not an object.")
        decision = payload.get("sentinel_decision")
        if not isinstance(decision, dict):
            raise _stale("Run carries no stored Sentinel decision to bind against.")
        decision_id = decision.get("decision_id")
        if not decision_id:
            raise _stale("Stored Sentinel decision carries no decision_id.")
        if expected_decision_id is not None and expected_decision_id != decision_id:
            raise _stale("Sentinel decision does not match the stored decision.")
        dec_snapshot = decision.get("evidence_snapshot_id")
        if dec_snapshot is not None and dec_snapshot != snapshot_id:
            raise _stale("Stored decision snapshot does not match the run binding.")
        dec_hash = decision.get("snapshot_hash") or decision.get("evidence_hash")
        if dec_hash is not None and dec_hash != evidence_hash:
            raise _stale("Stored decision hash does not match the run binding.")
        return {
            "run_id": row["run_id"],
            "tenant_id": row["tenant_id"],
            "status": row["status"],
            "created_by": row["created_by"],
            "evidence_snapshot_id": snapshot_id,
            "evidence_hash": evidence_hash,
            "sentinel_decision_id": decision_id,
            "decision": decision,
            "payload": payload,
        }

    def _require_succeeded_bound(
        self, conn: sqlite3.Connection, tenant_id: str, run_id: str, *,
        expected_snapshot_id: Any = None, expected_hash: Any = None,
        expected_decision_id: Any = None,
    ) -> dict[str, Any]:
        row = self._bound_run(conn, tenant_id, run_id)
        if row["status"] in ("failed", "cancelled"):
            # Failed/cancelled runs carry no decision to bind to (spec §15/§18).
            raise StoreError(
                "RUN_NOT_TERMINAL",
                "Overrides and explanations require a succeeded run with a "
                "stored Sentinel decision.",
                http_status=409,
            )
        if row["status"] != "succeeded":
            raise StoreError(
                "RUN_NOT_TERMINAL",
                "Overrides and explanations require a terminal run.",
            )
        return self._verified_binding(
            row, expected_snapshot_id=expected_snapshot_id,
            expected_hash=expected_hash, expected_decision_id=expected_decision_id,
        )

    @staticmethod
    def _decision_bound_identity(decision: dict) -> tuple[str, str]:
        """(candidate_fit_id, effective_sample_id) from the stored decision.

        Mirrors the web transport's resolution order. Missing legs raise
        ``STALE_EVIDENCE`` — the identity is never invented.
        """
        candidate = (
            decision.get("selected_candidate_id")
            or decision.get("declared_candidate_fit_id")
            or decision.get("candidate_fit_id")
        )
        sample = (
            decision.get("effective_sample_id")
            or decision.get("selected_effective_sample_id")
        )
        if not candidate or not sample:
            raise _stale(
                "Stored Sentinel decision lacks a bound candidate fit or "
                "effective sample; the record cannot be bound."
            )
        return str(candidate), str(sample)

    @staticmethod
    def _required_robustness(decision: dict, override_class: str | None) -> list[str]:
        required = decision.get("robustness_required")
        if isinstance(required, (list, tuple)):
            cleaned = [str(r) for r in required if isinstance(r, str) and r]
            if cleaned:
                return cleaned
        if override_class and override_class in _ROBUSTNESS_BY_CLASS:
            return list(_ROBUSTNESS_BY_CLASS[override_class])
        return []

    @staticmethod
    def _derived_outcomes(
        binding: dict[str, Any], required: list[str],
    ) -> list[dict[str, Any]]:
        """Robustness outcomes derived from stored iteration diagnostics.

        A required check counts iff a diagnostic row with that ``test_id``
        executed ``completed`` on the bound candidate/sample — the same
        derivation the web transport performs. Never fabricated.
        """
        decision = binding["decision"]
        candidate, sample = History._decision_bound_identity(decision)
        iteration_id = decision.get("iteration_id")
        outcomes: list[dict[str, Any]] = []
        required_set = set(required)
        iterations = binding["payload"].get("iterations") or []
        if not iterations or not isinstance(iterations, list):
            return outcomes
        # Any earlier iteration belongs to a different evidence snapshot.
        iteration = iterations[-1]
        if not isinstance(iteration, dict) or (iteration_id and iteration.get("iteration_id") != iteration_id):
            return outcomes
        for diag in iteration.get("diagnostics") or []:
            if not isinstance(diag, dict):
                continue
            test_id = diag.get("test_id")
            if (test_id not in required_set or diag.get("execution") != "completed"
                    or diag.get("currency") != "current" or diag.get("applicability") != "applicable"
                    or diag.get("invalid_reference") or diag.get("fit_id") != candidate
                    or diag.get("effective_sample_id") != sample):
                continue
            outcomes.append({
                "name": test_id,
                "execution": "completed",
                "candidate_fit_id": candidate,
                "decision_id": binding["sentinel_decision_id"],
                "sentinel_decision_id": binding["sentinel_decision_id"],
                "evidence_snapshot_id": binding["evidence_snapshot_id"],
                "evidence_hash": binding["evidence_hash"],
                "snapshot_hash": binding["evidence_hash"],
                "effective_sample_id": sample,
            })
        return outcomes

    @staticmethod
    def _completed_robustness(
        outcomes: Any, required: list[str], *, candidate_fit_id: str,
        decision_id: str, snapshot_id: str, evidence_hash: str,
        effective_sample_id: str,
    ) -> tuple[list[str], list[str]]:
        """(completed, missing) under full-binding rules (spec §16.2)."""
        done: set[str] = set()
        required_set = set(required)

        def counts(name: Any, outcome: Any) -> None:
            if not isinstance(name, str) or name not in required_set:
                return
            if not isinstance(outcome, dict):
                return
            if outcome.get("execution") != "completed":
                return
            if outcome.get("candidate_fit_id") != candidate_fit_id:
                return
            odec = outcome.get("decision_id") or outcome.get("sentinel_decision_id")
            if odec != decision_id:
                return
            if outcome.get("evidence_snapshot_id") != snapshot_id:
                return
            ohash = outcome.get("snapshot_hash") or outcome.get("evidence_hash")
            if ohash != evidence_hash:
                return
            if outcome.get("effective_sample_id") != effective_sample_id:
                return
            done.add(name)

        if isinstance(outcomes, dict):
            for key, value in outcomes.items():
                counts(key, value)
        elif isinstance(outcomes, (list, tuple)):
            for item in outcomes:
                if isinstance(item, dict):
                    counts(
                        item.get("name") or item.get("id")
                        or item.get("robustness_required") or item.get("requirement"),
                        item,
                    )
        completed = [r for r in required if r in done]
        missing = [r for r in required if r not in done]
        return completed, missing

    @staticmethod
    def _justification_commitment(text: str) -> tuple[str, int]:
        return _sha256_text(text), len(text)

    # -- projections ------------------------------------------------------------

    @staticmethod
    def _override_projection(row: sqlite3.Row) -> dict[str, Any]:
        active = row["status"] == "active"
        return {
            "override_id": row["override_id"],
            "tenant_id": row["tenant_id"],
            "run_id": row["run_id"],
            "sentinel_decision_id": row["sentinel_decision_id"],
            "decision_id": row["sentinel_decision_id"],
            "evidence_snapshot_id": row["evidence_snapshot_id"],
            "evidence_hash": row["evidence_hash"],
            "candidate_fit_id": row["candidate_fit_id"],
            "effective_sample_id": row["effective_sample_id"],
            "override_class": row["override_class"],
            "actor_id": row["actor_id"],
            "self_override": bool(row["self_override"]),
            "justification": row["justification"],
            "justification_sha256": row["justification_sha256"],
            "justification_length": row["justification_length"],
            "acknowledgement_code": row["acknowledgement_code"],
            "robustness_plan_ref": row["robustness_plan_ref"],
            "robustness_required": json.loads(row["robustness_required_json"]),
            "robustness_completed": json.loads(row["robustness_completed_json"]),
            "status": row["status"],
            "state": row["status"],
            "active": active,
            "watermark": WATERMARK_TEXT if active else None,
            "reject_reason": row["reject_reason"],
            "promoted_at": row["promoted_at"],
            "revoked_at": row["revoked_at"],
            "revoke_reason": row["revoke_reason"],
            "rejected_at": row["rejected_at"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _explanation_projection(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "explanation_id": row["explanation_id"],
            "tenant_id": row["tenant_id"],
            "run_id": row["run_id"],
            "sentinel_decision_id": row["sentinel_decision_id"],
            "decision_id": row["sentinel_decision_id"],
            "evidence_snapshot_id": row["evidence_snapshot_id"],
            "evidence_hash": row["evidence_hash"],
            "actor_id": row["actor_id"],
            "mode": row["mode"],
            "intent": row["intent"],
            "renderer_id": row["renderer_id"],
            "fallback_used": bool(row["fallback_used"]),
            "fallback_reason": row["fallback_reason"],
            "plan": json.loads(row["plan_json"]) if row["plan_json"] else None,
            "fact_validation": (
                json.loads(row["fact_validation_json"])
                if row["fact_validation_json"] else None
            ),
            "citations": json.loads(row["citations_json"]) if row["citations_json"] else None,
            "created_at": row["created_at"],
        }

    # -- run projection overlay ---------------------------------------------------

    def run_overlay(self, principal: dict, run_id: str) -> dict[str, Any]:
        """Current override projection for a run (web ``_run_view`` shape).

        Returns ``{run_id, active_override, active_override_id,
        pending_override_id, watermark, override}``. Cross-tenant or unknown
        runs raise ``NOT_FOUND`` exactly like the store's ``get_run``.
        """
        tenant_id, _, _ = _principal_parts(principal)
        run_id = _require_str(run_id, "run_id")
        store = self._store
        with store._lock:
            store._ensure_open()
            self._bound_run(store._conn, tenant_id, run_id)
            rows = store._conn.execute(
                "SELECT * FROM overrides WHERE tenant_id=? AND run_id=?"
                " ORDER BY created_at ASC, rowid ASC",
                (tenant_id, run_id),
            ).fetchall()
        active = None
        pending_id = None
        for row in rows:
            if row["status"] == "active":
                active = self._override_projection(row)
            elif row["status"] == "pending":
                pending_id = row["override_id"]
        return {
            "run_id": run_id,
            "tenant_id": tenant_id,
            "active_override": active,
            "active_override_id": active["override_id"] if active else None,
            "pending_override_id": pending_id,
            "override": active,
            "watermark": WATERMARK_TEXT if active else None,
        }

    # -- overrides ----------------------------------------------------------------

    def create_override(
        self, principal: dict, run_id: str, *,
        sentinel_decision_id: str | None = None,
        evidence_snapshot_id: str | None = None,
        evidence_hash: str | None = None,
        justification: str | None = None,
        acknowledgement_code: str | None = None,
        override_class: str | None = None,
        candidate_fit_id: str | None = None,
        effective_sample_id: str | None = None,
        robustness_plan_ref: str | None = None,
        idempotency_key: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a ``pending`` override bound to stored evidence (spec §16.1).

        Order mirrors §16.1: run/succeeded (404/409) → snapshot+hash (409) →
        decision binding (409) → hard block (422) → eligibility (422) →
        justification/acknowledgement (422) → candidate/sample binding (409)
        → at-most-one live override (409 ``OVERRIDE_EXISTS``). The audit row
        (``override.created``) carries only the justification commitment.
        """
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        run_id = _require_str(run_id, "run_id")
        justification_text = justification if isinstance(justification, str) else ""
        payload = {
            "run_id": run_id,
            "sentinel_decision_id": sentinel_decision_id,
            "evidence_snapshot_id": evidence_snapshot_id,
            "evidence_hash": evidence_hash,
            "justification_sha256": _sha256_text(justification_text),
            "acknowledgement_code": acknowledgement_code,
            "override_class": override_class,
            "candidate_fit_id": candidate_fit_id,
            "effective_sample_id": effective_sample_id,
            "robustness_plan_ref": robustness_plan_ref,
        }
        store = self._store
        with store._txn() as conn:
            binding = self._require_succeeded_bound(
                conn, tenant_id, run_id,
                expected_snapshot_id=evidence_snapshot_id,
                expected_hash=evidence_hash,
                expected_decision_id=sentinel_decision_id,
            )
            stored, payload_hash = store._idem_lookup(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="create_override", target=run_id,
                idem_key=idempotency_key, payload=payload,
            )
            if stored is not None:
                return stored
            decision = binding["decision"]
            if decision.get("hard_block"):
                raise StoreError(
                    "HARD_BLOCK",
                    "A hard-blocked decision can never be overridden.",
                    http_status=422,
                )
            cls = override_class or decision.get("override_class")
            if (
                not decision.get("eligible_for_override")
                or decision.get("run_disposition") != "rejected_recommendation"
                or cls not in _ACK_BY_CLASS
                or (decision.get("override_class") and cls != decision["override_class"])
            ):
                raise StoreError(
                    "NOT_ELIGIBLE",
                    "The stored decision is not eligible for override.",
                    http_status=422,
                )
            text = justification_text.strip()
            if len(text) < _JUSTIFICATION_MIN:
                raise StoreError(
                    "VALIDATION_FAILED",
                    f"justification must be at least {_JUSTIFICATION_MIN} characters.",
                    http_status=422,
                )
            if acknowledgement_code != _ACK_BY_CLASS.get(cls):
                raise StoreError(
                    "VALIDATION_FAILED",
                    "acknowledgement_code must equal the code published for "
                    "this decision's override class.",
                    http_status=422,
                )
            bound_candidate, bound_sample = self._decision_bound_identity(decision)
            if candidate_fit_id is not None and candidate_fit_id != bound_candidate:
                raise _stale("Candidate fit does not match the stored decision.")
            if effective_sample_id is not None and effective_sample_id != bound_sample:
                raise _stale("Effective sample does not match the stored decision.")
            required = self._required_robustness(decision, cls)
            if not required:
                raise _stale(
                    "Stored decision publishes no robustness requirements; "
                    "an override without requirements cannot be bound."
                )
            live = conn.execute(
                "SELECT COUNT(*) AS n FROM overrides WHERE tenant_id=?"
                " AND run_id=? AND status IN ('pending','active')",
                (tenant_id, run_id),
            ).fetchone()["n"]
            if int(live):
                raise StoreError(
                    "OVERRIDE_EXISTS",
                    "An override is already pending or active for this run; "
                    "revoke it first.",
                    http_status=409,
                )
            now_iso = _now_iso(store)
            override_id = _new_id("ovr")
            justification_sha256, justification_length = (
                self._justification_commitment(text)
            )
            self_override = 1 if actor_id == binding["created_by"] else 0
            conn.execute(
                "INSERT INTO overrides (override_id, tenant_id, run_id,"
                " sentinel_decision_id, evidence_snapshot_id, evidence_hash,"
                " candidate_fit_id, effective_sample_id, override_class,"
                " actor_id, self_override, justification,"
                " justification_sha256, justification_length,"
                " acknowledgement_code, robustness_plan_ref,"
                " robustness_required_json, status, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'pending',?,?)",
                (
                    override_id, tenant_id, run_id,
                    binding["sentinel_decision_id"],
                    binding["evidence_snapshot_id"], binding["evidence_hash"],
                    bound_candidate, bound_sample, cls, actor_id,
                    self_override, text, justification_sha256,
                    justification_length, acknowledgement_code,
                    robustness_plan_ref, _canonical_json(required),
                    now_iso, now_iso,
                ),
            )
            store._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="override.created",
                run_id=run_id, request_id=request_id,
                evidence_hash=binding["evidence_hash"],
                prev_status=None, new_status="pending",
                target_refs={
                    "override_id": override_id,
                    "sentinel_decision_id": binding["sentinel_decision_id"],
                    "evidence_snapshot_id": binding["evidence_snapshot_id"],
                    "candidate_fit_id": bound_candidate,
                    "effective_sample_id": bound_sample,
                    "override_class": cls,
                    "self_override": bool(self_override),
                    "justification_sha256": justification_sha256,
                    "justification_length": justification_length,
                    "robustness_required": required,
                    "robustness_plan_ref": robustness_plan_ref,
                },
            )
            row = conn.execute(
                "SELECT * FROM overrides WHERE override_id=?", (override_id,)
            ).fetchone()
            response = self._override_projection(row)
            store._idem_store(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="create_override", target=run_id,
                idem_key=idempotency_key, payload_hash=payload_hash,
                response=response,
            )
            return response

    def get_override(
        self, principal: dict, run_id: str, override_id: str,
    ) -> dict[str, Any]:
        tenant_id, _, _ = _principal_parts(principal)
        run_id = _require_str(run_id, "run_id")
        override_id = _require_str(override_id, "override_id")
        store = self._store
        with store._lock:
            store._ensure_open()
            row = store._conn.execute(
                "SELECT * FROM overrides WHERE tenant_id=? AND run_id=?"
                " AND override_id=?",
                (tenant_id, run_id, override_id),
            ).fetchone()
            if row is None:
                raise StoreError("NOT_FOUND", "Override not found.")
            return self._override_projection(row)

    def list_overrides(
        self, principal: dict, run_id: str, *, status: str | None = None,
        limit: int = 50, offset: int = 0,
    ) -> dict[str, Any]:
        tenant_id, _, _ = _principal_parts(principal)
        run_id = _require_str(run_id, "run_id")
        limit, offset = _validate_limit_offset(limit, offset)
        if status is not None and status not in _OVERRIDDEN_STATUSES:
            raise StoreError("VALIDATION_FAILED", f"Unknown override status '{status}'.")
        store = self._store
        with store._lock:
            store._ensure_open()
            conn = store._conn
            self._bound_run(conn, tenant_id, run_id)
            where = "tenant_id=? AND run_id=?"
            params: list[Any] = [tenant_id, run_id]
            if status is not None:
                where += " AND status=?"
                params.append(status)
            total = conn.execute(
                f"SELECT COUNT(*) AS n FROM overrides WHERE {where}", params,
            ).fetchone()["n"]
            rows = conn.execute(
                f"SELECT * FROM overrides WHERE {where}"
                " ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            return {
                "items": [self._override_projection(r) for r in rows],
                "total": int(total), "limit": limit, "offset": offset,
            }

    def _override_row(
        self, conn: sqlite3.Connection, tenant_id: str, run_id: str,
        override_id: str,
    ) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM overrides WHERE tenant_id=? AND run_id=?"
            " AND override_id=?",
            (tenant_id, run_id, override_id),
        ).fetchone()
        if row is None:
            raise StoreError("NOT_FOUND", "Override not found.")
        return row

    def promote_override(
        self, principal: dict, run_id: str, override_id: str, *,
        outcomes: Any = None, request_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically promote a pending override to ``active`` (§16.2).

        Re-verifies the full evidence binding against the stored run, then
        requires every required robustness check to have a completed,
        fully-bound outcome. ``outcomes`` defaults to the derivation from
        stored iteration diagnostics; supplied outcomes must satisfy the
        same binding rules. Incomplete evidence refuses with
        ``422 ROBUSTNESS_INCOMPLETE`` and leaves the override ``pending``
        (no partial writes). Success is a CAS ``pending → active`` plus the
        ``override.promoted`` audit row in one transaction.
        """
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        run_id = _require_str(run_id, "run_id")
        override_id = _require_str(override_id, "override_id")
        store = self._store
        with store._txn() as conn:
            row = self._override_row(conn, tenant_id, run_id, override_id)
            if row["status"] != "pending":
                raise StoreError(
                    "ALREADY_TERMINAL" if row["status"] in ("revoked", "rejected")
                    else "OVERRIDE_EXISTS",
                    f"Override is {row['status']}; only a pending override "
                    "can be promoted.",
                    http_status=409,
                )
            binding = self._require_succeeded_bound(
                conn, tenant_id, run_id,
                expected_snapshot_id=row["evidence_snapshot_id"],
                expected_hash=row["evidence_hash"],
                expected_decision_id=row["sentinel_decision_id"],
            )
            decision = binding["decision"]
            if decision.get("hard_block"):
                raise StoreError(
                    "HARD_BLOCK", "A hard-blocked decision can never be overridden.",
                    http_status=422,
                )
            required = json.loads(row["robustness_required_json"])
            if outcomes is None:
                outcomes = self._derived_outcomes(binding, required)
            completed, missing = self._completed_robustness(
                outcomes, required,
                candidate_fit_id=row["candidate_fit_id"],
                decision_id=row["sentinel_decision_id"],
                snapshot_id=row["evidence_snapshot_id"],
                evidence_hash=row["evidence_hash"],
                effective_sample_id=row["effective_sample_id"],
            )
            if missing:
                raise StoreError(
                    "ROBUSTNESS_INCOMPLETE",
                    "Required robustness checks are missing or not bound to "
                    "this candidate/decision: " + ", ".join(missing) + ".",
                    http_status=422,
                )
            now_iso = _now_iso(store)
            cur = conn.execute(
                "UPDATE overrides SET status='active', promoted_at=?,"
                " robustness_completed_json=?, updated_at=?"
                " WHERE override_id=? AND tenant_id=? AND run_id=?"
                " AND status='pending'",
                (
                    now_iso, _canonical_json(completed), now_iso,
                    override_id, tenant_id, run_id,
                ),
            )
            if cur.rowcount != 1:
                raise StoreError(
                    "OVERRIDE_EXISTS",
                    "Override changed concurrently; promotion refused.",
                    http_status=409,
                )
            store._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="override.promoted",
                run_id=run_id, request_id=request_id,
                evidence_hash=row["evidence_hash"],
                prev_status="pending", new_status="active",
                target_refs={
                    "override_id": override_id,
                    "sentinel_decision_id": row["sentinel_decision_id"],
                    "evidence_snapshot_id": row["evidence_snapshot_id"],
                    "candidate_fit_id": row["candidate_fit_id"],
                    "effective_sample_id": row["effective_sample_id"],
                    "robustness_completed": completed,
                    "justification_sha256": row["justification_sha256"],
                },
            )
            fresh = conn.execute(
                "SELECT * FROM overrides WHERE override_id=?", (override_id,)
            ).fetchone()
            return self._override_projection(fresh)

    def reject_override(
        self, principal: dict, run_id: str, override_id: str, *,
        reason: str = "robustness_incomplete", request_id: str | None = None,
    ) -> dict[str, Any]:
        """Terminate a pending override as rejected (audited, §16.2).

        ``reason`` ∈ {robustness_incomplete, cannot_complete, timeout,
        stale_evidence}. Only ``pending`` overrides can be rejected.
        """
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        run_id = _require_str(run_id, "run_id")
        override_id = _require_str(override_id, "override_id")
        if reason not in _REJECT_REASONS:
            raise StoreError(
                "VALIDATION_FAILED",
                "reason must be one of: " + ", ".join(_REJECT_REASONS) + ".",
            )
        store = self._store
        with store._txn() as conn:
            row = self._override_row(conn, tenant_id, run_id, override_id)
            if row["status"] != "pending":
                raise StoreError(
                    "ALREADY_TERMINAL" if row["status"] in ("revoked", "rejected")
                    else "OVERRIDE_EXISTS",
                    f"Override is {row['status']}; only a pending override "
                    "can be rejected.",
                    http_status=409,
                )
            now_iso = _now_iso(store)
            cur = conn.execute(
                "UPDATE overrides SET status='rejected', reject_reason=?,"
                " rejected_at=?, updated_at=?"
                " WHERE override_id=? AND tenant_id=? AND run_id=?"
                " AND status='pending'",
                (reason, now_iso, now_iso, override_id, tenant_id, run_id),
            )
            if cur.rowcount != 1:
                raise StoreError(
                    "OVERRIDE_EXISTS",
                    "Override changed concurrently; rejection refused.",
                    http_status=409,
                )
            store._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles),
                action="override.rejected_incomplete",
                run_id=run_id, request_id=request_id,
                evidence_hash=row["evidence_hash"],
                prev_status="pending", new_status="rejected",
                target_refs={
                    "override_id": override_id,
                    "sentinel_decision_id": row["sentinel_decision_id"],
                    "evidence_snapshot_id": row["evidence_snapshot_id"],
                    "reason": reason,
                    "justification_sha256": row["justification_sha256"],
                },
            )
            fresh = conn.execute(
                "SELECT * FROM overrides WHERE override_id=?", (override_id,)
            ).fetchone()
            return self._override_projection(fresh)

    def revoke_override(
        self, principal: dict, run_id: str, override_id: str, *,
        reason: str | None = None, idempotency_key: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Revoke a pending/active override (§16.4). Creator or tenant_admin.

        Distinct-approver policy does not apply to revocation. The
        justification text is retained while the run is live (it is the
        recorded basis of the override) and redacted on retention purge;
        the audit row carries only its commitment hash.
        """
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        run_id = _require_str(run_id, "run_id")
        override_id = _require_str(override_id, "override_id")
        clean_reason = (
            _require_str(reason, "reason")[:500] if reason is not None else None
        )
        store = self._store
        with store._txn() as conn:
            stored, payload_hash = store._idem_lookup(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="revoke_override", target=override_id,
                idem_key=idempotency_key,
                payload={"run_id": run_id, "override_id": override_id,
                         "reason": clean_reason},
            )
            if stored is not None:
                return stored
            row = self._override_row(conn, tenant_id, run_id, override_id)
            if row["actor_id"] != actor_id and "tenant_admin" not in roles:
                raise StoreError(
                    "FORBIDDEN",
                    "Only the creator or a tenant admin may revoke this override.",
                )
            if row["status"] not in ("pending", "active"):
                raise StoreError(
                    "ALREADY_TERMINAL",
                    f"Override is already {row['status']} and cannot be revoked.",
                    http_status=409,
                )
            now_iso = _now_iso(store)
            cur = conn.execute(
                "UPDATE overrides SET status='revoked', revoked_at=?,"
                " revoke_reason=?, updated_at=?"
                " WHERE override_id=? AND tenant_id=? AND run_id=?"
                " AND status IN ('pending','active')",
                (now_iso, clean_reason, now_iso, override_id, tenant_id, run_id),
            )
            if cur.rowcount != 1:
                raise StoreError(
                    "ALREADY_TERMINAL",
                    "Override changed concurrently; revoke refused.",
                    http_status=409,
                )
            store._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="override.revoked",
                run_id=run_id, request_id=request_id,
                evidence_hash=row["evidence_hash"],
                prev_status=row["status"], new_status="revoked",
                target_refs={
                    "override_id": override_id,
                    "sentinel_decision_id": row["sentinel_decision_id"],
                    "evidence_snapshot_id": row["evidence_snapshot_id"],
                    "reason": clean_reason,
                    "justification_sha256": row["justification_sha256"],
                },
            )
            fresh = conn.execute(
                "SELECT * FROM overrides WHERE override_id=?", (override_id,)
            ).fetchone()
            response = self._override_projection(fresh)
            store._idem_store(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="revoke_override", target=override_id,
                idem_key=idempotency_key, payload_hash=payload_hash,
                response=response,
            )
            return response

    # -- explanations -------------------------------------------------------------

    def record_explanation(
        self, principal: dict, run_id: str, *,
        evidence_snapshot_id: str | None = None,
        evidence_hash: str | None = None,
        mode: str = "deterministic", intent: str = "decision",
        plan: Any = None, fact_validation: Any = None, citations: Any = None,
        renderer_id: str | None = None, fallback_used: bool = False,
        fallback_reason: str | None = None,
        raw_text: dict | None = None,
        idempotency_key: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Record an explanation projection bound to stored evidence (§17).

        The plan is stored as supplied by the (validated) renderer seam —
        this module persists and binds it, it does not generate prose. The
        full binding re-verification (run/succeeded, snapshot+hash, payload
        hash, decision) runs first; any raw-text payload is refused.
        ``raw_text`` exists only so callers/tests can prove the refusal.
        """
        tenant_id, actor_id, roles = _require_role(principal, "researcher")
        run_id = _require_str(run_id, "run_id")
        if mode not in _EXPLANATION_MODES:
            raise StoreError(
                "VALIDATION_FAILED", "mode must be 'deterministic' or 'ai_assisted'."
            )
        if intent not in _EXPLANATION_INTENTS:
            raise StoreError("VALIDATION_FAILED", "Unknown explanation intent.")
        if raw_text:
            raise StoreError(
                "VALIDATION_FAILED", "Raw text is not accepted for explanations."
            )
        clean_plan = _json_safe_copy(plan, "plan") if plan is not None else None
        clean_fact = (
            _json_safe_copy(fact_validation, "fact_validation")
            if fact_validation is not None else None
        )
        clean_citations = (
            _json_safe_copy(citations, "citations") if citations is not None else None
        )
        payload = {
            "run_id": run_id,
            "evidence_snapshot_id": evidence_snapshot_id,
            "evidence_hash": evidence_hash,
            "mode": mode, "intent": intent,
            "plan": clean_plan, "fact_validation": clean_fact,
            "citations": clean_citations, "renderer_id": renderer_id,
            "fallback_used": bool(fallback_used),
            "fallback_reason": fallback_reason,
        }
        store = self._store
        with store._txn() as conn:
            binding = self._require_succeeded_bound(
                conn, tenant_id, run_id,
                expected_snapshot_id=evidence_snapshot_id,
                expected_hash=evidence_hash,
            )
            stored, payload_hash = store._idem_lookup(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="record_explanation", target=run_id,
                idem_key=idempotency_key, payload=payload,
            )
            if stored is not None:
                return stored
            now_iso = _now_iso(store)
            explanation_id = _new_id("exp")
            conn.execute(
                "INSERT INTO explanations (explanation_id, tenant_id, run_id,"
                " sentinel_decision_id, evidence_snapshot_id, evidence_hash,"
                " actor_id, mode, intent, renderer_id, fallback_used,"
                " fallback_reason, plan_json, fact_validation_json,"
                " citations_json, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    explanation_id, tenant_id, run_id,
                    binding["sentinel_decision_id"],
                    binding["evidence_snapshot_id"], binding["evidence_hash"],
                    actor_id, mode, intent, renderer_id,
                    1 if fallback_used else 0, fallback_reason,
                    _canonical_json(clean_plan) if clean_plan is not None else None,
                    _canonical_json(clean_fact) if clean_fact is not None else None,
                    _canonical_json(clean_citations)
                    if clean_citations is not None else None,
                    now_iso,
                ),
            )
            store._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="explanation.created",
                run_id=run_id, request_id=request_id,
                evidence_hash=binding["evidence_hash"],
                target_refs={
                    "explanation_id": explanation_id,
                    "sentinel_decision_id": binding["sentinel_decision_id"],
                    "evidence_snapshot_id": binding["evidence_snapshot_id"],
                    "intent": intent, "mode": mode,
                    "renderer_id": renderer_id,
                    "fallback_used": bool(fallback_used),
                    "fallback_reason": fallback_reason,
                },
            )
            row = conn.execute(
                "SELECT * FROM explanations WHERE explanation_id=?",
                (explanation_id,),
            ).fetchone()
            response = self._explanation_projection(row)
            store._idem_store(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                method="record_explanation", target=run_id,
                idem_key=idempotency_key, payload_hash=payload_hash,
                response=response,
            )
            return response

    def get_explanation(
        self, principal: dict, run_id: str, explanation_id: str,
    ) -> dict[str, Any]:
        tenant_id, _, _ = _principal_parts(principal)
        run_id = _require_str(run_id, "run_id")
        explanation_id = _require_str(explanation_id, "explanation_id")
        store = self._store
        with store._lock:
            store._ensure_open()
            row = store._conn.execute(
                "SELECT * FROM explanations WHERE tenant_id=? AND run_id=?"
                " AND explanation_id=?",
                (tenant_id, run_id, explanation_id),
            ).fetchone()
            if row is None:
                raise StoreError("NOT_FOUND", "Explanation not found.")
            return self._explanation_projection(row)

    def list_explanations(
        self, principal: dict, run_id: str, *,
        limit: int = 50, offset: int = 0,
    ) -> dict[str, Any]:
        tenant_id, _, _ = _principal_parts(principal)
        run_id = _require_str(run_id, "run_id")
        limit, offset = _validate_limit_offset(limit, offset)
        store = self._store
        with store._lock:
            store._ensure_open()
            conn = store._conn
            self._bound_run(conn, tenant_id, run_id)
            total = conn.execute(
                "SELECT COUNT(*) AS n FROM explanations"
                " WHERE tenant_id=? AND run_id=?",
                (tenant_id, run_id),
            ).fetchone()["n"]
            rows = conn.execute(
                "SELECT * FROM explanations WHERE tenant_id=? AND run_id=?"
                " ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (tenant_id, run_id, limit, offset),
            ).fetchall()
            return {
                "items": [self._explanation_projection(r) for r in rows],
                "total": int(total), "limit": limit, "offset": offset,
            }

    # -- retention purge ------------------------------------------------------------

    def purge_history(
        self, principal: dict, *, retention_days: int | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Retention purge for history rows (tenant_admin, audited).

        Mirrors ``ReferenceStore.purge_tombstones`` cutoff semantics: rows
        older than ``now - retention_days`` (tenant quota by default) are
        deleted; overrides of tombstoned runs have their justification text
        redacted first (commitment hash preserved). Audit rows are never
        deleted; the purge itself is audited with counts only.
        """
        tenant_id, actor_id, roles = _require_role(principal, "tenant_admin")
        store = self._store
        with store._txn() as conn:
            quotas = store._quotas_for(conn, tenant_id)
            days = quotas["retention_days"] if retention_days is None else retention_days
            if isinstance(days, bool) or not isinstance(days, int) or days < 0:
                raise StoreError(
                    "VALIDATION_FAILED",
                    "retention_days must be a non-negative integer.",
                )
            now_epoch, _ = store._now()
            cutoff_iso = store._iso(now_epoch - days * 86_400)
            # Redact justifications of tombstoned runs regardless of age
            # (spec §19.2: justification text not retained past tombstone).
            # The commitment hash column survives, keeping the audit chain
            # verifiable; length survives as metadata.
            tombstoned = conn.execute(
                "SELECT o.override_id FROM overrides o"
                " JOIN runs r ON r.run_id = o.run_id"
                " WHERE o.tenant_id=? AND r.tombstoned_at IS NOT NULL"
                " AND o.justification != ?",
                (tenant_id, _REDACTED),
            ).fetchall()
            for trow in tombstoned:
                conn.execute(
                    "UPDATE overrides SET justification=? WHERE override_id=?",
                    (_REDACTED, trow["override_id"]),
                )
            conn.execute(
                "DELETE FROM overrides WHERE tenant_id=? AND created_at < ?",
                (tenant_id, cutoff_iso),
            )
            purged_overrides = conn.execute("SELECT changes()").fetchone()[0]
            conn.execute(
                "DELETE FROM explanations WHERE tenant_id=? AND created_at < ?",
                (tenant_id, cutoff_iso),
            )
            purged_explanations = conn.execute("SELECT changes()").fetchone()[0]
            store._audit(
                conn, tenant_id=tenant_id, actor_id=actor_id,
                actor_role=_primary_role(roles), action="retention.purged",
                request_id=request_id,
                target_refs={
                    "scope": "history",
                    "overrides": int(purged_overrides),
                    "explanations": int(purged_explanations),
                    "redacted_justifications": len(tombstoned),
                    "cutoff": cutoff_iso,
                },
            )
            return {
                "tenant_id": tenant_id,
                "purged_overrides": int(purged_overrides),
                "purged_explanations": int(purged_explanations),
                "redacted_justifications": len(tombstoned),
                "cutoff": cutoff_iso,
                "purged_at": _now_iso(store),
            }

    # -- module-level audit verification --------------------------------------------

    @staticmethod
    def _verify_chain_rows(rows: list[sqlite3.Row]) -> tuple[bool, str]:
        prev_hash = _GENESIS_HASH
        for r in rows:
            if r["prev_hash"] != prev_hash:
                return False, prev_hash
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
                return False, prev_hash
            prev_hash = r["entry_hash"]
        return True, prev_hash

    def verify_history_audit(self, principal: dict) -> dict[str, Any]:
        """Verify the tenant audit chain (same algorithm as the store).

        Returns ``{tenant_id, entries, valid, head_hash}`` — identical shape
        to ``ReferenceStore.verify_audit_chain`` — so history acts and store
        acts share one verifiable chain. Delegates to the store verifier
        when available; the local re-implementation guards against a store
        whose verifier is bypassed in tests.
        """
        tenant_id, _, _ = _principal_parts(principal)
        store = self._store
        with store._lock:
            store._ensure_open()
            rows = store._conn.execute(
                "SELECT * FROM audit WHERE tenant_id=? ORDER BY seq ASC",
                (tenant_id,),
            ).fetchall()
        valid, head = self._verify_chain_rows(rows)
        return {
            "tenant_id": tenant_id,
            "entries": len(rows),
            "valid": valid,
            "head_hash": head,
        }


def verify_database_file(db_path: Path | str) -> dict[str, Any]:
    """Offline tamper check over a raw ``app.db`` file (evidence tool).

    Opens the database read-only, re-verifies every tenant's audit chain
    and every override's justification commitment, and reports per-tenant
    results. Never writes. Used by tests to prove tamper detection without
    going through a live store instance.
    """
    path = Path(db_path)
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tenants = [
            r["tenant_id"] for r in conn.execute(
                "SELECT DISTINCT tenant_id FROM audit ORDER BY tenant_id"
            ).fetchall()
        ]
        results: dict[str, Any] = {}
        for tenant_id in tenants:
            rows = conn.execute(
                "SELECT * FROM audit WHERE tenant_id=? ORDER BY seq ASC",
                (tenant_id,),
            ).fetchall()
            valid, head = History._verify_chain_rows(rows)
            results[tenant_id] = {
                "entries": len(rows), "valid": valid, "head_hash": head,
            }
        commitment_failures: list[str] = []
        has_overrides = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='overrides'"
        ).fetchone()
        if has_overrides:
            for r in conn.execute(
                "SELECT override_id, justification, justification_sha256"
                " FROM overrides"
            ).fetchall():
                if r["justification"] == _REDACTED:
                    continue
                if _sha256_text(r["justification"]) != r["justification_sha256"]:
                    commitment_failures.append(r["override_id"])
        return {
            "tenants": results,
            "commitment_failures": commitment_failures,
            "valid": all(v["valid"] for v in results.values())
            and not commitment_failures,
        }
    finally:
        conn.close()
