"""Public behavior tests for econo.history.History (leaf 1.19).

Seam under test (spec-hosted §§15–19, gate leaf-1.19):

    econo.history.History.open(root) / History.from_store(store)
    create_override / get_override / list_overrides (pending, bound)
    promote_override (atomic, derived or explicit bound outcomes)
    reject_override / revoke_override
    record_explanation / get_explanation / list_explanations
    run_overlay (web projection shape) / purge_history (retention + redact)
    verify_history_audit / verify_database_file (tamper evidence)

Uses real SQLite in separate temp roots, two tenants, a fake clock, and a
threaded promote-vs-reject race. Runs are seeded through the real store
surface (dataset → run → claim → complete_job with a stored Sentinel
decision), exactly like the web transport's stored payloads.

Runnable from the workspace root:
    .local/econo-probe/Scripts/python.exe -m pytest -q econointelli/tests/test_history.py
"""

import hashlib
import json
import pathlib
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.history import WATERMARK_TEXT, History, verify_database_file  # noqa: E402
from econo.store import ReferenceStore, StoreError  # noqa: E402

# -- helpers ---------------------------------------------------------------

EPOCH0 = datetime(2026, 12, 11, 0, 0, 0, tzinfo=timezone.utc)
HASH = hashlib.sha256(b"seed-evidence").hexdigest()
JUSTIFICATION = (
    "UNIQUEJUSTIFICATIONMARKER retained for comparability with the "
    "pre-registered design; robustness evidence is attached."
)
ACK = "acknowledge_spurious_levels_risk"
CSV = b"firm,quarter,y,x1\n001,2024Q1,1.5,2\n002,2024Q1,2.5,3\n"


class FakeClock:
    def __init__(self, start: datetime = EPOCH0) -> None:
        self.now_dt = start
        self.lock = threading.Lock()

    def __call__(self) -> datetime:
        with self.lock:
            return self.now_dt

    def advance(self, seconds: float) -> None:
        with self.lock:
            self.now_dt += timedelta(seconds=seconds)


FAST_ARGON = {"argon2_time_cost": 1, "argon2_memory_cost": 1024, "argon2_parallelism": 1}


def err_code(excinfo):
    assert isinstance(excinfo.value, StoreError)
    assert excinfo.value.code
    return excinfo.value.code


def make_principal(store, admin, tenant, actor, roles):
    issued = store.create_api_key(admin, tenant_id=tenant, actor_id=actor, roles=roles)
    return issued, store.authenticate(issued["api_key"])


def put_dataset(store, principal):
    return store.put_dataset_version(
        principal, content=CSV, headers=["firm", "quarter", "y", "x1"], row_count=2,
    )


def make_run(store, principal, dataset_version_id):
    return store.create_run(principal, declaration={
        "dataset_version_id": dataset_version_id,
        "model_variant_id": "fixed_effects",
        "data_type": "panel",
        "roles": {"dependent": "y", "regressors": ["x1"],
                  "entity_key": "firm", "time_key": "quarter",
                  "frequency": "quarterly"},
        "settings": {"significance_level": 0.05},
    })


def seed_succeeded(store, principal, dataset_version_id, *, bound=True,
                   with_sample=True, diagnostics="completed", **decision_over):
    """Seed a succeeded run with a stored Sentinel decision (web-style)."""
    run = make_run(store, principal, dataset_version_id)
    claim = store.claim_next_job("worker-1")
    assert claim["run_id"] == run["run_id"]
    decision = {
        "decision_id": "sen_seed_1",
        "run_id": run["run_id"],
        "iteration_id": "iteration_1", "iteration_no": 1,
        "run_disposition": "rejected_recommendation",
        "eligible_for_override": True, "hard_block": False,
        "override_class": "OVR-01",
        "robustness_required": ["differenced_representation_sensitivity_fit"],
        "selected_candidate_id": "fit_seed", "candidate_fit_id": "fit_seed",
        "rules_version": "sentinel-rules/1.0",
        "evidence_refs": ["diag_seed_robust"],
        "tenant_id": principal["tenant_id"],
    }
    if with_sample:
        decision["effective_sample_id"] = "es_seed"
        decision["selected_effective_sample_id"] = "es_seed"
    if bound:
        decision["evidence_snapshot_id"] = "evs_seed_1"
        decision["snapshot_hash"] = HASH
        decision["evidence_hash"] = HASH
    decision.update(decision_over)
    if diagnostics == "completed":
        diags = [{
            "diagnostic_id": "diag_seed_robust", "run_id": run["run_id"],
            "iteration_no": 1, "stage": 5,
            "test_id": "differenced_representation_sensitivity_fit",
            "applicability": "applicable", "execution": "completed",
            "finding": "pass", "currency": "current",
            "effective_sample_id": "es_seed", "fit_id": "fit_seed",
        }]
    elif diagnostics == "not_run":
        diags = [{
            "diagnostic_id": "diag_seed_robust", "run_id": run["run_id"],
            "iteration_no": 1, "stage": 5,
            "test_id": "differenced_representation_sensitivity_fit",
            "applicability": "applicable", "execution": "not_run",
            "finding": None, "currency": "current",
            "effective_sample_id": "es_seed", "fit_id": "fit_seed",
        }]
    else:
        diags = []
    payload = {
        "schema": "worker-result/v1", "run_id": run["run_id"],
        "sentinel_decision": decision,
        "iterations": [{
            "iteration_id": "iteration_1", "iteration_no": 1,
            "effective_sample_id": "es_seed", "final_fit_id": "fit_seed",
            "candidate_fits": [{"candidate_fit_id": "fit_seed",
                                "effective_sample_id": "es_seed"}],
            "diagnostics": diags,
        }],
        "candidate_fits": [{"candidate_fit_id": "fit_seed",
                            "effective_sample_id": "es_seed"}],
    }
    if bound:
        payload["evidence_snapshot_id"] = "evs_seed_1"
        payload["evidence_hash"] = HASH
    assert store.complete_job(run["run_id"], claim["attempt_token"], payload=payload)
    return store.get_run(principal, run["run_id"])


def create_body(**over):
    body = {
        "sentinel_decision_id": "sen_seed_1",
        "evidence_snapshot_id": "evs_seed_1",
        "evidence_hash": HASH,
        "justification": JUSTIFICATION,
        "acknowledgement_code": ACK,
        "override_class": "OVR-01",
    }
    body.update(over)
    return body


def good_outcome(**over):
    outcome = {
        "name": "differenced_representation_sensitivity_fit",
        "execution": "completed",
        "candidate_fit_id": "fit_seed",
        "decision_id": "sen_seed_1",
        "sentinel_decision_id": "sen_seed_1",
        "evidence_snapshot_id": "evs_seed_1",
        "evidence_hash": HASH,
        "snapshot_hash": HASH,
        "effective_sample_id": "es_seed",
    }
    outcome.update(over)
    return outcome


def build_env(root):
    """Full two-tenant environment on one store + history (no fixture magic)."""
    clock = FakeClock()
    store = ReferenceStore(root, clock=clock, **FAST_ARGON)
    issued = store.create_api_key(
        None, tenant_id="tn_acme", actor_id="actor_admin", roles=["tenant_admin"])
    admin = store.authenticate(issued["api_key"])
    _, researcher = make_principal(store, admin, "tn_acme", "actor_erin", ["researcher"])
    _, other = make_principal(store, admin, "tn_acme", "actor_other", ["researcher"])
    _, viewer = make_principal(store, admin, "tn_acme", "actor_view", ["viewer"])
    issued_b = store.create_api_key(
        None, tenant_id="tn_beta", actor_id="actor_b_admin", roles=["tenant_admin"])
    admin_b = store.authenticate(issued_b["api_key"])
    _, researcher_b = make_principal(store, admin_b, "tn_beta", "actor_bob", ["researcher"])
    history = History.from_store(store)
    version = put_dataset(store, researcher)
    return {
        "store": store, "history": history, "clock": clock, "root": root,
        "admin": admin, "researcher": researcher, "other": other,
        "viewer": viewer, "admin_b": admin_b, "b": researcher_b,
        "version": version,
    }


@pytest.fixture()
def full(tmp_path):
    return build_env(tmp_path / "store")


def seed(full, **kw):
    return seed_succeeded(full["store"], full["researcher"],
                          full["version"]["dataset_version_id"], **kw)


# -- additive schema / open seam ---------------------------------------------

def test_open_adds_tables_to_same_db(tmp_path):
    root = tmp_path / "hist-open"
    hist = History.open(root, clock=FakeClock(), **FAST_ARGON)
    db = root / "state" / "app.db"
    assert db.exists()
    conn = sqlite3.connect(str(db))
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert {"overrides", "explanations", "runs", "audit", "datasets"} <= tables
    # The plain store sees the same database and tables.
    store = hist.store
    assert store.health()["ready"] is True
    hist.close()
    # Reopening with the plain store (no history) still works on the same DB.
    with ReferenceStore(root, clock=FakeClock(), **FAST_ARGON) as plain:
        assert plain.health()["ready"] is True


def test_from_store_does_not_own_lifecycle(full):
    hist = History.from_store(full["store"])
    hist.close()  # must NOT close the wrapped store
    assert full["store"].health()["ready"] is True
    with pytest.raises(StoreError) as e:
        History.from_store("not-a-store")  # type: ignore[arg-type]
    assert err_code(e) == "VALIDATION_FAILED"


def test_existing_store_rows_survive_history_migration(tmp_path):
    root = tmp_path / "pre195"
    clock = FakeClock()
    with ReferenceStore(root, clock=clock, **FAST_ARGON) as store:
        issued = store.create_api_key(
            None, tenant_id="tn_acme", actor_id="actor_admin",
            roles=["tenant_admin"])
        admin = store.authenticate(issued["api_key"])
        _, researcher = make_principal(store, admin, "tn_acme", "actor_erin",
                                       ["researcher"])
        run = seed_succeeded(store, researcher,
                             put_dataset(store, researcher)["dataset_version_id"])
        key = issued["api_key"]
    # Open the pre-existing DB through History: additive migration only.
    with History.open(root, clock=clock, **FAST_ARGON) as hist:
        principal = hist.store.authenticate(key)
        got = hist.store.get_run(principal, run["run_id"])
        assert got["status"] == "succeeded"
        assert hist.list_overrides(principal, run["run_id"])["total"] == 0


# -- create: pending + binding discipline -------------------------------------

def test_create_pending_bound_projection(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full)
    created = hist.create_override(researcher, run["run_id"], **create_body())
    assert created["status"] == "pending"
    assert created["active"] is False
    assert created["watermark"] is None
    assert created["override_id"].startswith("ovr_")
    assert created["sentinel_decision_id"] == "sen_seed_1"
    assert created["evidence_snapshot_id"] == "evs_seed_1"
    assert created["evidence_hash"] == HASH
    assert created["candidate_fit_id"] == "fit_seed"
    assert created["effective_sample_id"] == "es_seed"
    assert created["justification"] == JUSTIFICATION
    assert created["justification_sha256"] == hashlib.sha256(
        JUSTIFICATION.encode()).hexdigest()
    assert created["justification_length"] == len(JUSTIFICATION)
    # Run created by actor_erin; same actor overrides → visible self_override.
    assert created["self_override"] is True
    assert created["robustness_required"] == [
        "differenced_representation_sensitivity_fit"]
    overlay = hist.run_overlay(researcher, run["run_id"])
    assert overlay["pending_override_id"] == created["override_id"]
    assert overlay["active_override_id"] is None
    assert overlay["watermark"] is None


def test_create_by_other_actor_not_self_override(full):
    hist, other = full["history"], full["other"]
    run = seed(full)
    created = hist.create_override(other, run["run_id"], **create_body())
    assert created["self_override"] is False


def test_create_requires_succeeded_run(full):
    hist, store, researcher = full["history"], full["store"], full["researcher"]
    version_id = full["version"]["dataset_version_id"]
    queued = make_run(store, researcher, version_id)
    with pytest.raises(StoreError) as e:
        hist.create_override(researcher, queued["run_id"], **create_body())
    assert err_code(e) == "RUN_NOT_TERMINAL"
    store.cancel_run(researcher, queued["run_id"])
    with pytest.raises(StoreError) as e2:
        hist.create_override(researcher, queued["run_id"], **create_body())
    assert err_code(e2) == "RUN_NOT_TERMINAL"


def test_create_stale_bindings_rejected_atomically(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full)
    for over in (
        {"evidence_hash": "f" * 64},
        {"evidence_snapshot_id": "evs_other"},
        {"sentinel_decision_id": "sen_other"},
        {"candidate_fit_id": "fit_other"},
        {"effective_sample_id": "es_other"},
    ):
        with pytest.raises(StoreError) as e:
            hist.create_override(researcher, run["run_id"], **create_body(**over))
        assert err_code(e) == "STALE_EVIDENCE", over
        assert e.value.http_status == 409
    # Atomic reject: nothing was written.
    assert hist.list_overrides(researcher, run["run_id"])["total"] == 0


def test_create_hard_block_and_ineligible(full):
    hist, researcher = full["history"], full["researcher"]
    blocked = seed(full, hard_block=True)
    with pytest.raises(StoreError) as e:
        hist.create_override(researcher, blocked["run_id"], **create_body())
    assert err_code(e) == "HARD_BLOCK" and e.value.http_status == 422
    endorsed = seed(full, run_disposition="endorsed", eligible_for_override=False)
    with pytest.raises(StoreError) as e2:
        hist.create_override(researcher, endorsed["run_id"], **create_body())
    assert err_code(e2) == "NOT_ELIGIBLE" and e2.value.http_status == 422


def test_create_ack_and_justification_rules(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full)
    with pytest.raises(StoreError) as e:
        hist.create_override(researcher, run["run_id"],
                             **create_body(justification="too short"))
    assert err_code(e) == "VALIDATION_FAILED"
    with pytest.raises(StoreError) as e2:
        hist.create_override(researcher, run["run_id"],
                             **create_body(acknowledgement_code="ACK_OVERRIDE_ROBUSTNESS_REQUIRED"))
    assert err_code(e2) == "VALIDATION_FAILED"
    with pytest.raises(StoreError) as e3:
        hist.create_override(researcher, run["run_id"],
                             **create_body(acknowledgement_code=True))
    assert err_code(e3) == "VALIDATION_FAILED"
    assert hist.list_overrides(researcher, run["run_id"])["total"] == 0
    ok = hist.create_override(researcher, run["run_id"], **create_body())
    assert ok["status"] == "pending"


def test_create_missing_sample_binding_never_invented(full):
    hist, researcher = full["history"], full["researcher"]
    # Stored decision carries no effective-sample identity: the record
    # cannot be bound and must be refused (not guessed from the iteration).
    run = seed(full, with_sample=False)
    with pytest.raises(StoreError) as e:
        hist.create_override(researcher, run["run_id"], **create_body())
    assert err_code(e) == "STALE_EVIDENCE"


def test_create_unbound_run_rejected(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full, bound=False)
    assert run["evidence_snapshot_id"] is None
    with pytest.raises(StoreError) as e:
        hist.create_override(researcher, run["run_id"], **create_body())
    assert err_code(e) == "STALE_EVIDENCE"
    with pytest.raises(StoreError) as e2:
        hist.record_explanation(
            researcher, run["run_id"], evidence_snapshot_id="evs_seed_1",
            evidence_hash=HASH, plan={"blocks": []})
    assert err_code(e2) == "STALE_EVIDENCE"


def test_one_live_override_then_revoke_allows_new(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full)
    first = hist.create_override(researcher, run["run_id"], **create_body())
    with pytest.raises(StoreError) as e:
        hist.create_override(researcher, run["run_id"], **create_body())
    assert err_code(e) == "OVERRIDE_EXISTS" and e.value.http_status == 409
    hist.revoke_override(researcher, run["run_id"], first["override_id"],
                         reason="superseded by re-review")
    second = hist.create_override(researcher, run["run_id"], **create_body())
    assert second["override_id"] != first["override_id"]
    assert second["status"] == "pending"
    listed = hist.list_overrides(researcher, run["run_id"])
    assert listed["total"] == 2
    revoked = hist.list_overrides(researcher, run["run_id"], status="revoked")
    assert revoked["total"] == 1
    page = hist.list_overrides(researcher, run["run_id"], limit=1, offset=1)
    assert page["total"] == 2 and len(page["items"]) == 1


# -- promote / reject -----------------------------------------------------------

def test_promote_derived_outcomes_watermark(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full)
    created = hist.create_override(researcher, run["run_id"], **create_body())
    promoted = hist.promote_override(researcher, run["run_id"],
                                     created["override_id"])
    assert promoted["status"] == "active"
    assert promoted["active"] is True
    assert promoted["watermark"] == WATERMARK_TEXT == "User-Overridden Model"
    assert promoted["promoted_at"] is not None
    assert promoted["robustness_completed"] == [
        "differenced_representation_sensitivity_fit"]
    overlay = hist.run_overlay(researcher, run["run_id"])
    assert overlay["active_override_id"] == created["override_id"]
    assert overlay["watermark"] == "User-Overridden Model"
    assert overlay["pending_override_id"] is None
    # Stored run/decision untouched by promotion.
    got = full["store"].get_run(researcher, run["run_id"])
    assert got["result_payload"]["sentinel_decision"]["run_disposition"] == \
        "rejected_recommendation"


def test_promote_explicit_outcomes_and_foreign_rejections(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full, diagnostics="not_run")
    created = hist.create_override(researcher, run["run_id"], **create_body())
    oid = created["override_id"]
    for bad in (
        good_outcome(candidate_fit_id="fit_other"),
        good_outcome(evidence_snapshot_id="evs_other"),
        good_outcome(evidence_hash="0" * 64, snapshot_hash="0" * 64),
        good_outcome(effective_sample_id="es_other"),
        good_outcome(decision_id="sen_other", sentinel_decision_id="sen_other"),
        good_outcome(execution="not_run"),
        good_outcome(name="some_other_check"),
        "differenced_representation_sensitivity_fit",  # bare string never counts
        True,
    ):
        with pytest.raises(StoreError) as e:
            hist.promote_override(researcher, run["run_id"], oid, outcomes=[bad])
        assert err_code(e) == "ROBUSTNESS_INCOMPLETE", bad
        # Atomic reject: still pending, nothing half-written.
        current = hist.get_override(researcher, run["run_id"], oid)
        assert current["status"] == "pending" and current["promoted_at"] is None
    promoted = hist.promote_override(researcher, run["run_id"], oid,
                                     outcomes=[good_outcome()])
    assert promoted["status"] == "active"
    # Dict-shaped outcomes also count.
    run2 = seed(full, diagnostics="not_run")
    created2 = hist.create_override(researcher, run2["run_id"], **create_body())
    promoted2 = hist.promote_override(
        researcher, run2["run_id"], created2["override_id"],
        outcomes={"differenced_representation_sensitivity_fit": good_outcome()})
    assert promoted2["status"] == "active"


def test_promote_missing_derived_robustness_then_reject(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full, diagnostics="not_run")
    created = hist.create_override(researcher, run["run_id"], **create_body())
    with pytest.raises(StoreError) as e:
        hist.promote_override(researcher, run["run_id"], created["override_id"])
    assert err_code(e) == "ROBUSTNESS_INCOMPLETE"
    rejected = hist.reject_override(researcher, run["run_id"],
                                    created["override_id"],
                                    reason="robustness_incomplete")
    assert rejected["status"] == "rejected"
    assert rejected["reject_reason"] == "robustness_incomplete"
    assert rejected["watermark"] is None
    overlay = hist.run_overlay(researcher, run["run_id"])
    assert overlay["pending_override_id"] is None
    assert overlay["watermark"] is None
    # A fresh override may be created after rejection.
    again = hist.create_override(researcher, run["run_id"], **create_body())
    assert again["status"] == "pending"
    actions = [i["action"] for i in
               full["store"].list_audit(researcher, run_id=run["run_id"],
                                        limit=100)["items"]]
    assert "override.rejected_incomplete" in actions
    assert "override.promoted" not in actions


def test_promote_non_pending_conflicts(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full)
    created = hist.create_override(researcher, run["run_id"], **create_body())
    hist.revoke_override(researcher, run["run_id"], created["override_id"])
    with pytest.raises(StoreError) as e:
        hist.promote_override(researcher, run["run_id"], created["override_id"])
    assert err_code(e) == "ALREADY_TERMINAL"
    run2 = seed(full)
    created2 = hist.create_override(researcher, run2["run_id"], **create_body())
    hist.promote_override(researcher, run2["run_id"], created2["override_id"])
    with pytest.raises(StoreError) as e2:
        hist.promote_override(researcher, run2["run_id"], created2["override_id"])
    assert err_code(e2) == "OVERRIDE_EXISTS"
    with pytest.raises(StoreError) as e3:
        hist.reject_override(researcher, run2["run_id"], created2["override_id"])
    assert err_code(e3) == "OVERRIDE_EXISTS"


def test_promote_after_payload_tamper_stale_and_unchanged(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full)
    created = hist.create_override(researcher, run["run_id"], **create_body())
    # Direct payload edit breaks the stored result hash binding.
    full["store"]._conn.execute(
        "UPDATE runs SET result_payload_json = result_payload_json || ' '"
        " WHERE run_id=?", (run["run_id"],))
    with pytest.raises(StoreError) as e:
        hist.promote_override(researcher, run["run_id"], created["override_id"])
    assert err_code(e) == "STALE_EVIDENCE"
    current = hist.get_override(researcher, run["run_id"], created["override_id"])
    assert current["status"] == "pending"
    assert current["promoted_at"] is None


# -- revoke -----------------------------------------------------------------------

def test_revoke_authority_and_state_rules(full):
    hist = full["history"]
    researcher, other, admin = full["researcher"], full["other"], full["admin"]
    run = seed(full)
    created = hist.create_override(researcher, run["run_id"], **create_body())
    with pytest.raises(StoreError) as e:
        hist.revoke_override(other, run["run_id"], created["override_id"])
    assert err_code(e) == "FORBIDDEN"
    promoted = hist.promote_override(researcher, run["run_id"],
                                     created["override_id"])
    assert promoted["status"] == "active"
    # Tenant admin may revoke someone else's active override.
    revoked = hist.revoke_override(admin, run["run_id"], created["override_id"],
                                   reason="governance review")
    assert revoked["status"] == "revoked"
    assert revoked["watermark"] is None
    assert revoked["revoke_reason"] == "governance review"
    overlay = hist.run_overlay(researcher, run["run_id"])
    assert overlay["watermark"] is None and overlay["active_override"] is None
    with pytest.raises(StoreError) as e2:
        hist.revoke_override(researcher, run["run_id"], created["override_id"])
    assert err_code(e2) == "ALREADY_TERMINAL"


# -- explanations -------------------------------------------------------------------

def test_record_explanation_bound_persistence(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full)
    plan = {"blocks": [{"kind": "disposition", "rule_ids": ["R-SEED"]},
                       {"kind": "watermark_note"}]}
    rec = hist.record_explanation(
        researcher, run["run_id"], evidence_snapshot_id="evs_seed_1",
        evidence_hash=HASH, mode="deterministic", intent="decision",
        plan=plan, fact_validation={"status": "pass", "checked_numbers": 6},
        citations=[{"evidence_ref": "diag_seed_robust", "field": "inference"}],
        renderer_id="deterministic_template")
    assert rec["explanation_id"].startswith("exp_")
    assert rec["sentinel_decision_id"] == "sen_seed_1"
    assert rec["evidence_snapshot_id"] == "evs_seed_1"
    assert rec["evidence_hash"] == HASH
    assert rec["plan"] == plan
    assert rec["actor_id"] == "actor_erin"
    fetched = hist.get_explanation(researcher, run["run_id"], rec["explanation_id"])
    assert fetched == rec
    listed = hist.list_explanations(researcher, run["run_id"])
    assert listed["total"] == 1 and listed["items"][0]["explanation_id"] == \
        rec["explanation_id"]
    actions = [i["action"] for i in
               full["store"].list_audit(researcher, run_id=run["run_id"],
                                        limit=100)["items"]]
    assert "explanation.created" in actions


def test_record_explanation_refusals(full):
    hist, researcher, viewer = full["history"], full["researcher"], full["viewer"]
    run = seed(full)
    base = {"evidence_snapshot_id": "evs_seed_1", "evidence_hash": HASH,
            "plan": {"blocks": []}}
    with pytest.raises(StoreError) as e:
        hist.record_explanation(researcher, run["run_id"],
                                **{**base, "evidence_hash": "0" * 64})
    assert err_code(e) == "STALE_EVIDENCE"
    with pytest.raises(StoreError) as e2:
        hist.record_explanation(researcher, run["run_id"], **{**base, "mode": "chatty"})
    assert err_code(e2) == "VALIDATION_FAILED"
    with pytest.raises(StoreError) as e3:
        hist.record_explanation(researcher, run["run_id"], **{**base, "intent": "feelings"})
    assert err_code(e3) == "VALIDATION_FAILED"
    with pytest.raises(StoreError) as e4:
        hist.record_explanation(researcher, run["run_id"],
                                raw_text={"prompt": "explain this please"}, **base)
    assert err_code(e4) == "VALIDATION_FAILED"
    with pytest.raises(StoreError) as e5:
        hist.record_explanation(viewer, run["run_id"], **base)
    assert err_code(e5) == "FORBIDDEN"
    assert hist.list_explanations(researcher, run["run_id"])["total"] == 0


# -- cross-tenant 404 -----------------------------------------------------------------

def test_cross_tenant_history_is_not_found(full):
    hist, store, b = full["history"], full["store"], full["b"]
    researcher = full["researcher"]
    run = seed(full)
    created = hist.create_override(researcher, run["run_id"], **create_body())
    hist.record_explanation(researcher, run["run_id"],
                            evidence_snapshot_id="evs_seed_1", evidence_hash=HASH,
                            plan={"blocks": []})
    exp_id = hist.list_explanations(researcher, run["run_id"])["items"][0][
        "explanation_id"]
    calls = (
        lambda: hist.create_override(b, run["run_id"], **create_body()),
        lambda: hist.get_override(b, run["run_id"], created["override_id"]),
        lambda: hist.list_overrides(b, run["run_id"]),
        lambda: hist.promote_override(b, run["run_id"], created["override_id"]),
        lambda: hist.reject_override(b, run["run_id"], created["override_id"]),
        lambda: hist.revoke_override(b, run["run_id"], created["override_id"]),
        lambda: hist.record_explanation(
            b, run["run_id"], evidence_snapshot_id="evs_seed_1",
            evidence_hash=HASH, plan={"blocks": []}),
        lambda: hist.get_explanation(b, run["run_id"], exp_id),
        lambda: hist.list_explanations(b, run["run_id"]),
        lambda: hist.run_overlay(b, run["run_id"]),
    )
    for call in calls:
        with pytest.raises(StoreError) as e:
            call()
        assert err_code(e) == "NOT_FOUND"
    # Tenant A state untouched by every cross-tenant attempt.
    assert hist.get_override(researcher, run["run_id"],
                             created["override_id"])["status"] == "pending"
    assert store.list_audit(b, run_id=run["run_id"])["total"] == 0
    assert hist.verify_history_audit(b)["entries"] == \
        store.verify_audit_chain(b)["entries"]


def test_wrong_run_binding_is_not_found(full):
    hist, researcher = full["history"], full["researcher"]
    run1, run2 = seed(full), seed(full)
    created = hist.create_override(researcher, run1["run_id"], **create_body())
    with pytest.raises(StoreError) as e:
        hist.get_override(researcher, run2["run_id"], created["override_id"])
    assert err_code(e) == "NOT_FOUND"
    with pytest.raises(StoreError) as e2:
        hist.promote_override(researcher, run2["run_id"], created["override_id"])
    assert err_code(e2) == "NOT_FOUND"


# -- audit: no plaintext, chain validity, tamper ---------------------------------------

def test_no_plaintext_justification_in_audit_chain(full):
    hist, store, researcher = full["history"], full["store"], full["researcher"]
    run = seed(full)
    created = hist.create_override(researcher, run["run_id"], **create_body(),
                                   request_id="req_hist_1")
    hist.promote_override(researcher, run["run_id"], created["override_id"])
    hist.record_explanation(researcher, run["run_id"],
                            evidence_snapshot_id="evs_seed_1", evidence_hash=HASH,
                            plan={"blocks": [{"kind": "watermark_note"}]})
    hist.revoke_override(researcher, run["run_id"], created["override_id"],
                         reason="review closed")
    items = store.list_audit(researcher, run_id=run["run_id"], limit=100)["items"]
    blob = json.dumps(items)
    assert "UNIQUEJUSTIFICATIONMARKER" not in blob
    assert JUSTIFICATION not in blob
    commitment = hashlib.sha256(JUSTIFICATION.encode()).hexdigest()
    assert commitment in blob  # only the commitment travels in the chain
    created_rows = [i for i in items if i["action"] == "override.created"]
    assert created_rows[0]["target_refs"]["justification_sha256"] == commitment
    assert created_rows[0]["target_refs"]["justification_length"] == len(JUSTIFICATION)
    for action in ("override.promoted", "explanation.created", "override.revoked"):
        assert any(i["action"] == action for i in items), action
    # Both store verifier and history verifier agree on the shared chain.
    store_verify = store.verify_audit_chain(researcher)
    hist_verify = hist.verify_history_audit(researcher)
    assert store_verify["valid"] is True and hist_verify["valid"] is True
    assert store_verify["head_hash"] == hist_verify["head_hash"]
    assert store_verify["entries"] == hist_verify["entries"]


def test_tampered_audit_detected_everywhere(full):
    hist, store, researcher = full["history"], full["store"], full["researcher"]
    run = seed(full)
    hist.create_override(researcher, run["run_id"], **create_body())
    assert hist.verify_history_audit(researcher)["valid"] is True
    store._conn.execute(
        "UPDATE audit SET action='override.promoted'"
        " WHERE action='override.created'")
    assert hist.verify_history_audit(researcher)["valid"] is False
    assert store.verify_audit_chain(researcher)["valid"] is False


def test_verify_database_file_and_tamper_evidence(full):
    hist, store, researcher = full["history"], full["store"], full["researcher"]
    run = seed(full)
    created = hist.create_override(researcher, run["run_id"], **create_body())
    db_path = full["root"] / "state" / "app.db"
    report = verify_database_file(db_path)
    assert report["valid"] is True
    assert report["tenants"]["tn_acme"]["valid"] is True
    assert report["commitment_failures"] == []
    # Tamper with the justification text only: commitment check catches it
    # even though the audit chain (which never held the text) still verifies.
    store._conn.execute(
        "UPDATE overrides SET justification='forged text that is long enough'"
        " WHERE override_id=?", (created["override_id"],))
    report2 = verify_database_file(db_path)
    assert report2["valid"] is False
    assert report2["commitment_failures"] == [created["override_id"]]
    assert report2["tenants"]["tn_acme"]["valid"] is True


# -- retention purge ---------------------------------------------------------------------

def test_retention_purge_expires_history_keeps_audit(full):
    hist, store = full["history"], full["store"]
    admin, researcher = full["admin"], full["researcher"]
    store.set_tenant_quotas(admin, retention_days=7)
    run = seed(full)
    hist.create_override(researcher, run["run_id"], **create_body())
    hist.record_explanation(researcher, run["run_id"],
                            evidence_snapshot_id="evs_seed_1", evidence_hash=HASH,
                            plan={"blocks": []})
    early = hist.purge_history(admin)
    assert early["purged_overrides"] == 0 and early["purged_explanations"] == 0
    with pytest.raises(StoreError) as e:
        hist.purge_history(researcher)
    assert err_code(e) == "FORBIDDEN"
    full["clock"].advance(8 * 86_400)
    purged = hist.purge_history(admin)
    assert purged["purged_overrides"] == 1
    assert purged["purged_explanations"] == 1
    assert hist.list_overrides(researcher, run["run_id"])["total"] == 0
    assert hist.list_explanations(researcher, run["run_id"])["total"] == 0
    # Audit survives with hashes; chain still verifies.
    assert hist.verify_history_audit(researcher)["valid"] is True
    assert store.verify_audit_chain(researcher)["valid"] is True
    actions = [i["action"] for i in store.list_audit(admin, limit=100)["items"]]
    assert "retention.purged" in actions
    report = verify_database_file(full["root"] / "state" / "app.db")
    assert report["valid"] is True


def test_tombstoned_run_justification_redacted_on_purge(full):
    hist, store = full["history"], full["store"]
    admin, researcher = full["admin"], full["researcher"]
    run = seed(full)
    create_args = {**create_body(), "idempotency_key": "deleted-create"}
    created = hist.create_override(researcher, run["run_id"], **create_args)
    hist.record_explanation(researcher, run["run_id"],
                            evidence_snapshot_id="evs_seed_1", evidence_hash=HASH,
                            plan={"blocks": []}, idempotency_key="deleted-explain")
    store.delete_run(researcher, run["run_id"])
    result = hist.purge_history(admin, retention_days=30)
    assert result["redacted_justifications"] == 0  # redacted in deletion transaction
    assert result["purged_overrides"] == 0  # still inside the window
    got = hist.get_override(researcher, run["run_id"], created["override_id"])
    assert got["justification"] == "[redacted]"
    assert got["justification_sha256"] == hashlib.sha256(
        JUSTIFICATION.encode()).hexdigest()
    with pytest.raises(StoreError) as err:
        hist.create_override(researcher, run["run_id"], **create_args)
    assert err_code(err) == "NOT_FOUND"
    assert not store._conn.execute("SELECT 1 FROM explanations WHERE run_id=?", (run["run_id"],)).fetchone()
    assert not store._conn.execute(
        "SELECT 1 FROM idempotency WHERE target=? AND method IN ('create_override','record_explanation')",
        (run["run_id"],),
    ).fetchone()
    # Tombstoned run itself reads as NOT_FOUND through run-scoped lists.
    with pytest.raises(StoreError) as e:
        hist.list_overrides(researcher, run["run_id"])
    assert err_code(e) == "NOT_FOUND"
    report = verify_database_file(full["root"] / "state" / "app.db")
    assert report["valid"] is True
    assert report["commitment_failures"] == []


# -- idempotency / roles -------------------------------------------------------------------

def test_create_override_idempotency(full):
    hist, researcher = full["history"], full["researcher"]
    run = seed(full)
    first = hist.create_override(researcher, run["run_id"], **create_body(),
                                 idempotency_key="ov-key-1")
    second = hist.create_override(researcher, run["run_id"], **create_body(),
                                  idempotency_key="ov-key-1")
    assert first == second
    assert hist.list_overrides(researcher, run["run_id"])["total"] == 1
    with pytest.raises(StoreError) as e:
        hist.create_override(
            researcher, run["run_id"],
            **create_body(justification=JUSTIFICATION + " Extra sentence here."),
            idempotency_key="ov-key-1")
    assert err_code(e) == "IDEMPOTENCY_CONFLICT"


def test_viewer_reads_but_cannot_mutate(full):
    hist, researcher, viewer = full["history"], full["researcher"], full["viewer"]
    run = seed(full)
    created = hist.create_override(researcher, run["run_id"], **create_body())
    assert hist.list_overrides(viewer, run["run_id"])["total"] == 1
    assert hist.get_override(viewer, run["run_id"],
                             created["override_id"])["status"] == "pending"
    for call in (
        lambda: hist.create_override(viewer, run["run_id"], **create_body()),
        lambda: hist.promote_override(viewer, run["run_id"], created["override_id"]),
        lambda: hist.reject_override(viewer, run["run_id"], created["override_id"]),
        lambda: hist.revoke_override(viewer, run["run_id"], created["override_id"]),
        lambda: hist.record_explanation(
            viewer, run["run_id"], evidence_snapshot_id="evs_seed_1",
            evidence_hash=HASH, plan={"blocks": []}),
    ):
        with pytest.raises(StoreError) as e:
            call()
        assert err_code(e) == "FORBIDDEN"


# -- persistence across reopen --------------------------------------------------------------

def test_history_survives_reopen(tmp_path):
    root = tmp_path / "reopen"
    clock = FakeClock()
    with History.open(root, clock=clock, **FAST_ARGON) as hist:
        store = hist.store
        issued = store.create_api_key(
            None, tenant_id="tn_acme", actor_id="actor_admin",
            roles=["tenant_admin"])
        admin_key = issued["api_key"]
        admin = store.authenticate(admin_key)
        _, researcher = make_principal(store, admin, "tn_acme", "actor_erin",
                                       ["researcher"])
        version = put_dataset(store, researcher)
        run = seed_succeeded(store, researcher, version["dataset_version_id"])
        created = hist.create_override(researcher, run["run_id"], **create_body())
        promoted = hist.promote_override(researcher, run["run_id"],
                                         created["override_id"])
        assert promoted["status"] == "active"
        hist.record_explanation(researcher, run["run_id"],
                                evidence_snapshot_id="evs_seed_1",
                                evidence_hash=HASH, plan={"blocks": []})
        override_id = created["override_id"]
    with History.open(root, clock=clock, **FAST_ARGON) as hist2:
        principal = hist2.store.authenticate(admin_key)
        # Admin principal reads the researcher's history after reopen.
        got = hist2.get_override(principal, run["run_id"], override_id)
        assert got["status"] == "active"
        assert got["watermark"] == "User-Overridden Model"
        assert got["justification"] == JUSTIFICATION
        overlay = hist2.run_overlay(principal, run["run_id"])
        assert overlay["active_override_id"] == override_id
        assert hist2.list_explanations(principal, run["run_id"])["total"] == 1
        assert hist2.verify_history_audit(principal)["valid"] is True
        # Revoke works on the reopened instance too.
        revoked = hist2.revoke_override(principal, run["run_id"], override_id)
        assert revoked["status"] == "revoked"
    report = verify_database_file(root / "state" / "app.db")
    assert report["valid"] is True


# -- concurrency: promote vs reject exactly one wins ------------------------------------------

def test_threaded_promote_vs_reject_exactly_one_terminal(full):
    hist, researcher = full["history"], full["researcher"]
    for _ in range(5):
        run = seed(full)
        created = hist.create_override(researcher, run["run_id"], **create_body())
        oid = created["override_id"]
        barrier = threading.Barrier(2)
        outcomes: dict = {}

        def do_promote():
            barrier.wait(timeout=10)
            try:
                outcomes["promote"] = hist.promote_override(
                    researcher, run["run_id"], oid)["status"]
            except StoreError as exc:
                outcomes["promote_error"] = exc.code

        def do_reject():
            barrier.wait(timeout=10)
            try:
                outcomes["reject"] = hist.reject_override(
                    researcher, run["run_id"], oid,
                    reason="robustness_incomplete")["status"]
            except StoreError as exc:
                outcomes["reject_error"] = exc.code

        t1 = threading.Thread(target=do_promote)
        t2 = threading.Thread(target=do_reject)
        t1.start(); t2.start(); t1.join(timeout=20); t2.join(timeout=20)
        successes = [v for k, v in outcomes.items() if not k.endswith("_error")]
        assert len(successes) == 1, outcomes
        final = hist.get_override(researcher, run["run_id"], oid)
        assert final["status"] == successes[0]
        assert final["status"] in ("active", "rejected")
        if final["status"] == "active":
            assert final["watermark"] == "User-Overridden Model"
        else:
            assert final["watermark"] is None
    assert hist.verify_history_audit(researcher)["valid"] is True


# -- module boundary ----------------------------------------------------------------------------

def test_no_statistical_or_http_imports():
    source = (pathlib.Path(__file__).resolve().parents[1] / "econo"
              / "history.py").read_text()
    for forbidden in ("import subprocess", "from fastapi", "import statsmodels",
                      "import pandas", "import numpy", "os.system", "eval(", "exec("):
        assert forbidden not in source, forbidden
    subprocess.run(
        [sys.executable, "-c", "import sys; import econo.history; "
         "assert not {'statsmodels', 'pandas', 'numpy', 'fastapi'} "
         "& sys.modules.keys()"],
        cwd=pathlib.Path(__file__).resolve().parents[1], check=True,
    )


def test_public_signatures_and_constants(full):
    import inspect

    for method in ("open", "from_store", "create_override", "get_override",
                   "list_overrides", "promote_override", "reject_override",
                   "revoke_override", "record_explanation", "get_explanation",
                   "list_explanations", "run_overlay", "purge_history",
                   "verify_history_audit", "close"):
        assert callable(getattr(History, method)), method
    assert WATERMARK_TEXT == "User-Overridden Model"
    sig = inspect.signature(History.create_override)
    for name in ("principal", "run_id", "justification", "acknowledgement_code",
                 "evidence_snapshot_id", "evidence_hash", "idempotency_key"):
        assert name in sig.parameters, name
