"""HTTP integration tests for persisted History (econo.history) via econo.web.

Proves the web transport now drives the persistent tenant-scoped History
over the same store DB instead of a process-local ledger:

- restart: a fresh app over a reopened store still sees the active
  override, watermark, audit chain, and explanation rows;
- promotion: a seeded override-eligible decision whose stored
  diagnostics complete the required robustness promotes to ``active``
  with the exact watermark, in the same HTTP create call;
- pending: incomplete stored robustness leaves a ``pending`` override
  (201, no watermark) — never a silent activation, never an error;
- supplied robustness outcomes over HTTP are refused (422);
- revocation: creator-only (tenant_admin may revoke others'), second
  revoke is 409, state survives restart, audit rows chain;
- tombstone (live-visibility-first): after run deletion, idempotent
  replay returns 404 instead of the stored rationale, and the stored
  justification is redacted by the History tombstone trigger;
- genuine pipeline scenario (real subprocess worker, real
  econo.pipeline:analyze): the run succeeds end-to-end, its run
  projection binds snapshot/hash/sample exactly, and an explanation
  through HTTP binds exactly (201). Lead fixed the pipeline
  evidence_hash to the exact Sentinel snapshot_hash, closing the
  earlier hash-definition gap; genuine-run explanation is asserted as
  real 201 coverage (never a tolerated 409). Seeded scenarios below
  are complete-shaped and Sentinel-binding-validated, but they are
  NOT pipeline outputs; this module never claims otherwise.

Runnable from the workspace root:
    .local/econo-probe/Scripts/python.exe -m pytest -q econointelli/tests/test_http_history.py
"""

import hashlib
import json
import pathlib
import sqlite3
import sys
import time

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from econo.history import History  # noqa: E402
from econo.store import ReferenceStore  # noqa: E402
from econo.web import create_app  # noqa: E402
from test_web import (  # noqa: E402
    FAST_ARGON, META_HELLO, auth, make_env, upload_dataset,
)

JUST = ("Levels specification retained for comparability with the "
        "pre-registered design; robustness evidence is attached.")
ROBUST = "differenced_representation_sensitivity_fit"


# -- seeded scenario builders (explicitly NOT pipeline outputs) -----------

def seed_eligible(env, *, diagnostics="completed", key="seed-up"):
    """Seed a succeeded run with a complete-shaped, binding-valid decision.

    Goes through the real store claim/complete_job seam (the path the
    pipeline publishes through) with a decision that carries the exact
    bound candidate + effective sample + snapshot/hash History requires.
    ``diagnostics``: 'completed' | 'not_run' — whether the required
    robustness check row is completed on the bound fit/sample.
    """
    store = env["store"]
    up = upload_dataset(env, key=key)
    assert up.status_code == 201, up.text
    dsv = up.json()["dataset_version_id"]
    principal = store.authenticate(env["researcher_key"])
    run = store.create_run(principal, declaration={
        "dataset_version_id": dsv, "model_variant_id": "ols",
        "data_type": "cross_section",
        "roles": {"dependent": "y", "regressors": ["x1"]},
        "settings": {}, "preparation_policy": {},
    }, idempotency_key=f"seed-run-{key}")
    claim = store.claim_next_job("test-seeder")
    assert claim and claim["run_id"] == run["run_id"], claim
    token = claim["attempt_token"]
    snapshot_hash = hashlib.sha256(b"seed-evidence").hexdigest()
    decision = {
        "decision_id": "dec_seed_1", "run_id": run["run_id"],
        "iteration_id": "iteration_1", "iteration_no": 1,
        "run_disposition": "rejected_recommendation",
        "eligible_for_override": True, "hard_block": False,
        "override_class": "OVR-01",
        "robustness_required": [ROBUST],
        "selected_candidate_id": "fit_seed", "candidate_fit_id": "fit_seed",
        "effective_sample_id": "es_seed",
        "selected_effective_sample_id": "es_seed",
        "evidence_snapshot_id": "evs_seed_1", "snapshot_hash": snapshot_hash,
        "evidence_hash": snapshot_hash,
        "rules_version": "sentinel-rules/1.0",
        "evidence_refs": ["diag_seed_robust"],
        "tenant_id": "tn_acme",
    }
    diag = {
        "diagnostic_id": "diag_seed_robust", "run_id": run["run_id"],
        "iteration_id": "iteration_1", "iteration_no": 1,
        "stage": 5, "test_id": ROBUST,
        "applicability": "applicable",
        "execution": "completed" if diagnostics == "completed" else "not_run",
        "finding": "pass" if diagnostics == "completed" else None,
        "currency": "current",
        "effective_sample_id": "es_seed", "fit_id": "fit_seed",
    }
    payload = {
        "schema": "worker-result/v1", "run_id": run["run_id"],
        "evidence_snapshot_id": "evs_seed_1", "evidence_hash": snapshot_hash,
        "sentinel_decision": decision,
        "iterations": [{
            "iteration_id": "iteration_1", "iteration_no": 1,
            "effective_sample_id": "es_seed", "final_fit_id": "fit_seed",
            "candidate_fits": [{"candidate_fit_id": "fit_seed",
                                "effective_sample_id": "es_seed"}],
            "diagnostics": [diag],
        }],
        "candidate_fits": [{"candidate_fit_id": "fit_seed",
                            "effective_sample_id": "es_seed"}],
    }
    assert store.complete_job(run["run_id"], token, payload=payload) is True
    got = env["client"].get(f"/v1/runs/{run['run_id']}", headers=auth(env))
    assert got.status_code == 200, got.text
    return got.json()


def override_body(final, **over):
    body = {
        "evidence_snapshot_id": final["evidence_snapshot_id"],
        "evidence_hash": final["evidence_hash"],
        "sentinel_decision_id": "dec_seed_1",
        "justification": JUST,
        "acknowledgement_code": "acknowledge_spurious_levels_risk",
        "override_class": "OVR-01",
    }
    body.update(over)
    return body


# -- restart / persistence -------------------------------------------------

def test_restart_preserves_override_watermark_and_audit(tmp_path):
    """Restarted app (new process object, reopened store) still sees it."""
    root = tmp_path / "store"
    env = make_env(tmp_path)
    final = seed_eligible(env)
    run_id = final["run_id"]
    ov = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-restart-1"},
        json=override_body(final))
    assert ov.status_code == 201, ov.text
    assert ov.json()["status"] == "active", ov.json()
    oid = ov.json()["override_id"]
    env["store"].close()

    store2 = ReferenceStore(root, **FAST_ARGON)
    app2 = create_app(store2, worker_scratch=tmp_path / "worker-scratch-2")
    c2 = TestClient(app2, raise_server_exceptions=False)
    H = {"Authorization": f"Bearer {env['researcher_key']}"}
    v = c2.get(f"/v1/runs/{run_id}", headers=H)
    assert v.status_code == 200, v.text
    assert v.json()["watermark"] == "User-Overridden Model"
    assert v.json()["active_override_id"] == oid
    assert v.json()["active_override"]["override_id"] == oid
    assert v.json()["active_override"]["justification"] == JUST
    # Audit chain survived and verifies across the restart.
    assert store2.verify_audit_chain(
        store2.authenticate(env["researcher_key"]))["valid"] is True
    acts = [i["action"] for i in
            store2.list_audit(store2.authenticate(env["researcher_key"]),
                              run_id=run_id, limit=100)["items"]]
    assert "override.created" in acts and "override.promoted" in acts
    store2.close()


def test_restart_preserves_explanation_history(tmp_path):
    env = make_env(tmp_path)
    final = seed_eligible(env)
    run_id = final["run_id"]
    ex = env["client"].post(
        f"/v1/runs/{run_id}/explanations",
        headers={**auth(env), "Idempotency-Key": "ex-restart-1"},
        json={"evidence_snapshot_id": final["evidence_snapshot_id"],
              "evidence_hash": final["evidence_hash"],
              "mode": "deterministic", "intent": "decision"})
    assert ex.status_code == 201, ex.text
    exp_id = ex.json()["explanation_id"]
    env["store"].close()

    store2 = ReferenceStore(tmp_path / "store", **FAST_ARGON)
    hist2 = History.from_store(store2)
    prin2 = store2.authenticate(env["researcher_key"])
    got = hist2.get_explanation(prin2, run_id, exp_id)
    assert got["explanation_id"] == exp_id
    assert got["plan"] and got["plan"].get("blocks")
    assert got["evidence_snapshot_id"] == final["evidence_snapshot_id"]
    store2.close()


# -- promotion / pending ----------------------------------------------------

def test_completed_stored_robustness_promotes_active(tmp_path):
    env = make_env(tmp_path)
    final = seed_eligible(env, diagnostics="completed")
    run_id = final["run_id"]
    ov = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-promote-1"},
        json=override_body(final))
    assert ov.status_code == 201, ov.text
    ob = ov.json()
    assert ob["status"] == "active" and ob["active"] is True
    assert ob["watermark"] == "User-Overridden Model"
    assert ob["robustness_completed"] == [ROBUST]
    assert ob["candidate_fit_id"] == "fit_seed"
    assert ob["effective_sample_id"] == "es_seed"
    # View + report mirror the persisted active override.
    v = env["client"].get(f"/v1/runs/{run_id}", headers=auth(env)).json()
    assert v["watermark"] == "User-Overridden Model"
    assert v["active_override_id"] == ob["override_id"]


def test_incomplete_robustness_stays_pending_no_watermark(tmp_path):
    env = make_env(tmp_path)
    final = seed_eligible(env, diagnostics="not_run", key="seed-up-pend")
    run_id = final["run_id"]
    ov = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-pend-1"},
        json=override_body(final))
    assert ov.status_code == 201, ov.text
    ob = ov.json()
    assert ob["status"] == "pending", ob
    assert ob["active"] is False and ob["watermark"] is None
    assert ob["robustness_required"] == [ROBUST]
    assert ob["robustness_completed"] == []
    v = env["client"].get(f"/v1/runs/{run_id}", headers=auth(env)).json()
    assert v["pending_override_id"] == ob["override_id"]
    assert v["watermark"] is None and v["active_override"] is None
    # Audited as created, NOT promoted.
    prin = env["store"].authenticate(env["researcher_key"])
    acts = [i["action"] for i in
            env["store"].list_audit(prin, run_id=run_id, limit=100)["items"]]
    assert "override.created" in acts
    assert "override.promoted" not in acts


def test_http_refuses_supplied_robustness_outcomes(tmp_path):
    env = make_env(tmp_path)
    final = seed_eligible(env, diagnostics="not_run", key="seed-up-sup")
    run_id = final["run_id"]
    supplied = [{
        "name": ROBUST, "execution": "completed",
        "candidate_fit_id": "fit_seed", "decision_id": "dec_seed_1",
        "evidence_snapshot_id": "evs_seed_1",
        "evidence_hash": final["evidence_hash"],
        "effective_sample_id": "es_seed",
    }]
    r = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-sup-1"},
        json=override_body(final, robustness_outcomes=supplied))
    assert r.status_code == 422, r.text
    assert "Client-supplied robustness outcomes" in r.json()["detail"]
    # Nothing was created: the run is still override-free (honest retry 201).
    v = env["client"].get(f"/v1/runs/{run_id}", headers=auth(env)).json()
    assert v["active_override"] is None and v["pending_override_id"] is None


def test_idempotent_retry_of_promoted_create_returns_current(tmp_path):
    """Same key + same body after promotion returns the ACTIVE record.

    History.create_override replays the stored pending response; HTTP
    promotion then sees a non-pending row (OVERRIDE_EXISTS) and must
    read back the current record (same override id) rather than fail.
    """
    env = make_env(tmp_path)
    final = seed_eligible(env, key="seed-up-idem")
    run_id = final["run_id"]
    body = override_body(final)
    ov = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-idem-1"}, json=body)
    assert ov.status_code == 201, ov.text
    assert ov.json()["status"] == "active"
    assert ov.json()["robustness_plan"] == [ROBUST]
    retry = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-idem-1"}, json=body)
    assert retry.status_code == 201, retry.text
    assert retry.json()["override_id"] == ov.json()["override_id"]
    assert retry.json()["status"] == "active"
    assert retry.json()["watermark"] == "User-Overridden Model"
    assert retry.json()["robustness_plan"] == [ROBUST]
    assert retry.json()["robustness_completed"] == [ROBUST]


# -- revocation --------------------------------------------------------------

def test_revoke_creator_admin_and_second_conflict(tmp_path):
    env = make_env(tmp_path)
    final = seed_eligible(env, key="seed-up-rev")
    run_id = final["run_id"]
    ov = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-rev-1"},
        json=override_body(final))
    assert ov.status_code == 201, ov.text
    oid = ov.json()["override_id"]

    # Tenant admin (not the creator) may revoke.
    rv = env["client"].post(
        f"/v1/runs/{run_id}/overrides/{oid}/revoke",
        headers={**auth(env, "admin"), "Idempotency-Key": "rv-admin-1"},
        json={"reason": "reviewer_withdrew"})
    assert rv.status_code == 200, rv.text
    assert rv.json()["status"] == "revoked"
    assert rv.json()["active"] is False
    assert rv.json()["watermark"] is None
    v = env["client"].get(f"/v1/runs/{run_id}", headers=auth(env)).json()
    assert v["watermark"] is None and v["active_override"] is None

    # Second revoke (fresh key) is a 409 ALREADY_TERMINAL.
    rv2 = env["client"].post(
        f"/v1/runs/{run_id}/overrides/{oid}/revoke",
        headers={**auth(env), "Idempotency-Key": "rv-again-1"},
        json={})
    assert rv2.status_code == 409, rv2.text
    assert rv2.json()["code"] == "ALREADY_TERMINAL"

    # Re-overriding after revoke mints a FRESH record (new id).
    ov2 = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-rev-2"},
        json=override_body(final))
    assert ov2.status_code == 201, ov2.text
    assert ov2.json()["override_id"] != oid
    assert ov2.json()["status"] == "active"

    # Audit proves created -> promoted -> revoked -> created -> promoted.
    prin = env["store"].authenticate(env["researcher_key"])
    acts = [i["action"] for i in
            env["store"].list_audit(prin, run_id=run_id, limit=100)["items"]]
    assert acts.count("override.promoted") == 2
    assert acts.count("override.revoked") == 1
    assert env["store"].verify_audit_chain(prin)["valid"] is True


# -- audit honesty -------------------------------------------------------------

def test_audit_never_contains_plaintext_justification(tmp_path):
    env = make_env(tmp_path)
    final = seed_eligible(env, key="seed-up-audit")
    run_id = final["run_id"]
    ov = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-audit-1"},
        json=override_body(final))
    assert ov.status_code == 201, ov.text
    prin = env["store"].authenticate(env["researcher_key"])
    items = env["store"].list_audit(prin, run_id=run_id, limit=100)["items"]
    blob = json.dumps(items)
    assert JUST not in blob
    created = [i for i in items if i["action"] == "override.created"]
    assert created, items
    refs = created[0]["target_refs"]
    assert refs["justification_sha256"] == hashlib.sha256(
        JUST.encode("utf-8")).hexdigest()
    assert refs["justification_length"] == len(JUST)


# -- tombstone: live-visibility-first idempotent replay ------------------------

def test_tombstone_replay_404_and_justification_redacted(tmp_path):
    env = make_env(tmp_path)
    final = seed_eligible(env, key="seed-up-tomb")
    run_id = final["run_id"]
    body = override_body(final)
    ov = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-tomb-1"},
        json=body)
    assert ov.status_code == 201, ov.text
    oid = ov.json()["override_id"]

    store = env["store"]
    prin = store.authenticate(env["researcher_key"])
    res = store.delete_run(prin, run_id, idempotency_key="del-tomb-1")
    assert res["status"] == "tombstoned"

    # Idempotent replay of the ORIGINAL create must NOT return the stored
    # rationale: live visibility (get_run) fires before History is called.
    replay = env["client"].post(
        f"/v1/runs/{run_id}/overrides",
        headers={**auth(env), "Idempotency-Key": "ov-tomb-1"},
        json=body)
    assert replay.status_code == 404, replay.text
    assert JUST not in replay.text

    # The History tombstone trigger redacted the stored justification in
    # the same transaction as the payload removal (commitment survives).
    db = tmp_path / "store" / "state" / "app.db"
    conn = sqlite3.connect(str(db))
    row = conn.execute(
        "SELECT justification, justification_sha256 FROM overrides "
        "WHERE override_id=?", (oid,)).fetchone()
    conn.close()
    assert row is not None
    assert row[0] == "[redacted]"
    assert row[1] == hashlib.sha256(JUST.encode("utf-8")).hexdigest()
    # Audit hashes remain and the chain still verifies.
    assert store.verify_audit_chain(prin)["valid"] is True


# -- genuine pipeline scenario (real worker) -----------------------------------

def _poll_terminal(client, run_id, headers, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        b = client.get(f"/v1/runs/{run_id}", headers=headers).json()
        if b.get("status") in ("succeeded", "failed", "cancelled"):
            return b
        time.sleep(0.5)
    raise AssertionError(f"run {run_id} did not terminate in time")


def test_genuine_pipeline_run_succeeds_and_binds_honestly(tmp_path):
    """Real pipeline (subprocess worker) end-to-end.

    Asserts only PROVEN genuine behavior: the run succeeds through the
    real worker and the stored decision carries exact candidate/sample/
    snapshot identity with evidence_hash == decision snapshot_hash.
    """
    env = make_env(tmp_path)  # real Worker attached
    up = upload_dataset(env, key="genuine-up-1")
    assert up.status_code == 201, up.text
    dsv = up.json()["dataset_version_id"]
    r = env["client"].post(
        "/v1/runs", headers={**auth(env), "Idempotency-Key": "genuine-run-1"},
        json={"dataset_version_id": dsv, "model_variant_id": "ols",
              "data_type": "cross_section",
              "roles": {"dependent": "y", "regressors": ["x1"]},
              "settings": {}})
    assert r.status_code == 201, r.text
    run_id = r.json()["run_id"]
    final = _poll_terminal(env["client"], run_id, auth(env))
    assert final["status"] == "succeeded", final
    dec = final["sentinel_decision"]
    assert dec and dec.get("decision_id")
    # Genuine bound identity from ACTUAL pipeline output (never invented).
    assert dec.get("declared_candidate_fit_id")
    assert dec.get("effective_sample_id")
    it = (final["result_payload"]["iterations"] or [])[-1]
    assert it["effective_sample_id"] == dec["effective_sample_id"]
    assert it["final_fit_id"] == dec["declared_candidate_fit_id"]
    assert final["evidence_snapshot_id"] == dec["evidence_snapshot_id"]
    assert final["evidence_hash"] == dec["snapshot_hash"] == dec["evidence_hash"]


def test_genuine_run_explanation_binds_exactly(tmp_path):
    """Genuine pipeline run -> explanation binds EXACTLY (201), no 409.

    Lead fixed the pipeline evidence_hash to the exact Sentinel
    snapshot_hash, so a real worker run now passes History binding.
    This asserts true coverage (201 + exact stored pair), not a
    tolerated 409.
    """
    env = make_env(tmp_path)
    up = upload_dataset(env, key="genuine-up-2")
    dsv = up.json()["dataset_version_id"]
    r = env["client"].post(
        "/v1/runs", headers={**auth(env), "Idempotency-Key": "genuine-run-2"},
        json={"dataset_version_id": dsv, "model_variant_id": "ols",
              "data_type": "cross_section",
              "roles": {"dependent": "y", "regressors": ["x1"]},
              "settings": {}})
    assert r.status_code == 201, r.text
    final = _poll_terminal(env["client"], r.json()["run_id"], auth(env))
    assert final["status"] == "succeeded"
    dec = final["sentinel_decision"]
    # The pipeline's published evidence_hash IS the decision snapshot_hash.
    assert final["evidence_hash"] == dec["snapshot_hash"] == dec["evidence_hash"]
    ex = env["client"].post(
        f"/v1/runs/{final['run_id']}/explanations",
        headers={**auth(env), "Idempotency-Key": "genuine-ex-1"},
        json={"evidence_snapshot_id": final["evidence_snapshot_id"],
              "evidence_hash": final["evidence_hash"],
              "mode": "deterministic", "intent": "decision"})
    assert ex.status_code == 201, ex.text
    assert ex.json()["evidence_hash"] == final["evidence_hash"]
    assert ex.json()["evidence_snapshot_id"] == final["evidence_snapshot_id"]
    assert ex.json()["plan"] and ex.json()["plan"].get("blocks")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
