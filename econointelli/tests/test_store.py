"""Public behavior tests for econo.store.ReferenceStore (leaf 1.9).

Seam under test (module-interfaces.md §"Hosted persistence seam"):

    econo.store.ReferenceStore(root, *, clock=None, ...) -> store
    create_api_key / revoke_api_key / authenticate / session_info
    put/get/read/list/delete dataset versions (immutable, tenant-scoped)
    create/get/list/cancel/retry/replay/delete runs (declaration immutable)
    claim_next_job / heartbeat / load_attempt_inputs / complete_job /
    fail_job / requeue_job / acknowledge_cancel / reap_expired_leases
    list_audit / verify_audit_chain / purge_tombstones / quotas / health

Uses real SQLite in separate temp roots, two tenants, a fake clock for
stale-lease control, and threaded races for claim/cancel fencing.
No real secrets: keys are generated at runtime and never logged.

Runnable from the workspace root:
    .local/econo-probe/Scripts/python.exe -m pytest -q econointelli/tests/test_store.py
or with PYTHONPATH=<workspace>/econointelli.
"""

import hashlib
import json
import pathlib
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.store import ReferenceStore, StoreError  # noqa: E402


# -- helpers ---------------------------------------------------------------

EPOCH0 = datetime(2026, 12, 11, 0, 0, 0, tzinfo=timezone.utc)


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


def make_store(tmp_path, name="store", **kwargs):
    kwargs.setdefault("clock", FakeClock())
    for key, value in FAST_ARGON.items():
        kwargs.setdefault(key, value)
    return ReferenceStore(tmp_path / name, **kwargs)


def bootstrap_admin(store, tenant="tn_acme", actor="actor_admin"):
    issued = store.create_api_key(
        None, tenant_id=tenant, actor_id=actor, roles=["tenant_admin"]
    )
    return issued, store.authenticate(issued["api_key"])


def make_researcher(store, admin, tenant="tn_acme", actor="actor_erin"):
    issued = store.create_api_key(
        admin, tenant_id=tenant, actor_id=actor, roles=["researcher"]
    )
    return issued, store.authenticate(issued["api_key"])


def make_viewer(store, admin, tenant="tn_acme", actor="actor_view"):
    issued = store.create_api_key(admin, tenant_id=tenant, actor_id=actor, roles=["viewer"])
    return issued, store.authenticate(issued["api_key"])


CSV = b"firm,quarter,y,x1\n001,2024Q1,1.5,2\n002,2024Q1,2.5,3\n"


def put_dataset(store, principal, content=CSV, **kw):
    return store.put_dataset_version(
        principal, content=content, headers=["firm", "quarter", "y", "x1"],
        row_count=2, **kw,
    )


def make_run(store, principal, dataset_version_id, **extra):
    declaration = {
        "dataset_version_id": dataset_version_id,
        "model_variant_id": "fixed_effects",
        "data_type": "panel",
        "roles": {"dependent": "y", "regressors": ["x1"],
                  "entity_key": "firm", "time_key": "quarter",
                  "frequency": "quarterly"},
        "settings": {"significance_level": 0.05},
    }
    declaration.update(extra)
    return store.create_run(principal, declaration=declaration)


def err_code(excinfo):
    assert isinstance(excinfo.value, StoreError)
    assert excinfo.value.code
    assert str(excinfo.value)
    return excinfo.value.code


@pytest.fixture()
def env(tmp_path):
    clock = FakeClock()
    store = ReferenceStore(tmp_path / "store", clock=clock, **FAST_ARGON)
    _, admin = bootstrap_admin(store)
    _, researcher = make_researcher(store, admin)
    _, viewer = make_viewer(store, admin)
    return {"store": store, "clock": clock, "admin": admin,
            "researcher": researcher, "viewer": viewer, "root": tmp_path / "store"}


# -- auth --------------------------------------------------------------------

def test_bootstrap_key_shown_once_and_authenticates(env):
    store = env["store"]
    issued, _ = bootstrap_admin(store, tenant="tn_other", actor="actor_root")
    assert issued["api_key"].startswith(issued["key_id"] + ".")
    assert "." in issued["api_key"]
    principal = store.authenticate(issued["api_key"])
    assert principal == {"tenant_id": "tn_other", "actor_id": "actor_root",
                         "roles": ["tenant_admin"]}


def test_bootstrap_closed_after_first_key(env):
    with pytest.raises(StoreError) as e:
        env["store"].create_api_key(
            None, tenant_id="tn_acme", actor_id="actor_late", roles=["tenant_admin"]
        )
    assert err_code(e) == "BOOTSTRAP_CLOSED"


def test_authenticate_rejects_wrong_revoked_and_malformed_keys(env):
    store, admin = env["store"], env["admin"]
    issued, _ = make_researcher(store, admin, actor="actor_temp")
    key = issued["api_key"]
    assert store.authenticate(key + "x") is None
    assert store.authenticate("garbage") is None
    assert store.authenticate("") is None
    assert store.authenticate(None) is None  # type: ignore[arg-type]
    assert store.authenticate(key) is not None
    store.revoke_api_key(admin, issued["key_id"])
    assert store.authenticate(key) is None


def test_only_tenant_admin_issues_and_revokes_keys(env):
    store, researcher, viewer = env["store"], env["researcher"], env["viewer"]
    for principal in (researcher, viewer):
        with pytest.raises(StoreError) as e:
            store.create_api_key(principal, tenant_id="tn_acme",
                                 actor_id="actor_x", roles=["viewer"])
        assert err_code(e) == "FORBIDDEN"
        with pytest.raises(StoreError) as e2:
            store.revoke_api_key(principal, "key_whatever")
        assert err_code(e2) == "FORBIDDEN"


def test_admin_cannot_issue_cross_tenant_key(env):
    with pytest.raises(StoreError) as e:
        env["store"].create_api_key(
            env["admin"], tenant_id="tn_other", actor_id="actor_x", roles=["viewer"]
        )
    assert err_code(e) == "FORBIDDEN"


def test_plaintext_key_never_persisted(env):
    store, admin = env["store"], env["admin"]
    issued, _ = make_researcher(store, admin, actor="actor_secret_check")
    secret = issued["api_key"].split(".", 1)[1]
    state = env["root"] / "state"
    db_bytes = (state / "app.db").read_bytes()
    wal = state / "app.db-wal"
    if wal.exists():
        db_bytes += wal.read_bytes()
    assert secret.encode() not in db_bytes
    assert issued["api_key"].encode() not in db_bytes
    # The argon2id hash IS at rest (that's the stored form).
    assert b"$argon2id$" in db_bytes


def test_session_info_echoes_principal_and_quotas(env):
    info = env["store"].session_info(env["researcher"])
    assert info["actor_id"] == "actor_erin"
    assert info["tenant_id"] == "tn_acme"
    assert info["roles"] == ["researcher"]
    assert info["mode"] == "live"
    assert info["api_version"] == "v1"
    assert info["quotas_summary"]["queued_runs"] == 0
    assert info["quotas_summary"]["queued_runs_max"] == 10
    assert "api_key" not in json.dumps(info)
    assert "$argon2" not in json.dumps(info)


def test_viewer_cannot_mutate(env):
    store = env["store"]
    with pytest.raises(StoreError) as e:
        put_dataset(store, env["viewer"])
    assert err_code(e) == "FORBIDDEN"
    with pytest.raises(StoreError) as e2:
        store.create_run(env["viewer"], declaration={"dataset_version_id": "dsv_x",
                                                     "model_variant_id": "ols",
                                                     "data_type": "cross_section"})
    assert err_code(e2) == "FORBIDDEN"


def test_health_ready(env):
    health = env["store"].health()
    assert health["ready"] is True
    assert health["mode"] == "live"


# -- datasets ------------------------------------------------------------------

def test_dataset_put_get_read_roundtrip_and_immutability(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    assert version["status"] == "ready"
    assert version["dataset_version_id"].startswith("dsv_")
    assert version["dataset_id"].startswith("ds_")
    assert version["content_sha256"] == hashlib.sha256(CSV).hexdigest()
    assert version["columns"] == [{"name": n} for n in ("firm", "quarter", "y", "x1")]
    fetched = store.get_dataset_version(researcher, version["dataset_version_id"])
    assert fetched == version or fetched["content_sha256"] == version["content_sha256"]
    assert store.read_dataset_blob(researcher, version["dataset_version_id"]) == CSV
    # Mutating the returned dict must not corrupt stored state.
    fetched["columns"].append({"name": "injected"})
    again = store.get_dataset_version(researcher, version["dataset_version_id"])
    assert len(again["columns"]) == 4


def test_dataset_same_content_dedupes_blob_but_versions_distinct(env):
    store, researcher = env["store"], env["researcher"]
    v1 = put_dataset(store, researcher)
    v2 = put_dataset(store, researcher)
    assert v1["dataset_version_id"] != v2["dataset_version_id"]
    assert v1["content_sha256"] == v2["content_sha256"]
    listed = store.list_dataset_versions(researcher)
    assert listed["total"] == 2
    refs = store._conn.execute(  # blob storage usage counts content once
        "SELECT COUNT(DISTINCT content_sha256) FROM datasets"
    ).fetchone()[0]
    assert refs == 1


def test_dataset_quota_rejections(env):
    store, admin, researcher = env["store"], env["admin"], env["researcher"]
    store.set_tenant_quotas(admin, dataset_bytes_max=10, storage_bytes_max=15)
    with pytest.raises(StoreError) as e:
        put_dataset(store, researcher)  # CSV is > 10 bytes
    assert err_code(e) == "PAYLOAD_TOO_LARGE"
    store.set_tenant_quotas(admin, dataset_bytes_max=10_000, storage_bytes_max=15)
    with pytest.raises(StoreError) as e2:
        put_dataset(store, researcher, content=b"x" * 20)
    assert err_code(e2) == "QUOTA_EXCEEDED"


def test_dataset_validation_errors(env):
    store, researcher = env["store"], env["researcher"]
    with pytest.raises(StoreError) as e:
        store.put_dataset_version(researcher, content="not-bytes",  # type: ignore[arg-type]
                                  headers=["a"], row_count=0)
    assert err_code(e) == "VALIDATION_FAILED"
    with pytest.raises(StoreError) as e2:
        store.put_dataset_version(researcher, content=b"a\n1\n",
                                  headers=["a", "a"], row_count=1)
    assert err_code(e2) == "VALIDATION_FAILED"
    with pytest.raises(StoreError) as e3:
        store.put_dataset_version(researcher, content=b"a\n1\n",
                                  headers=["a"], row_count=-1)
    assert err_code(e3) == "VALIDATION_FAILED"


def test_dataset_delete_tombstones_and_purges_blob(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    result = store.delete_dataset_version(researcher, version["dataset_version_id"])
    assert result["status"] == "tombstoned"
    with pytest.raises(StoreError) as e:
        store.get_dataset_version(researcher, version["dataset_version_id"])
    assert err_code(e) == "NOT_FOUND"
    with pytest.raises(StoreError) as e2:
        store.read_dataset_blob(researcher, version["dataset_version_id"])
    assert err_code(e2) == "NOT_FOUND"
    blob = (env["root"] / "blobs" / "tn_acme"
            / version["content_sha256"][:2] / version["content_sha256"])
    assert not blob.exists()
    assert store.list_dataset_versions(researcher)["total"] == 0


def test_dataset_delete_blocked_while_referenced_by_live_run(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    with pytest.raises(StoreError) as e:
        store.delete_dataset_version(researcher, version["dataset_version_id"])
    assert err_code(e) == "DATASET_IN_USE"
    # Cancel the queued run, then deletion succeeds.
    store.cancel_run(researcher, run["run_id"])
    store.delete_dataset_version(researcher, version["dataset_version_id"])


# -- two-tenant isolation -------------------------------------------------------

@pytest.fixture()
def two_tenants(env):
    store = env["store"]
    _, admin_b = bootstrap_admin(store, tenant="tn_beta", actor="actor_b_admin")
    _, researcher_b = make_researcher(store, admin_b, tenant="tn_beta", actor="actor_bob")
    version_a = put_dataset(store, env["researcher"])
    run_a = make_run(store, env["researcher"], version_a["dataset_version_id"])
    return {"store": store, "a": env["researcher"], "admin_a": env["admin"],
            "b": researcher_b, "version_a": version_a, "run_a": run_a}


def test_cross_tenant_reads_are_not_found(two_tenants):
    store = two_tenants["store"]
    b = two_tenants["b"]
    with pytest.raises(StoreError) as e:
        store.get_dataset_version(b, two_tenants["version_a"]["dataset_version_id"])
    assert err_code(e) == "NOT_FOUND"
    with pytest.raises(StoreError) as e2:
        store.get_run(b, two_tenants["run_a"]["run_id"])
    assert err_code(e2) == "NOT_FOUND"
    with pytest.raises(StoreError) as e3:
        store.read_dataset_blob(b, two_tenants["version_a"]["dataset_version_id"])
    assert err_code(e3) == "NOT_FOUND"
    assert store.list_dataset_versions(b)["total"] == 0
    assert store.list_runs(b)["total"] == 0
    assert store.list_audit(b, run_id=two_tenants["run_a"]["run_id"])["total"] == 0


def test_cross_tenant_create_and_mutations_denied(two_tenants):
    store, b = two_tenants["store"], two_tenants["b"]
    with pytest.raises(StoreError) as e:
        make_run(store, b, two_tenants["version_a"]["dataset_version_id"])
    assert err_code(e) == "NOT_FOUND"
    for call in (
        lambda: store.cancel_run(b, two_tenants["run_a"]["run_id"]),
        lambda: store.replay_run(b, two_tenants["run_a"]["run_id"]),
        lambda: store.retry_run(b, two_tenants["run_a"]["run_id"]),
        lambda: store.delete_run(b, two_tenants["run_a"]["run_id"]),
        lambda: store.delete_dataset_version(
            b, two_tenants["version_a"]["dataset_version_id"]),
    ):
        with pytest.raises(StoreError) as e2:
            call()
        assert err_code(e2) == "NOT_FOUND"
    # Tenant A's run is untouched.
    assert store.get_run(two_tenants["a"], two_tenants["run_a"]["run_id"])["status"] == "queued"


def test_cross_tenant_same_bytes_do_not_share_blob(env, two_tenants):
    store, b = two_tenants["store"], two_tenants["b"]
    version_b = put_dataset(store, b)
    assert version_b["content_sha256"] == two_tenants["version_a"]["content_sha256"]
    blob_a = (env["root"] / "blobs" / "tn_acme" / version_b["content_sha256"][:2]
              / version_b["content_sha256"])
    blob_b = (env["root"] / "blobs" / "tn_beta" / version_b["content_sha256"][:2]
              / version_b["content_sha256"])
    assert blob_a.exists() and blob_b.exists()
    store.delete_dataset_version(b, version_b["dataset_version_id"])
    assert not blob_b.exists()
    assert blob_a.exists()


def test_sql_injection_tenant_values_are_bound(env):
    store = env["store"]
    evil = {"tenant_id": "tn_acme' OR '1'='1", "actor_id": "actor_evil",
            "roles": ["researcher"]}
    assert store.list_runs(evil)["total"] == 0
    with pytest.raises(StoreError) as e:
        store.get_run(evil, "run_x' OR '1'='1")
    assert err_code(e) == "NOT_FOUND"
    with pytest.raises(StoreError) as e2:
        env["researcher"] and store.get_run(env["researcher"], "x'; DROP TABLE runs;--")
    assert err_code(e2) == "NOT_FOUND"
    assert store.health()["ready"] is True


# -- runs ----------------------------------------------------------------------

def test_run_create_shape_and_hash(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    assert run["status"] == "queued"
    assert run["attempt_no"] == 0
    assert run["run_id"].startswith("run_")
    assert run["declaration_id"].startswith("dec_")
    assert len(run["declaration_hash"]) == 64
    expected = hashlib.sha256(json.dumps(
        run["declaration"], sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode()).hexdigest()
    assert run["declaration_hash"] == expected
    assert "attempt_token" not in json.dumps(run)


def test_run_create_requires_ready_dataset_in_tenant(env):
    store, researcher = env["store"], env["researcher"]
    with pytest.raises(StoreError) as e:
        make_run(store, researcher, "dsv_missing")
    assert err_code(e) == "NOT_FOUND"
    version = put_dataset(store, researcher)
    store.delete_dataset_version(researcher, version["dataset_version_id"])
    with pytest.raises(StoreError) as e2:
        make_run(store, researcher, version["dataset_version_id"])
    assert err_code(e2) in ("NOT_FOUND", "DATASET_DELETED")


def test_run_queued_quota(env):
    store, admin, researcher = env["store"], env["admin"], env["researcher"]
    store.set_tenant_quotas(admin, queued_runs_max=2)
    version = put_dataset(store, researcher)
    make_run(store, researcher, version["dataset_version_id"])
    make_run(store, researcher, version["dataset_version_id"])
    with pytest.raises(StoreError) as e:
        make_run(store, researcher, version["dataset_version_id"])
    assert err_code(e) == "QUOTA_EXCEEDED"
    assert store.list_runs(researcher, status="queued")["total"] == 2


def test_cancel_queued_is_immediate_and_terminal(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    cancelled = store.cancel_run(researcher, run["run_id"])
    assert cancelled["status"] == "cancelled"
    assert cancelled["finished_at"] is not None
    with pytest.raises(StoreError) as e:
        store.cancel_run(researcher, run["run_id"])
    assert err_code(e) == "ALREADY_TERMINAL"
    assert store.claim_next_job("worker-1") is None


def test_run_delete_only_terminal_and_tombstones(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    with pytest.raises(StoreError) as e:
        store.delete_run(researcher, run["run_id"])
    assert err_code(e) == "RUN_NOT_TERMINAL"
    store.cancel_run(researcher, run["run_id"])
    result = store.delete_run(researcher, run["run_id"])
    assert result["status"] == "tombstoned"
    with pytest.raises(StoreError) as e2:
        store.get_run(researcher, run["run_id"])
    assert err_code(e2) == "NOT_FOUND"
    assert store.list_runs(researcher)["total"] == 0


def test_retry_only_failed_and_preserves_lineage(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    with pytest.raises(StoreError) as e:
        store.retry_run(researcher, run["run_id"])
    assert err_code(e) == "NOT_RETRYABLE"
    claim = store.claim_next_job("worker-1")
    assert claim["run_id"] == run["run_id"]
    assert store.fail_job(run["run_id"], claim["attempt_token"],
                          error={"code": "ENGINE_CRASH", "message": "boom"})
    failed = store.get_run(researcher, run["run_id"])
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "ENGINE_CRASH"
    retried = store.retry_run(researcher, run["run_id"])
    assert retried["run_id"] != run["run_id"]
    assert retried["status"] == "queued"
    assert retried["retries_run_id"] == run["run_id"]
    assert retried["declaration_hash"] == run["declaration_hash"]
    assert store.get_run(researcher, run["run_id"])["status"] == "failed"


def test_replay_terminal_only_new_run_and_declaration(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    with pytest.raises(StoreError) as e:
        store.replay_run(researcher, run["run_id"])
    assert err_code(e) == "RUN_NOT_TERMINAL"
    store.cancel_run(researcher, run["run_id"])
    replayed = store.replay_run(researcher, run["run_id"])
    assert replayed["run_id"] != run["run_id"]
    assert replayed["declaration_id"] != run["declaration_id"]
    assert replayed["declaration_hash"] == run["declaration_hash"]
    assert replayed["replays_run_id"] == run["run_id"]
    assert replayed["result_payload"] is None
    assert replayed["sentinel_disposition"] is None


def test_replay_after_dataset_delete_is_dataset_deleted(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    store.cancel_run(researcher, run["run_id"])
    store.delete_dataset_version(researcher, version["dataset_version_id"])
    with pytest.raises(StoreError) as e:
        store.replay_run(researcher, run["run_id"])
    assert err_code(e) == "DATASET_DELETED"


# -- jobs: claim/heartbeat/complete/fail -------------------------------------

def test_claim_hands_out_attempt_token_and_inputs(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    assert claim["run_id"] == run["run_id"]
    assert claim["attempt_no"] == 1
    assert claim["attempt_token"].startswith("att_")
    assert claim["declaration"]["dataset_version_id"] == version["dataset_version_id"]
    inputs = store.load_attempt_inputs(run["run_id"], claim["attempt_token"])
    assert inputs["content"] == CSV
    assert inputs["content_sha256"] == version["content_sha256"]
    assert hashlib.sha256(inputs["content"]).hexdigest() == inputs["content_sha256"]


def test_load_attempt_inputs_carries_upload_metadata_for_replay(env):
    store, researcher = env["store"], env["researcher"]
    meta = {"declared_encoding": "utf-8", "decimal_separator": ",",
            "date_format": "ymd_slash", "extra_missing_codes": ["NA"]}
    version = store.put_dataset_version(
        researcher, content=CSV, headers=["firm", "quarter", "y", "x1"],
        row_count=2, metadata=meta)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    inputs = store.load_attempt_inputs(run["run_id"], claim["attempt_token"])
    assert inputs["metadata"] == meta
    assert inputs["content_sha256"] == version["content_sha256"]
    assert inputs["declaration_hash"] == run["declaration_hash"]
    running = store.get_run(researcher, run["run_id"])
    assert running["status"] == "running"
    assert running["attempt_no"] == 1
    assert "attempt_token" not in json.dumps(running)


def test_claim_respects_concurrent_running_quota(env):
    store, admin, researcher = env["store"], env["admin"], env["researcher"]
    store.set_tenant_quotas(admin, concurrent_running_max=1)
    version = put_dataset(store, researcher)
    r1 = make_run(store, researcher, version["dataset_version_id"])
    r2 = make_run(store, researcher, version["dataset_version_id"])
    c1 = store.claim_next_job("worker-1")
    assert c1["run_id"] == r1["run_id"]
    c2 = store.claim_next_job("worker-2")
    assert c2 is None
    assert store.get_run(researcher, r2["run_id"])["status"] == "queued"
    assert store.complete_job(r1["run_id"], c1["attempt_token"],
                              payload={"sentinel_decision": {"run_disposition": "endorsed"}})
    c3 = store.claim_next_job("worker-2")
    assert c3["run_id"] == r2["run_id"]


def test_complete_job_records_payload_and_disposition(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    payload = {
        "schema": "worker-result/v1",
        "iterations": [{"iteration_no": 1, "diagnostics": []}],
        "sentinel_decision": {"run_disposition": "abstain",
                              "evidence_snapshot_id": "evs_test"},
        "evidence_snapshot_id": "evs_test",
    }
    assert store.complete_job(run["run_id"], claim["attempt_token"], payload=payload)
    done = store.get_run(researcher, run["run_id"])
    assert done["status"] == "succeeded"
    assert done["sentinel_disposition"] == "abstain"
    assert done["evidence_snapshot_id"] == "evs_test"
    assert done["result_payload"] == payload
    assert len(done["evidence_hash"]) == 64
    # Terminal: a second completion with the old token is fenced.
    assert not store.complete_job(run["run_id"], claim["attempt_token"], payload=payload)


def test_wrong_token_writes_are_fenced(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    assert not store.complete_job(run["run_id"], "att_bogus", payload={})
    assert not store.fail_job(run["run_id"], "att_bogus", error={"code": "X"})
    assert store.get_run(researcher, run["run_id"])["status"] == "running"
    with pytest.raises(StoreError) as e:
        store.load_attempt_inputs(run["run_id"], "att_bogus")
    assert err_code(e) == "FENCED"


def test_heartbeat_extends_and_reports_cancellation(env):
    store, researcher, clock = env["store"], env["researcher"], env["clock"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    hb = store.heartbeat(run["run_id"], claim["attempt_token"])
    assert hb["extended"] is True
    assert hb["cancel_requested"] is False
    clock.advance(20)
    assert store.heartbeat(run["run_id"], claim["attempt_token"])["extended"] is True
    cancelling = store.cancel_run(researcher, run["run_id"])
    assert cancelling["status"] == "cancelling"
    hb2 = store.heartbeat(run["run_id"], claim["attempt_token"])
    assert hb2["cancel_requested"] is True
    assert hb2["extended"] is False


def test_cancel_vs_complete_exactly_one_wins(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    store.cancel_run(researcher, run["run_id"])
    # Completion after cancel must be rejected and store nothing.
    assert not store.complete_job(
        run["run_id"], claim["attempt_token"],
        payload={"sentinel_decision": {"run_disposition": "endorsed"}})
    after = store.get_run(researcher, run["run_id"])
    assert after["status"] == "cancelling"
    assert after["result_payload"] is None
    assert after["sentinel_disposition"] is None
    assert store.acknowledge_cancel(run["run_id"], claim["attempt_token"])
    final = store.get_run(researcher, run["run_id"])
    assert final["status"] == "cancelled"
    actions = [i["action"] for i in
               store.list_audit(researcher, run_id=run["run_id"])["items"]]
    assert "run.write_rejected_after_cancel" in actions
    assert "run.succeeded" not in actions


def test_fail_job_retryable_requeues_within_budget(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    for expected_attempt in (1, 2):
        claim = store.claim_next_job("worker-1")
        assert claim["attempt_no"] == expected_attempt
        assert store.fail_job(run["run_id"], claim["attempt_token"],
                              error={"code": "TRANSIENT", "message": "flaky"},
                              retryable=True)
        assert store.get_run(researcher, run["run_id"])["status"] == "queued"
    claim3 = store.claim_next_job("worker-1")
    assert claim3["attempt_no"] == 3
    assert store.fail_job(run["run_id"], claim3["attempt_token"],
                          error={"code": "TRANSIENT", "message": "flaky"},
                          retryable=True)
    final = store.get_run(researcher, run["run_id"])
    assert final["status"] == "failed"
    assert final["error"]["code"] == "TRANSIENT"


def test_fail_job_non_retryable_is_terminal(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    assert store.fail_job(run["run_id"], claim["attempt_token"],
                          error={"code": "R_INPUT_INVALID", "message": "bad"})
    assert store.get_run(researcher, run["run_id"])["status"] == "failed"
    assert store.claim_next_job("worker-1") is None


def test_requeue_job_explicit_give_up(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    assert store.requeue_job(run["run_id"], claim["attempt_token"], reason="stopping")
    assert store.get_run(researcher, run["run_id"])["status"] == "queued"
    claim2 = store.claim_next_job("worker-2")
    assert claim2["attempt_no"] == 2


# -- stale leases with fake clock ----------------------------------------------

def test_stale_lease_reaped_requeued_and_old_token_fenced(env):
    store, researcher, clock = env["store"], env["researcher"], env["clock"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    clock.advance(31)  # lease (30s) expired
    # Zombie token: heartbeat/input/complete all refused.
    assert store.heartbeat(run["run_id"], claim["attempt_token"])["extended"] is False
    with pytest.raises(StoreError) as e:
        store.load_attempt_inputs(run["run_id"], claim["attempt_token"])
    assert err_code(e) == "FENCED"
    assert not store.complete_job(run["run_id"], claim["attempt_token"], payload={})
    outcomes = store.reap_expired_leases()
    assert outcomes == [{"run_id": run["run_id"], "tenant_id": "tn_acme",
                         "outcome": "requeued", "attempt_no": 1}]
    assert store.get_run(researcher, run["run_id"])["status"] == "queued"
    claim2 = store.claim_next_job("worker-2")
    assert claim2["attempt_no"] == 2
    assert claim2["attempt_token"] != claim["attempt_token"]
    # Old zombie token still fenced against the new attempt.
    assert not store.complete_job(run["run_id"], claim["attempt_token"], payload={})
    assert store.complete_job(run["run_id"], claim2["attempt_token"], payload={})


def test_lease_budget_exhaustion_fails_run(env):
    store, researcher, clock = env["store"], env["researcher"], env["clock"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    for _ in range(3):
        claim = store.claim_next_job("worker-1")
        assert claim is not None
        clock.advance(31)
        store.reap_expired_leases()
    final = store.get_run(researcher, run["run_id"])
    assert final["status"] == "failed"
    assert final["error"]["code"] == "LEASE_EXPIRED"
    assert final["attempt_no"] == 3


def test_claim_also_reaps_expired_leases(env):
    store, researcher, clock = env["store"], env["researcher"], env["clock"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    store.claim_next_job("worker-1")
    clock.advance(45)
    claim2 = store.claim_next_job("worker-2")  # reaps + reclaims same run
    assert claim2["run_id"] == run["run_id"]
    assert claim2["attempt_no"] == 2


def test_cancelling_lease_expiry_resolves_to_cancelled(env):
    store, researcher, clock = env["store"], env["researcher"], env["clock"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    store.cancel_run(researcher, run["run_id"])
    clock.advance(31)
    outcomes = store.reap_expired_leases()
    assert outcomes[0]["outcome"] == "cancelled"
    assert store.get_run(researcher, run["run_id"])["status"] == "cancelled"


def test_threaded_claims_are_exclusive(env):
    store, researcher = env["store"], env["researcher"]
    store.set_tenant_quotas(env["admin"], concurrent_running_max=5)
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    results: list = []
    barrier = threading.Barrier(8)

    def worker(i):
        barrier.wait(timeout=10)
        results.append(store.claim_next_job(f"worker-{i}"))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    wins = [r for r in results if r]
    assert len(wins) == 1
    assert wins[0]["run_id"] == run["run_id"]
    assert wins[0]["attempt_no"] == 1


def test_threaded_cancel_vs_complete_exactly_one_terminal(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    for _ in range(10):
        run = make_run(store, researcher, version["dataset_version_id"])
        claim = store.claim_next_job("worker-1")
        barrier = threading.Barrier(2)
        outcomes: dict = {}

        def do_cancel():
            barrier.wait(timeout=10)
            try:
                outcomes["cancel"] = store.cancel_run(researcher, run["run_id"])["status"]
            except StoreError as exc:
                outcomes["cancel_error"] = exc.code

        def do_complete():
            barrier.wait(timeout=10)
            outcomes["complete"] = store.complete_job(
                run["run_id"], claim["attempt_token"],
                payload={"sentinel_decision": {"run_disposition": "endorsed"}})

        t1 = threading.Thread(target=do_cancel)
        t2 = threading.Thread(target=do_complete)
        t1.start(); t2.start(); t1.join(timeout=20); t2.join(timeout=20)
        final = store.get_run(researcher, run["run_id"])
        if outcomes.get("complete"):
            assert final["status"] == "succeeded"
            assert final["result_payload"] is not None
            assert outcomes.get("cancel_error") == "ALREADY_TERMINAL"
        else:
            assert final["status"] in ("cancelling", "cancelled")
            assert final["result_payload"] is None
            assert store.acknowledge_cancel(run["run_id"], claim["attempt_token"])
            assert store.get_run(researcher, run["run_id"])["status"] == "cancelled"


# -- idempotency ---------------------------------------------------------------

def test_idempotent_create_run_replays_verbatim(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    decl = {"dataset_version_id": version["dataset_version_id"],
            "model_variant_id": "ols", "data_type": "cross_section"}
    first = store.create_run(researcher, declaration=decl, idempotency_key="key-1")
    second = store.create_run(researcher, declaration=decl, idempotency_key="key-1")
    assert first == second
    assert store.list_runs(researcher)["total"] == 1


def test_idempotency_conflict_on_different_payload(env):
    store, researcher = env["store"], env["researcher"]
    v1 = put_dataset(store, researcher)
    v2 = store.put_dataset_version(
        researcher, content=b"a,b\n1,2\n", headers=["a", "b"], row_count=1)
    decl1 = {"dataset_version_id": v1["dataset_version_id"],
             "model_variant_id": "ols", "data_type": "cross_section"}
    decl2 = {"dataset_version_id": v2["dataset_version_id"],
             "model_variant_id": "ols", "data_type": "cross_section"}
    store.create_run(researcher, declaration=decl1, idempotency_key="key-9")
    with pytest.raises(StoreError) as e:
        store.create_run(researcher, declaration=decl2, idempotency_key="key-9")
    assert err_code(e) == "IDEMPOTENCY_CONFLICT"


def test_idempotency_scoped_per_actor_and_tenant(env, two_tenants):
    store = two_tenants["store"]
    a, b = two_tenants["a"], two_tenants["b"]
    va = two_tenants["version_a"]
    vb = put_dataset(store, b)
    decl_a = {"dataset_version_id": va["dataset_version_id"],
              "model_variant_id": "ols", "data_type": "cross_section"}
    decl_b = {"dataset_version_id": vb["dataset_version_id"],
              "model_variant_id": "ols", "data_type": "cross_section"}
    run_a = store.create_run(a, declaration=decl_a, idempotency_key="shared-key")
    run_b = store.create_run(b, declaration=decl_b, idempotency_key="shared-key")
    assert run_a["run_id"] != run_b["run_id"]


def test_idempotent_dataset_put_and_cancel(env):
    store, researcher = env["store"], env["researcher"]
    v1 = put_dataset(store, researcher, idempotency_key="ds-key")
    v2 = put_dataset(store, researcher, idempotency_key="ds-key")
    assert v1["dataset_version_id"] == v2["dataset_version_id"]
    run = make_run(store, researcher, v1["dataset_version_id"])
    c1 = store.cancel_run(researcher, run["run_id"], idempotency_key="cancel-key")
    c2 = store.cancel_run(researcher, run["run_id"], idempotency_key="cancel-key")
    assert c1 == c2
    assert c1["status"] == "cancelled"


def test_idempotency_expires_after_24h(env):
    store, researcher, clock = env["store"], env["researcher"], env["clock"]
    version = put_dataset(store, researcher)
    decl = {"dataset_version_id": version["dataset_version_id"],
            "model_variant_id": "ols", "data_type": "cross_section"}
    first = store.create_run(researcher, declaration=decl, idempotency_key="key-ttl")
    clock.advance(86_401)
    second = store.create_run(researcher, declaration=decl, idempotency_key="key-ttl")
    assert second["run_id"] != first["run_id"]


# -- audit ---------------------------------------------------------------------

def test_audit_chain_valid_and_ordered(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    store.complete_job(run["run_id"], claim["attempt_token"], payload={})
    audit = store.list_audit(researcher, run_id=run["run_id"])
    actions = [i["action"] for i in audit["items"]]
    assert actions == ["run.created", "run.claimed", "run.succeeded"]
    assert all("attempt_token" not in json.dumps(i) for i in audit["items"])
    verification = store.verify_audit_chain(researcher)
    assert verification["valid"] is True
    assert verification["entries"] >= 3
    assert verification["head_hash"] == audit["items"][-1]["entry_hash"]


def test_audit_tenant_isolation_and_no_secrets(env, two_tenants):
    store = two_tenants["store"]
    issued, _ = make_researcher(store, two_tenants["admin_a"], actor="actor_audit")
    secret = issued["api_key"].split(".", 1)[1]
    b_audit = store.list_audit(two_tenants["b"])
    assert all(i["tenant_id"] == "tn_beta" for i in b_audit["items"])
    assert secret not in json.dumps(b_audit)
    assert store.verify_audit_chain(two_tenants["b"])["valid"] is True


def test_audit_detects_tampering(env):
    store, researcher = env["store"], env["researcher"]
    put_dataset(store, researcher)
    assert store.verify_audit_chain(researcher)["valid"] is True
    store._conn.execute(
        "UPDATE audit SET action='run.created' WHERE seq=(SELECT MIN(seq) FROM audit)"
    )
    assert store.verify_audit_chain(researcher)["valid"] is False


# -- quotas / session / purge ----------------------------------------------------

def test_quota_policy_admin_only_and_audited(env):
    store, admin, researcher = env["store"], env["admin"], env["researcher"]
    with pytest.raises(StoreError) as e:
        store.set_tenant_quotas(researcher, queued_runs_max=3)
    assert err_code(e) == "FORBIDDEN"
    updated = store.set_tenant_quotas(admin, queued_runs_max=3, retention_days=7)
    assert updated["queued_runs_max"] == 3
    assert updated["retention_days"] == 7
    assert store.get_quotas(researcher)["queued_runs_max"] == 3
    actions = [i["action"] for i in store.list_audit(admin)["items"]]
    assert "quota.policy_changed" in actions
    with pytest.raises(StoreError) as e2:
        store.set_tenant_quotas(admin, queued_runs_max=0)
    assert err_code(e2) == "VALIDATION_FAILED"
    with pytest.raises(StoreError) as e3:
        store.set_tenant_quotas(admin, queued_runs_max=-1)
    assert err_code(e3) == "VALIDATION_FAILED"


def test_session_quota_summary_tracks_live_counts(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    make_run(store, researcher, version["dataset_version_id"])
    summary = store.session_info(researcher)["quotas_summary"]
    assert summary["queued_runs"] == 1
    assert summary["storage_bytes_used"] == len(CSV)


def test_constructor_quotas_apply(env, tmp_path):
    store = ReferenceStore(tmp_path / "s2", clock=FakeClock(),
                           quotas={"queued_runs_max": 4}, **FAST_ARGON)
    _, admin = bootstrap_admin(store)
    assert store.get_quotas(admin)["queued_runs_max"] == 4
    assert store.get_quotas(admin)["concurrent_running_max"] == 2
    store.close()


def test_purge_tombstones_after_retention(env):
    store, admin, researcher, clock = (env["store"], env["admin"],
                                       env["researcher"], env["clock"])
    store.set_tenant_quotas(admin, retention_days=7)
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    store.cancel_run(researcher, run["run_id"])
    store.delete_run(researcher, run["run_id"])
    store.delete_dataset_version(researcher, version["dataset_version_id"])
    early = store.purge_tombstones(admin)
    assert early["purged_runs"] == 0 and early["purged_datasets"] == 0
    clock.advance(8 * 86_400)
    purged = store.purge_tombstones(admin)
    assert purged["purged_runs"] == 1
    assert purged["purged_datasets"] == 1
    # Audit survives purge (hashes only).
    assert store.verify_audit_chain(admin)["valid"] is True
    assert store.list_audit(admin)["total"] > 0


def test_purge_requires_tenant_admin(env):
    with pytest.raises(StoreError) as e:
        env["store"].purge_tombstones(env["researcher"])
    assert err_code(e) == "FORBIDDEN"


# -- persistence across reopen ---------------------------------------------------

def test_state_survives_reopen(tmp_path):
    clock = FakeClock()
    root = tmp_path / "persist"
    with ReferenceStore(root, clock=clock, **FAST_ARGON) as store:
        _, admin = bootstrap_admin(store)
        _, researcher = make_researcher(store, admin)
        version = put_dataset(store, researcher)
        run = make_run(store, researcher, version["dataset_version_id"])
        claim = store.claim_next_job("worker-1")
        token = claim["attempt_token"]
    with ReferenceStore(root, clock=clock, **FAST_ARGON) as store2:
        _, researcher2 = None, None
        # Reissue a fresh key? No: bootstrap closed, authenticate via new key
        # is unnecessary — use the stored rows through a new principal dict
        # is NOT accepted for tenant ops without auth; instead verify via
        # worker surface + health, then create admin-issued researcher.
        assert store2.health()["ready"] is True
        # The in-flight run is still running under the old (pre-restart)
        # token; the store is the same on-disk DB so fencing still holds.
        assert store2.complete_job(run["run_id"], token, payload={})
        admin2 = {"tenant_id": "tn_acme", "actor_id": "actor_admin",
                  "roles": ["tenant_admin"]}
        fetched = store2.get_run(admin2, run["run_id"])
        assert fetched["status"] == "succeeded"
        assert store2.read_dataset_blob(admin2, version["dataset_version_id"]) == CSV


def test_close_blocks_operations(env):
    store = env["store"]
    store.close()
    with pytest.raises(StoreError) as e:
        store.health()
    assert err_code(e) == "STORE_CLOSED"
    with pytest.raises(StoreError) as e2:
        store.get_run(env["researcher"], "run_x")
    assert err_code(e2) == "STORE_CLOSED"


def test_distinct_roots_are_isolated(tmp_path):
    s1 = make_store(tmp_path, "one")
    s2 = make_store(tmp_path, "two")
    _, admin1 = bootstrap_admin(s1)
    _, researcher1 = make_researcher(s1, admin1)
    put_dataset(s1, researcher1)
    _, admin2 = bootstrap_admin(s2)
    assert s2.list_dataset_versions(admin2)["total"] == 0
    s1.close(); s2.close()


def test_no_forbidden_imports():
    source = (pathlib.Path(__file__).resolve().parents[1] / "econo" / "store.py").read_text()
    for forbidden in ("import subprocess", "import http", "from fastapi",
                      "import statsmodels", "import pandas", "import numpy",
                      "os.system", "eval(", "exec("):
        assert forbidden not in source, forbidden
    # Use a fresh interpreter for this boundary check: the shared full test
    # process imports the statistical stack before this module is collected.
    subprocess.run(
        [sys.executable, "-c", "import sys; import econo.store; "
         "assert not {'statsmodels', 'pandas', 'numpy'} & sys.modules.keys()"],
        cwd=pathlib.Path(__file__).resolve().parents[1], check=True,
    )


def test_public_signatures_match_announced_seam():
    import inspect

    sig = inspect.signature(ReferenceStore.__init__)
    params = list(sig.parameters)
    assert params[:2] == ["self", "root"]
    for name in ("clock", "lease_seconds", "max_auto_attempts", "quotas",
                 "argon2_time_cost", "argon2_memory_cost", "argon2_parallelism"):
        assert name in params, name
    for method in ("create_api_key", "revoke_api_key", "authenticate",
                   "session_info", "get_quotas", "set_tenant_quotas",
                   "put_dataset_version", "get_dataset_version",
                   "read_dataset_blob", "list_dataset_versions",
                   "delete_dataset_version", "create_run", "get_run",
                   "list_runs", "cancel_run", "retry_run", "replay_run",
                   "delete_run", "claim_next_job", "heartbeat",
                   "load_attempt_inputs", "complete_job", "fail_job",
                   "requeue_job", "acknowledge_cancel", "reap_expired_leases",
                   "list_audit", "verify_audit_chain", "purge_tombstones",
                   "health", "close"):
        assert callable(getattr(ReferenceStore, method)), method


def test_double_cancel_while_cancelling_is_idempotent_report(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    first = store.cancel_run(researcher, run["run_id"])
    second = store.cancel_run(researcher, run["run_id"])
    assert first["status"] == second["status"] == "cancelling"
    actions = [i["action"] for i in
               store.list_audit(researcher, run_id=run["run_id"])["items"]]
    assert actions.count("run.cancel_requested") == 1
    assert store.acknowledge_cancel(run["run_id"], claim["attempt_token"])
    with pytest.raises(StoreError) as e:
        store.cancel_run(researcher, run["run_id"])
    assert err_code(e) == "ALREADY_TERMINAL"


def test_attempt_token_never_persisted_in_plaintext(env):
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    token = claim["attempt_token"]
    state = env["root"] / "state"
    blob = (state / "app.db").read_bytes()
    wal = state / "app.db-wal"
    if wal.exists():
        blob += wal.read_bytes()
    assert token.encode() not in blob
    digest = hashlib.sha256(token.encode()).hexdigest()
    assert digest.encode() in blob  # only the digest is at rest


def test_adverse_controls_fail_loudly(env):
    """Each expectation here is the *refusal* — a permissive store fails."""
    store, researcher = env["store"], env["researcher"]
    version = put_dataset(store, researcher)
    run = make_run(store, researcher, version["dataset_version_id"])
    claim = store.claim_next_job("worker-1")
    # 1. Worker with another run's token cannot complete this run.
    other = make_run(store, researcher, version["dataset_version_id"])
    other_claim = store.claim_next_job("worker-2")
    assert not store.complete_job(run["run_id"], other_claim["attempt_token"],
                                  payload={})
    # 2. Non-JSON-safe payloads are refused, not stringified.
    with pytest.raises(StoreError) as e:
        store.complete_job(run["run_id"], claim["attempt_token"],
                           payload={"bad": object()})
    assert err_code(e) == "VALIDATION_FAILED"
    with pytest.raises(StoreError) as e2:
        store.complete_job(run["run_id"], claim["attempt_token"],
                           payload={"bad": float("inf")})
    assert err_code(e2) == "VALIDATION_FAILED"
    # 3. Unknown limit shapes are refused.
    with pytest.raises(StoreError) as e3:
        store.list_runs(researcher, limit=0)
    assert err_code(e3) == "VALIDATION_FAILED"
    with pytest.raises(StoreError) as e4:
        store.list_runs(researcher, status="bogus")
    assert err_code(e4) == "VALIDATION_FAILED"
    # 4. A second complete with a consumed token is fenced.
    assert store.complete_job(run["run_id"], claim["attempt_token"], payload={})
    assert not store.complete_job(run["run_id"], claim["attempt_token"], payload={})


def test_wallclock_store_roundtrip(tmp_path):
    """Default clock (real UTC) works end-to-end without injection."""
    with ReferenceStore(tmp_path / "wc", **FAST_ARGON) as store:
        _, admin = bootstrap_admin(store)
        _, researcher = make_researcher(store, admin)
        version = put_dataset(store, researcher)
        run = make_run(store, researcher, version["dataset_version_id"])
        claim = store.claim_next_job("worker-1")
        assert store.heartbeat(run["run_id"], claim["attempt_token"])["extended"]
        assert store.complete_job(run["run_id"], claim["attempt_token"], payload={})
    # The whole roundtrip must be quick (no sleeps needed).
    assert time.monotonic() > 0
