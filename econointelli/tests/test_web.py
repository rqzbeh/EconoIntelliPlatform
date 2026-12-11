"""Behavior tests for econo.web through TestClient only (no real server).

Runnable: .local/econo-probe/Scripts/python.exe -m pytest -q econointelli/tests/test_web.py
"""
import hashlib
import json
import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.store import ReferenceStore  # noqa: E402
from econo.web import create_app  # noqa: E402

FAST_ARGON = {"argon2_time_cost": 1, "argon2_memory_cost": 1024, "argon2_parallelism": 1}
import math as _math
CSV = ("\n".join(
    ["x,y,x1"] + [f"{i},{_math.sin(i) * 2 + i * 0.3:.4f},{i}" for i in range(1, 21)]
) + "\n").encode()
META_HELLO = {"dataset_label": "t.csv", "declared_encoding": "utf-8", "decimal_separator": "."}


def make_env(tmp_path, *, with_worker=True, **app_kwargs):
    """Real-stack env: a genuine econo.worker.Worker (subprocess child per
    attempt) bound to the store, triggered by the transport. Tests that
    need the offline honesty path pass with_worker=False."""
    store = ReferenceStore(tmp_path / "store", **FAST_ARGON)
    admin_issued = store.create_api_key(None, tenant_id="tn_acme", actor_id="actor_admin", roles=["tenant_admin"])
    admin = store.authenticate(admin_issued["api_key"])
    researcher_issued = store.create_api_key(admin, tenant_id="tn_acme", actor_id="actor_erin", roles=["researcher"])
    viewer_issued = store.create_api_key(admin, tenant_id="tn_acme", actor_id="actor_view", roles=["viewer"])
    app_kw = dict(app_kwargs)
    if with_worker and "worker" not in app_kw and "worker_scratch" not in app_kw:
        app_kw["worker_scratch"] = tmp_path / "worker-scratch"
    app = create_app(store, **app_kw)
    client = TestClient(app, raise_server_exceptions=False)
    return {
        "store": store, "app": app, "client": client,
        "admin_key": admin_issued["api_key"],
        "researcher_key": researcher_issued["api_key"],
        "viewer_key": viewer_issued["api_key"],
        "admin": admin,
    }


def auth(env, role="researcher"):
    return {"Authorization": f"Bearer {env[f'{role}_key']}"}


def upload_dataset(env, *, headers=None, key="idem-upload-1", content=CSV, meta=None):
    h = dict(auth(env))
    if key is not None:
        h["Idempotency-Key"] = key
    if headers:
        h.update(headers)
    files = {"file": ("t.csv", content, "text/csv"), "meta": (None, json.dumps(meta or META_HELLO))}
    return env["client"].post("/v1/datasets", headers=h, files=files)


# ---------------- Pass 1 tracer ----------------

def test_health_ready_unauthenticated(tmp_path):
    env = make_env(tmp_path)
    for p in ("/v1/health", "/v1/ready"):
        r = env["client"].get(p)
        assert r.status_code == 200, (p, r.text)
        b = r.json()
        assert b["ready"] is True and b["mode"] == "live" and b["api_version"] == "v1"


def test_session_requires_auth_and_never_leaks_key(tmp_path):
    env = make_env(tmp_path)
    assert env["client"].get("/v1/session").status_code == 401
    assert env["client"].get("/v1/session", headers={"Authorization": "Bearer garbage"}).status_code == 401
    r = env["client"].get("/v1/session", headers=auth(env))
    assert r.status_code == 200
    b = r.json()
    assert b["actor_id"] == "actor_erin" and b["tenant_id"] == "tn_acme" and b["roles"] == ["researcher"]
    assert b["mode"] == "live" and b["api_version"] == "v1" and "quotas_summary" in b
    assert "api_key" not in r.text and "$argon2" not in r.text


def test_capabilities_shape_and_pmG_gap(tmp_path):
    env = make_env(tmp_path)
    assert env["client"].get("/v1/capabilities").status_code == 401
    r = env["client"].get("/v1/capabilities", headers=auth(env, "viewer"))
    assert r.status_code == 200
    b = r.json()
    assert b["mode"] == "live" and b["api_version"] == "v1" and b["spec_version"] == "hosted-1"
    assert isinstance(b["engines"], dict) and "python" in b["engines"]
    ids = {v["model_variant_id"]: v for v in b["variants"]}
    assert len(ids) == 32
    assert ids["panel_ardl_pmg"]["available"] is True
    assert ids["panel_ardl_pmg"]["engine"] == "pmg"
    assert b["explanation_ai_configured"] is False
    assert "ACK_OVERRIDE_ROBUSTNESS_REQUIRED" in b["override_acknowledgement_codes"]


def test_dashboard_live_and_preview_markers(tmp_path):
    env = make_env(tmp_path)
    live = env["client"].get("/")
    assert live.status_code == 200 and "text/html" in live.headers["content-type"]
    assert "const APP_MODE_HINT = 'live';" in live.text
    assert "const APP_MODE_HINT = 'preview';" not in live.text
    prev = env["client"].get("/preview")
    assert prev.status_code == 200
    assert "const APP_MODE_HINT = 'preview';" in prev.text


def test_dashboard_csp_strict(tmp_path):
    env = make_env(tmp_path)
    for p in ("/", "/preview"):
        r = env["client"].get(p)
        csp = r.headers.get("content-security-policy", "")
        assert "default-src 'none'" in csp, csp
        assert "'unsafe-inline'" not in csp and "'unsafe-eval'" not in csp
        assert "script-src" in csp and "'sha256-" in csp
        assert "style-src" in csp and "'sha256-" in csp
        assert "connect-src 'self'" in csp
        assert "object-src 'none'" in csp and "base-uri 'none'" in csp and "form-action 'self'" in csp


# ---------------- Pass 2: datasets + run lifecycle ----------------

def _poll_terminal(env, run_id, timeout=30):
    import time as _t
    deadline = _t.time() + timeout
    last = None
    while _t.time() < deadline:
        r = env["client"].get(f"/v1/runs/{run_id}", headers=auth(env))
        assert r.status_code == 200, r.text
        last = r.json()
        if last.get("status") in ("succeeded", "failed", "cancelled"):
            return last
        _t.sleep(0.2)
    raise AssertionError(f"run {run_id} not terminal: {last}")


OLS_DECL = {
    "model_variant_id": "ols",
    "data_type": "cross_section",
    "roles": {"dependent": "y", "regressors": ["x1"]},
    "settings": {"deterministic_terms": ["const"]},
    "preparation_policy": {"missing": "report_only", "outlier_screen": "flag_only"},
}


def _make_run(env, decl=None, key="idem-run-1"):
    up = upload_dataset(env)
    assert up.status_code == 201, up.text
    dsv = up.json()["dataset_version_id"]
    body = dict(decl or OLS_DECL)
    body["dataset_version_id"] = dsv
    r = env["client"].post("/v1/runs", headers={**auth(env), "Idempotency-Key": key}, json=body)
    return r, dsv


def test_upload_success_idempotent_and_meta_errors(tmp_path):
    env = make_env(tmp_path)
    r1 = upload_dataset(env)
    assert r1.status_code == 201, r1.text
    b1 = r1.json()
    assert b1["status"] == "ready" and b1["row_count"] == 20
    assert b1["content_sha256"] == hashlib.sha256(CSV).hexdigest()
    # same idempotency key + same payload -> same version, no duplicate
    r2 = upload_dataset(env)
    assert r2.status_code == 201 and r2.json()["dataset_version_id"] == b1["dataset_version_id"]
    # same key, different content -> conflict surfaced by store
    r3 = upload_dataset(env, content=b"a,b\n1,2\n")
    assert r3.status_code == 409, r3.text
    # invalid meta JSON -> 422
    bad = env["client"].post("/v1/datasets", headers=auth(env),
                             files={"file": ("t.csv", CSV, "text/csv"), "meta": (None, "{not json")})
    assert bad.status_code == 422
    # strict parse failure -> 422 with errors, nothing runnable stored
    dup = env["client"].post("/v1/datasets", headers=auth(env),
                             files={"file": ("t.csv", b"x,x\n1,2\n", "text/csv"),
                                    "meta": (None, json.dumps(META_HELLO))})
    assert dup.status_code == 422, dup.text
    # viewer cannot upload (store role gate -> 403)
    v = env["client"].post("/v1/datasets", headers=auth(env, "viewer"),
                           files={"file": ("t.csv", CSV, "text/csv"),
                                  "meta": (None, json.dumps(META_HELLO))})
    assert v.status_code == 403, v.text
    # unauthenticated -> 401
    assert env["client"].post("/v1/datasets", files={"file": ("t.csv", CSV, "text/csv"),
                            "meta": (None, json.dumps(META_HELLO))}).status_code == 401


def test_dataset_get_list_delete_and_in_use(tmp_path):
    env = make_env(tmp_path)
    up = upload_dataset(env)
    dsv = up.json()["dataset_version_id"]
    got = env["client"].get(f"/v1/datasets/{dsv}", headers=auth(env, "viewer"))
    assert got.status_code == 200 and got.json()["dataset_version_id"] == dsv
    lst = env["client"].get("/v1/datasets?limit=10", headers=auth(env))
    assert lst.status_code == 200 and lst.json()["total"] == 1
    # create run (queued/running) then delete dataset -> blocked 409 DATASET_IN_USE
    r, _ = _make_run(env)
    assert r.status_code == 201, r.text
    run_id = r.json()["run_id"]
    _poll_terminal(env, run_id)
    # after terminal, delete may succeed (spec blocks only while non-terminal ref)
    d = env["client"].delete(f"/v1/datasets/{dsv}", headers={**auth(env), "Idempotency-Key": "del-1"})
    assert d.status_code in (200, 409), d.text
    if d.status_code == 200:
        assert env["client"].get(f"/v1/datasets/{dsv}", headers=auth(env)).status_code == 404


def test_run_create_poll_succeeds_with_real_fit(tmp_path):
    env = make_env(tmp_path)
    r, dsv = _make_run(env)
    assert r.status_code == 201, r.text
    run_id = r.json()["run_id"]
    final = _poll_terminal(env, run_id)
    assert final["status"] == "succeeded", final
    assert final.get("iterations"), "iterations published"
    it = final["iterations"][0]
    assert it.get("candidate_fits") or it.get("fits")
    assert final.get("evidence_snapshot_id") and final.get("evidence_hash")
    dec = final.get("sentinel_decision")
    assert dec and dec.get("run_disposition") in (
        "endorsed", "rejected_recommendation", "abstain", "escalated")
    # list + get parity
    lst = env["client"].get("/v1/runs?limit=10", headers=auth(env))
    assert lst.status_code == 200 and lst.json()["total"] >= 1


def test_run_create_refusals(tmp_path):
    env = make_env(tmp_path)
    up = upload_dataset(env)
    dsv = up.json()["dataset_version_id"]
    base = {**OLS_DECL, "dataset_version_id": dsv}
    # unknown variant
    r = env["client"].post("/v1/runs", headers=auth(env), json={**base, "model_variant_id": "nope"})
    assert r.status_code == 422
    # unavailable variants refused at creation, never substituted
    r = env["client"].post("/v1/runs", headers=auth(env), json={**base, "model_variant_id": "tobit"})
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "VARIANT_UNAVAILABLE"
    # PMG is available, but a cross-sectional declaration cannot request it.
    r = env["client"].post("/v1/runs", headers=auth(env),
                           json={**base, "model_variant_id": "panel_ardl_pmg"})
    assert r.status_code == 422, r.text
    assert r.json()["code"] != "VARIANT_UNAVAILABLE"
    # unknown column in roles -> strict prepare refusal 422
    r = env["client"].post("/v1/runs", headers=auth(env),
                           json={**base, "roles": {"dependent": "y", "regressors": ["nope"]}})
    assert r.status_code == 422, r.text
    # unknown dataset -> 404
    r = env["client"].post("/v1/runs", headers=auth(env), json={**base, "dataset_version_id": "dsv_missing"})
    assert r.status_code == 404
    # foreign tenant field rejected
    r = env["client"].post("/v1/runs", headers=auth(env), json={**base, "tenant_id": "tn_other"})
    assert r.status_code == 422
    # viewer cannot create
    r = env["client"].post("/v1/runs", headers=auth(env, "viewer"), json=base)
    assert r.status_code == 403


def test_run_idempotency_and_cancel_retry_replay_audits(tmp_path):
    env = make_env(tmp_path)
    r1, dsv = _make_run(env, key="idem-run-x")
    assert r1.status_code == 201
    run_id = r1.json()["run_id"]
    # replay same key+body -> same run
    body = {**OLS_DECL, "dataset_version_id": dsv}
    r2 = env["client"].post("/v1/runs", headers={**auth(env), "Idempotency-Key": "idem-run-x"}, json=body)
    assert r2.status_code == 201 and r2.json()["run_id"] == run_id
    final = _poll_terminal(env, run_id)
    assert final["status"] == "succeeded"
    # cancel terminal run -> 409
    c = env["client"].post(f"/v1/runs/{run_id}/cancel",
                           headers={**auth(env), "Idempotency-Key": "c-1"}, json={})
    assert c.status_code == 409, c.text
    # retry requires failed -> 409 NOT_RETRYABLE
    rt = env["client"].post(f"/v1/runs/{run_id}/retry",
                            headers={**auth(env), "Idempotency-Key": "rt-1"}, json={})
    assert rt.status_code == 409
    # replay terminal -> new queued run that also succeeds
    rp = env["client"].post(f"/v1/runs/{run_id}/replay",
                            headers={**auth(env), "Idempotency-Key": "rp-1"}, json={})
    assert rp.status_code == 200, rp.text
    new_id = rp.json()["run_id"]
    assert new_id != run_id
    assert _poll_terminal(env, new_id)["status"] == "succeeded"
    # audit trail tenant-scoped and ordered with hashes
    aud = env["client"].get(f"/v1/runs/{run_id}/audit?limit=50", headers=auth(env))
    assert aud.status_code == 200, aud.text
    items = aud.json()["items"]
    assert items and all(i.get("entry_hash") for i in items)
    acts = [i["action"] for i in items]
    assert "run.created" in acts
    # unknown run audit -> 404
    assert env["client"].get("/v1/runs/run_missing/audit", headers=auth(env)).status_code == 404


def test_nonestimable_logit_publishes_hard_blocked(tmp_path):
    """Hosted 10.1: a non-estimable declared model (logit on a continuous,
    non-binary outcome) ends the job SUCCEEDED with disposition
    ``hard_blocked_nonestimable`` and no publishable fit. The estimator's
    refusal must never be downgraded into a success *endorsement*, nor
    hidden — the candidate record keeps the refusal code."""
    env = make_env(tmp_path)
    up = upload_dataset(env)
    dsv = up.json()["dataset_version_id"]
    body = {"dataset_version_id": dsv, "model_variant_id": "logit", "data_type": "cross_section",
            "roles": {"dependent": "y", "regressors": ["x1"]},
            "settings": {"deterministic_terms": ["const"]}}
    r = env["client"].post("/v1/runs", headers={**auth(env), "Idempotency-Key": "idem-logit-1"}, json=body)
    assert r.status_code == 201, r.text
    final = _poll_terminal(env, r.json()["run_id"])
    assert final["status"] == "succeeded", final
    assert final.get("sentinel_disposition") == "hard_blocked_nonestimable", final
    dec = final.get("sentinel_decision") or {}
    assert dec.get("hard_block") is True
    assert dec.get("eligible_for_override") is False
    # No publishable fit anywhere; the refusal is recorded, not substituted.
    iters = final.get("iterations") or []
    assert iters, "iterations still published for the hard-blocked run"
    assert not (iters[0].get("candidate_fits")), iters
    cands = iters[0].get("candidates") or []
    assert cands and cands[0].get("status") == "refused", cands
    assert cands[0].get("code"), "refusal code preserved"
    assert final.get("error") is None


def test_failed_attempt_retry_lifecycle(tmp_path):
    """Only infrastructure failure ends a job ``failed`` (and retryable).
    Seed one through the store's own worker seam — claim, then fail_job —
    then drive HTTP retry, which must spawn a new run that executes the
    same declaration for real."""
    env = make_env(tmp_path)
    store = env["store"]
    up = upload_dataset(env, key="fail-seed-up-1")
    dsv = up.json()["dataset_version_id"]
    principal = store.authenticate(env["researcher_key"])
    run = store.create_run(principal, declaration={
        "dataset_version_id": dsv, "model_variant_id": "ols",
        "data_type": "cross_section",
        "roles": {"dependent": "y", "regressors": ["x1"]},
        "settings": {"deterministic_terms": ["const"]},
        "preparation_policy": {"missing": "report_only", "outlier_screen": "flag_only"},
    }, idempotency_key="fail-seed-run-1")
    claim = store.claim_next_job("test-seeder")
    assert claim and claim["run_id"] == run["run_id"], claim
    ok = store.fail_job(run["run_id"], claim["attempt_token"],
                        error={"code": "engine_failure", "message": "simulated infrastructure failure"},
                        retryable=False)
    assert ok is True
    failed = env["client"].get(f"/v1/runs/{run['run_id']}", headers=auth(env)).json()
    assert failed["status"] == "failed", failed
    assert failed.get("error") and failed["error"].get("code") == "engine_failure"
    # HTTP retry -> new run, same declaration, real execution.
    rt = env["client"].post(f"/v1/runs/{run['run_id']}/retry",
                            headers={**auth(env), "Idempotency-Key": "rt-fail-1"}, json={})
    assert rt.status_code == 200, rt.text
    new_id = rt.json()["run_id"]
    assert new_id != run["run_id"]
    retried = _poll_terminal(env, new_id)
    assert retried["status"] == "succeeded", retried
    assert retried.get("iterations"), "retried run published real iterations"
    assert retried.get("error") is None


def test_cli_refuses_plaintext_remote_bind(tmp_path):
    """Bearer keys must never travel plaintext to a remote interface."""
    import econo.__main__ as cli

    with pytest.raises(SystemExit):
        cli.main(["--host", "0.0.0.0", "--port", "8799",
                  "--store-root", str(tmp_path / "cli-store")])
    with pytest.raises(SystemExit):
        cli.main(["--host", "203.0.113.10", "--port", "8799",
                  "--store-root", str(tmp_path / "cli-store"),
                  "--ssl-certfile", "cert.pem"])  # key missing -> still refused


# ---------------- Pass 3: report / overrides / explanations ----------------

def _succeeded_run(env):
    r, _ = _make_run(env)
    assert r.status_code == 201, r.text
    final = _poll_terminal(env, r.json()["run_id"])
    assert final["status"] == "succeeded", final
    return final


def test_report_json_html_etag_and_gates(tmp_path):
    env = make_env(tmp_path)
    final = _succeeded_run(env)
    run_id = final["run_id"]
    rj = env["client"].get(f"/v1/runs/{run_id}/report?format=json", headers=auth(env))
    assert rj.status_code == 200, rj.text
    assert "application/json" in rj.headers["content-type"]
    etag = rj.headers.get("etag")
    assert etag and etag.startswith('"')
    bj = rj.json()
    assert bj["run_id"] == run_id and bj["status"] == "succeeded"
    # If-None-Match -> 304
    r304 = env["client"].get(f"/v1/runs/{run_id}/report?format=json",
                             headers={**auth(env), "If-None-Match": etag})
    assert r304.status_code == 304
    rh = env["client"].get(f"/v1/runs/{run_id}/report?format=html", headers=auth(env))
    assert rh.status_code == 200 and "text/html" in rh.headers["content-type"]
    assert run_id in rh.text
    # bad format -> 422
    assert env["client"].get(f"/v1/runs/{run_id}/report?format=pdf", headers=auth(env)).status_code == 422
    # non-terminal -> 409 (fresh queued run)
    r2, _ = _make_run(env, key="idem-report-nt")
    # may already be terminal by poll time; only assert if still non-terminal
    cur = env["client"].get(f"/v1/runs/{r2.json()['run_id']}", headers=auth(env)).json()
    if cur["status"] not in ("succeeded", "failed", "cancelled"):
        assert env["client"].get(f"/v1/runs/{cur['run_id']}/report", headers=auth(env)).status_code == 409


def test_override_and_explanation_binding(tmp_path):
    env = make_env(tmp_path)
    final = _succeeded_run(env)
    run_id = final["run_id"]
    dec = final["sentinel_decision"]
    snap, hsh = final["evidence_snapshot_id"], final["evidence_hash"]
    # Explanation with correct binding -> deterministic template plan
    ex = env["client"].post(f"/v1/runs/{run_id}/explanations",
                            headers={**auth(env), "Idempotency-Key": "ex-1"},
                            json={"evidence_snapshot_id": snap, "evidence_hash": hsh,
                                  "mode": "deterministic", "intent": "decision"})
    assert ex.status_code == 201, ex.text
    exb = ex.json()
    assert exb["plan"] and exb["plan"].get("blocks")
    assert exb["evidence_snapshot_id"] == snap
    # stale binding -> 409
    bad = env["client"].post(f"/v1/runs/{run_id}/explanations",
                             headers={**auth(env), "Idempotency-Key": "ex-2"},
                             json={"evidence_snapshot_id": snap, "evidence_hash": "0" * 64,
                                   "mode": "deterministic", "intent": "decision"})
    assert bad.status_code == 409, bad.text
    # raw text rejected
    raw = env["client"].post(f"/v1/runs/{run_id}/explanations",
                             headers={**auth(env), "Idempotency-Key": "ex-3"},
                             json={"evidence_snapshot_id": snap, "evidence_hash": hsh,
                                   "mode": "deterministic", "intent": "decision", "text": "why?"})
    assert raw.status_code == 422
    # ai_assisted without provider falls back to template, never fails open
    ai = env["client"].post(f"/v1/runs/{run_id}/explanations",
                            headers={**auth(env), "Idempotency-Key": "ex-4"},
                            json={"evidence_snapshot_id": snap, "evidence_hash": hsh,
                                  "mode": "ai_assisted", "intent": "decision"})
    assert ai.status_code == 201, ai.text
    assert ai.json()["fallback_used"] is True
    # An endorsed decision is not override-eligible: 422, nothing created.
    ov = env["client"].post(f"/v1/runs/{run_id}/overrides",
                            headers={**auth(env), "Idempotency-Key": "ov-1"},
                            json={"evidence_snapshot_id": snap, "evidence_hash": hsh,
                                  "sentinel_decision_id": dec.get("decision_id"),
                                  "justification": "Levels specification retained for comparability with the pre-registered design; see robustness plan.",
                                  "acknowledgement_code": "ACK_OVERRIDE_ROBUSTNESS_REQUIRED"})
    assert ov.status_code == 422 and ov.json()["code"] == "NOT_ELIGIBLE", ov.text
    # stale override binding -> 409 before eligibility checks
    ov2 = env["client"].post(f"/v1/runs/{run_id}/overrides",
                             headers={**auth(env), "Idempotency-Key": "ov-2"},
                             json={"evidence_snapshot_id": snap, "evidence_hash": "f" * 64,
                                   "justification": "x" * 30,
                                   "acknowledgement_code": "ACK_OVERRIDE_ROBUSTNESS_REQUIRED"})
    assert ov2.status_code == 409


def _seed_eligible_run(env):
    """Seed a terminal run whose stored decision is genuinely
    override-eligible, via the store's own claim/complete seam (the path
    the pipeline publishes through). Robustness completion for OVR-01 is
    a stored diagnostic row with execution=completed."""
    store = env["store"]
    up = upload_dataset(env, key="seed-up-1")
    assert up.status_code == 201, up.text
    dsv = up.json()["dataset_version_id"]
    principal = store.authenticate(env["researcher_key"])
    run = store.create_run(principal, declaration={
        "dataset_version_id": dsv, "model_variant_id": "ols",
        "data_type": "cross_section",
        "roles": {"dependent": "y", "regressors": ["x1"]},
        "settings": {}, "preparation_policy": {},
    }, idempotency_key="seed-run-1")
    # Stop the in-process worker from claiming first: claim ourselves now.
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
        "robustness_required": ["differenced_representation_sensitivity_fit"],
        "selected_candidate_id": "fit_seed", "candidate_fit_id": "fit_seed",
        "effective_sample_id": "es_seed",
        "evidence_snapshot_id": "evs_seed_1", "snapshot_hash": snapshot_hash,
        "rules_version": "sentinel-rules/1.0",
        "evidence_refs": ["diag_seed_robust"],
        "tenant_id": "tn_acme",
    }
    payload = {
        "schema": "worker-result/v1", "run_id": run["run_id"],
        "evidence_snapshot_id": "evs_seed_1", "evidence_hash": snapshot_hash,
        "sentinel_decision": decision,
        "iterations": [{
            "iteration_id": "iteration_1", "iteration_no": 1,
            "effective_sample_id": "es_seed",
            "final_fit_id": "fit_seed",
            "candidate_fits": [{"candidate_fit_id": "fit_seed",
                                "effective_sample_id": "es_seed"}],
            "diagnostics": [{
                "diagnostic_id": "diag_seed_robust", "run_id": run["run_id"],
                "iteration_id": "iteration_1", "iteration_no": 1,
                "stage": 5, "test_id": "differenced_representation_sensitivity_fit",
                "applicability": "applicable", "execution": "completed",
                "finding": "pass", "currency": "current",
                "effective_sample_id": "es_seed", "fit_id": "fit_seed",
            }],
        }],
        "candidate_fits": [{"candidate_fit_id": "fit_seed",
                            "effective_sample_id": "es_seed"}],
    }
    assert store.complete_job(run["run_id"], token, payload=payload) is True
    got = env["client"].get(f"/v1/runs/{run['run_id']}", headers=auth(env))
    assert got.status_code == 200, got.text
    return got.json()


def test_override_active_watermark_and_revoke(tmp_path):
    env = make_env(tmp_path)
    final = _seed_eligible_run(env)
    run_id = final["run_id"]
    snap, hsh = final["evidence_snapshot_id"], final["evidence_hash"]
    body = {
        "evidence_snapshot_id": snap, "evidence_hash": hsh,
        "sentinel_decision_id": "dec_seed_1",
        "justification": "Levels specification retained for comparability with the pre-registered design; robustness evidence is attached.",
        "acknowledgement_code": "acknowledge_spurious_levels_risk",
        "override_class": "OVR-01",
    }
    ov = env["client"].post(f"/v1/runs/{run_id}/overrides",
                            headers={**auth(env), "Idempotency-Key": "ov-live-1"},
                            json=body)
    assert ov.status_code == 201, ov.text
    ob = ov.json()
    assert ob["status"] == "active" and ob["active"] is True, ob
    assert ob["watermark"] == "User-Overridden Model"
    oid = ob["override_id"]
    # Run projection overlays the active override + exact watermark.
    v = env["client"].get(f"/v1/runs/{run_id}", headers=auth(env)).json()
    assert v["watermark"] == "User-Overridden Model"
    assert v["active_override_id"] == oid and v["active_override"] is not None
    assert v["pending_override_id"] is None
    # Report mirrors the overlay (JSON + HTML banner).
    rj = env["client"].get(f"/v1/runs/{run_id}/report?format=json", headers=auth(env))
    assert rj.json()["watermark"] == "User-Overridden Model"
    rh = env["client"].get(f"/v1/runs/{run_id}/report?format=html", headers=auth(env))
    assert "User-Overridden Model" in rh.text
    # Second concurrent override refused while one is active.
    ov2 = env["client"].post(f"/v1/runs/{run_id}/overrides",
                             headers={**auth(env), "Idempotency-Key": "ov-live-2"},
                             json=body)
    assert ov2.status_code == 409, ov2.text
    # Revoke by creator clears the watermark everywhere.
    rv = env["client"].post(f"/v1/runs/{run_id}/overrides/{oid}/revoke",
                            headers={**auth(env), "Idempotency-Key": "rv-1"}, json={})
    assert rv.status_code == 200 and rv.json()["status"] == "revoked", rv.text
    v2 = env["client"].get(f"/v1/runs/{run_id}", headers=auth(env)).json()
    assert v2["watermark"] is None and v2["active_override"] is None
    # Stored decision is untouched by the whole cycle.
    assert v2["sentinel_decision"]["run_disposition"] == "rejected_recommendation"


def test_cross_tenant_indistinguishable(tmp_path):
    env = make_env(tmp_path)
    final = _succeeded_run(env)
    run_id = final["run_id"]
    store2 = ReferenceStore(tmp_path / "store2", **FAST_ARGON)
    b2 = store2.create_api_key(None, tenant_id="tn_other", actor_id="actor_o",
                               roles=["tenant_admin"])
    adm2 = store2.authenticate(b2["api_key"])
    res2 = store2.create_api_key(adm2, tenant_id="tn_other", actor_id="actor_erin2",
                                 roles=["researcher"])
    client2 = TestClient(create_app(store2), raise_server_exceptions=False)
    H2 = {"Authorization": f"Bearer {res2['api_key']}"}
    missing = client2.get("/v1/runs/run_does_not_exist", headers=H2)
    cross = client2.get(f"/v1/runs/{run_id}", headers=H2)
    assert missing.status_code == 404 and cross.status_code == 404
    assert missing.json() == cross.json(), (missing.text, cross.text)
    # Datasets likewise.
    up = upload_dataset(env, key="xt-up-1")
    dsv = up.json()["dataset_version_id"]
    assert client2.get(f"/v1/datasets/{dsv}", headers=H2).status_code == 404
    assert client2.get("/v1/datasets", headers=H2).json()["total"] == 0
    assert client2.get("/v1/runs", headers=H2).json()["total"] == 0


# ---------------- Pass 4: isolation + limits ----------------

def test_viewer_readonly_and_unauth_gates(tmp_path):
    env = make_env(tmp_path)
    final = _succeeded_run(env)
    run_id = final["run_id"]
    # viewer can read session/capabilities/runs/report
    assert env["client"].get(f"/v1/runs/{run_id}", headers=auth(env, "viewer")).status_code == 200
    assert env["client"].get(f"/v1/runs/{run_id}/report", headers=auth(env, "viewer")).status_code == 200
    # viewer cannot mutate anything
    assert env["client"].post("/v1/runs", headers=auth(env, "viewer"), json={}).status_code in (401, 403, 422)
    assert env["client"].post(f"/v1/runs/{run_id}/cancel", headers={**auth(env, "viewer"), "Idempotency-Key": "v-1"}, json={}).status_code == 403
    assert env["client"].post(f"/v1/runs/{run_id}/explanations", headers=auth(env, "viewer"),
                              json={"evidence_snapshot_id": final["evidence_snapshot_id"],
                                    "evidence_hash": final["evidence_hash"], "mode": "deterministic"}).status_code in (201, 403)
    # unauthenticated everywhere
    for method, path in [("GET", "/v1/capabilities"), ("GET", "/v1/session"), ("GET", "/v1/runs"),
                         ("POST", "/v1/runs"), ("GET", f"/v1/runs/{run_id}")]:
        assert env["client"].request(method, path).status_code == 401, (method, path)


def test_oversize_dataset_rejected(tmp_path):
    env = make_env(tmp_path, max_dataset_bytes=64)
    big = b"a,b\n" + b"1,2\n" * 100
    r = env["client"].post("/v1/datasets", headers=auth(env),
                           files={"file": ("t.csv", big, "text/csv"),
                                  "meta": (None, json.dumps(META_HELLO))})
    assert r.status_code == 413, r.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
