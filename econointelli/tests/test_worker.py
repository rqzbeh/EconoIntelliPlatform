"""Real-child behavior tests for econo.worker (leaf 1.11).

Seams under test (module-interfaces.md composition contract, spec-hosted
§10-14): Worker(store, scratch_root).run_once() claims one job, runs the
pipeline in a fresh subprocess child (strict cwd, scrubbed environment,
bounded wall time / output / result size), heartbeats the lease while
waiting, and commits exactly one fenced terminal outcome through the
store: complete_job (succeeded), acknowledge_cancel (cancelled after a
cancel request), or fail_job (retryable for transient child failure,
non-retryable for contract violations). A stale/leaked attempt can never
publish: the store CAS fences it and the worker discards the payload.

Tests drive the REAL ReferenceStore in a temp root and REAL subprocess
children (sleeping, noisy, grandchild-spawning) -- not mocks -- including
cancellation after work begins and stale-attempt writes. The pipeline is
injected as an importable reference (string "module:function" resolved
inside the child); production default is econo.pipeline:analyze.
"""

import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.store import ReferenceStore  # noqa: E402
from econo import worker as worker_mod  # noqa: E402

FIXTURE_SOURCE = '''
"""Test pipeline child fixture (written per-test into a temp dir)."""
import json
import os
import pathlib
import subprocess
import sys
import time


def _ok(job, stage_callback=None, cancelled=None):
    jobdir = pathlib.Path(job["_job_dir"])
    return {
        "schema": "worker-result/v1",
        "run_id": job["run_id"],
        "token_echo_is_present": "ECONO_ATTEMPT_TOKEN" in os.environ,
        "api_key_is_present": any(k.endswith("_API_KEY") for k in os.environ),
        "cwd_is_jobdir": str(pathlib.Path.cwd().resolve()) == str((jobdir / "cwd").resolve()),
        "job_files": sorted(p.name for p in jobdir.iterdir()),
        "iterations": [{"iteration_no": 1, "diagnostics": []}],
        "sentinel_decision": {"run_disposition": "abstain"},
    }


def run_ok(job, stage_callback=None, cancelled=None):
    return _ok(job, stage_callback=stage_callback, cancelled=cancelled)


def run_sleep(job, stage_callback=None, cancelled=None):
    jobdir = pathlib.Path(job["_job_dir"])
    (jobdir / "started.marker").write_text("started", encoding="utf-8")
    for _ in range(600):
        if cancelled and cancelled():
            raise RuntimeError("cancelled probe fired")
        time.sleep(0.1)
    return {"schema": "worker-result/v1", "run_id": job["run_id"]}


def run_grandchild(job, stage_callback=None, cancelled=None):
    jobdir = pathlib.Path(job["_job_dir"])
    gc = jobdir / "grandchild.py"
    gc.write_text(
        "import pathlib,sys,time\\n"
        "p=pathlib.Path(sys.argv[1]);p.write_text(\'alive\')\\n"
        "time.sleep(60)\\n"
        "p.write_text(\'completed\')\\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen([sys.executable, str(gc), str(jobdir / "gc_started")])
    (jobdir / "gc.pid").write_text(str(proc.pid), encoding="utf-8")
    (jobdir / "started.marker").write_text("started", encoding="utf-8")
    proc.wait()
    return {"schema": "worker-result/v1", "run_id": job["run_id"]}


def run_noisy(job, stage_callback=None, cancelled=None):
    sys.stdout.write("x" * 200000)
    sys.stdout.flush()
    return {"schema": "worker-result/v1", "run_id": job["run_id"],
            "iterations": [], "sentinel_decision": {"run_disposition": "abstain"}}


def run_oversize(job, stage_callback=None, cancelled=None):
    return {"schema": "worker-result/v1", "run_id": job["run_id"],
            "blob": "x" * 5000,
            "iterations": [], "sentinel_decision": {"run_disposition": "abstain"}}


def run_exit4(job, stage_callback=None, cancelled=None):
    raise RuntimeError("boom")


def run_slow_ok(job, stage_callback=None, cancelled=None):
    time.sleep(1.5)
    return _ok(job, stage_callback=stage_callback, cancelled=cancelled)
'''

# No fixture file ships in the deliverable tree: make_worker writes
# FIXTURE_SOURCE into the test's tmp_path and puts that dir on the
# child's PYTHONPATH.
FAST_ARGON = {"argon2_time_cost": 1, "argon2_memory_cost": 1024,
              "argon2_parallelism": 1}
CSV = b"firm,quarter,y,x1\n001,2024Q1,1.5,2\n002,2024Q1,2.5,3\n"


def build_env(tmp_path, **store_kwargs):
    store_kwargs.setdefault("lease_seconds", 2)
    store = ReferenceStore(tmp_path / "store", **store_kwargs)
    issued = store.create_api_key(None, tenant_id="tn_acme",
                                  actor_id="actor_admin", roles=["tenant_admin"])
    admin = store.authenticate(issued["api_key"])
    issued = store.create_api_key(admin, tenant_id="tn_acme",
                                  actor_id="actor_erin", roles=["researcher"])
    principal = store.authenticate(issued["api_key"])
    version = store.put_dataset_version(
        principal, content=CSV, headers=["firm", "quarter", "y", "x1"], row_count=2)
    run = store.create_run(principal, declaration={
        "dataset_version_id": version["dataset_version_id"],
        "model_variant_id": "fixed_effects", "data_type": "panel",
        "roles": {"dependent": "y", "regressors": ["x1"],
                  "entity_key": "firm", "time_key": "quarter",
                  "frequency": "quarterly"},
        "settings": {"significance_level": 0.05},
    })
    return store, principal, run


def make_worker(env_store, tmp_path, mode, **kwargs):
    # Write the fixture module into this test's temp dir (never shipped)
    # and put that dir on the child's PYTHONPATH.
    fixture_dir = tmp_path / "fixture_pkg"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    (fixture_dir / "worker_child_fixture.py").write_text(FIXTURE_SOURCE, encoding="utf-8")
    kwargs.setdefault("pipeline_ref", f"worker_child_fixture:run_{mode}")
    kwargs.setdefault("pythonpath_entries", [str(fixture_dir)])
    return worker_mod.Worker(env_store, tmp_path / "scratch", **kwargs)


def wait_for_file(path, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pathlib.Path(path).exists():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture()
def scratch_job(tmp_path):
    return tmp_path / "scratch" / "job"


# -- round 1 tracers ---------------------------------------------------------

def test_run_once_no_work_returns_none(tmp_path):
    store, principal, run = build_env(tmp_path)
    store.cancel_run(principal, run["run_id"])
    w = make_worker(store, tmp_path, "ok")
    assert w.run_once() is None


def test_ok_child_completes_scrubbed_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.setenv("ECONO_ATTEMPT_TOKEN", "att_must_not_leak")
    monkeypatch.setenv("SOMETHING_API_KEY", "secret_must_not_leak")
    store, principal, run = build_env(tmp_path)
    w = make_worker(store, tmp_path, "ok")
    outcome = w.run_once()
    assert outcome["status"] == "succeeded", outcome
    assert outcome["run_id"] == run["run_id"]
    done = store.get_run(principal, run["run_id"])
    assert done["status"] == "succeeded"
    payload = done["result_payload"]
    assert payload["token_echo_is_present"] is False
    assert payload["api_key_is_present"] is False
    assert payload["cwd_is_jobdir"] is True
    assert "job.json" in payload["job_files"]
    assert not (tmp_path / "scratch").exists() or list((tmp_path / "scratch").rglob("*")) == []


def test_cancel_sleeping_child_kills_and_acks(tmp_path):
    store, principal, run = build_env(tmp_path)
    w = make_worker(store, tmp_path, "sleep")
    result = {}

    def drive():
        result["outcome"] = w.run_once()

    t = threading.Thread(target=drive, daemon=True)
    t.start()
    # Find the child job dir and wait until the child is really sleeping.
    jobdir = None
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        hits = list(tmp_path.glob("scratch/*/attempt-*/job/started.marker"))
        if hits:
            jobdir = hits[0].parent
            break
        time.sleep(0.05)
    assert jobdir is not None, "child never started"
    store.cancel_run(principal, run["run_id"])
    t.join(timeout=20)
    assert not t.is_alive(), "run_once did not return after cancel"
    assert result["outcome"]["status"] == "cancelled", result
    final = store.get_run(principal, run["run_id"])
    assert final["status"] == "cancelled"
    assert final["result_payload"] is None
    assert not jobdir.exists()


# -- round 2: bounds, fencing, tree kill, forever ------------------------------

def _start_run_once(store, principal, run, tmp_path, mode, **kwargs):
    kwargs.setdefault("heartbeat_seconds", 0.5)
    w = make_worker(store, tmp_path, mode, **kwargs)
    result = {}

    def drive():
        result["outcome"] = w.run_once()

    t = threading.Thread(target=drive, daemon=True)
    t.start()
    deadline = time.monotonic() + 20
    jobdir = None
    while time.monotonic() < deadline and jobdir is None:
        hits = list(tmp_path.glob("scratch/*/attempt-*/job/started.marker"))
        if hits:
            jobdir = hits[0].parent
        else:
            time.sleep(0.05)
    return w, t, result, jobdir


def test_wall_timeout_kills_and_fails_retryably(tmp_path):
    store, principal, run = build_env(tmp_path)
    w = make_worker(store, tmp_path, "sleep", wall_seconds=2,
                    heartbeat_seconds=0.5)
    _, t, result, jobdir = _start_run_once(store, principal, run, tmp_path,
                                           "sleep", wall_seconds=2,
                                           heartbeat_seconds=0.5)
    t.join(timeout=20)
    assert not t.is_alive()
    assert result["outcome"]["status"] == "failed", result
    assert result["outcome"]["error_code"] == "WORKER_TIMEOUT", result
    assert store.get_run(principal, run["run_id"])["status"] in ("queued", "failed")
    assert jobdir is None or not jobdir.exists()


def test_lease_loss_discards_child_and_fences_write(tmp_path):
    """Zombie attempt: expired lease mid-run -> child killed, no publication.

    Heartbeat interval (2s) exceeds the lease (1s), so the lease expires
    while the child sleeps; reap_expired_leases fences the token, the
    next heartbeat probe sees extended=False and the supervisor kills
    the child tree and discards any result.
    """
    store, principal, run = build_env(tmp_path, lease_seconds=1)
    _, t, result, jobdir = _start_run_once(store, principal, run, tmp_path,
                                           "sleep", heartbeat_seconds=2)
    assert jobdir is not None
    time.sleep(1.3)
    store.reap_expired_leases()
    t.join(timeout=20)
    assert not t.is_alive(), "worker did not exit after lease loss"
    assert result["outcome"]["status"] in ("fenced", "cancelled", "failed"), result
    final = store.get_run(principal, run["run_id"])
    # No stale attempt published a result.
    assert final["result_payload"] is None
    assert final["status"] != "succeeded"
    assert jobdir is not None and not jobdir.exists()


def test_grandchild_tree_killed_on_cancel(tmp_path):
    store, principal, run = build_env(tmp_path)
    _, t, result, jobdir = _start_run_once(store, principal, run, tmp_path,
                                           "grandchild", heartbeat_seconds=0.5)
    assert jobdir is not None, "grandchild child never started"
    gc_pid_file = jobdir / "gc.pid"
    assert wait_for_file(gc_pid_file)
    gc_pid = int(gc_pid_file.read_text().strip())
    store.cancel_run(principal, run["run_id"])
    t.join(timeout=25)
    assert not t.is_alive(), "run_once hung after cancel"
    assert result["outcome"]["status"] == "cancelled", result
    # Give the OS a moment, then assert the grandchild is gone (Windows:
    # tasklist exit code; POSIX: kill(pid,0)).
    time.sleep(0.5)
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {gc_pid}", "/NH"],
                             capture_output=True, text=True)
        assert str(gc_pid) not in out.stdout, f"grandchild {gc_pid} still alive"
    else:
        alive = True
        try:
            os.kill(gc_pid, 0)
        except ProcessLookupError:
            alive = False
        assert not alive
    assert not jobdir.exists()


def test_noisy_child_output_bounded_but_result_accepted(tmp_path):
    store, principal, run = build_env(tmp_path)
    w = make_worker(store, tmp_path, "noisy", max_output_bytes=4096)
    outcome = w.run_once()
    assert outcome["status"] == "succeeded", outcome
    done = store.get_run(principal, run["run_id"])
    assert done["status"] == "succeeded"
    assert done["result_payload"].get("worker_output_truncated") is True


def test_oversize_result_rejected_non_retryable(tmp_path):
    store, principal, run = build_env(tmp_path)
    w = make_worker(store, tmp_path, "oversize", max_result_bytes=2048)
    outcome = w.run_once()
    assert outcome["status"] == "failed", outcome
    assert outcome["error_code"] == "RESULT_TOO_LARGE", outcome
    final = store.get_run(principal, run["run_id"])
    assert final["status"] == "failed"
    assert final["result_payload"] is None


def test_child_hard_failure_is_retryable_infra(tmp_path):
    store, principal, run = build_env(tmp_path)
    w = make_worker(store, tmp_path, "exit4")
    outcome = w.run_once()
    assert outcome["status"] == "failed", outcome
    assert outcome["error_code"] == "CHILD_FAILED", outcome
    final = store.get_run(principal, run["run_id"])
    # Retryable: requeued within budget (store owns the budget).
    assert final["status"] in ("queued", "failed"), final["status"]
    assert final["error"]["code"] == "CHILD_FAILED"


def test_run_forever_processes_and_exits_on_stop(tmp_path):
    store, principal, run = build_env(tmp_path)
    w = make_worker(store, tmp_path, "ok")
    result = {}

    def drive():
        result["stats"] = w.run_forever(max_idle_polls=3)

    t = threading.Thread(target=drive, daemon=True)
    t.start()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if store.get_run(principal, run["run_id"])["status"] == "succeeded":
            break
        time.sleep(0.1)
    assert store.get_run(principal, run["run_id"])["status"] == "succeeded"
    w.request_stop()
    t.join(timeout=15)
    assert not t.is_alive(), "run_forever did not stop"
    assert result["stats"]["succeeded"] >= 1, result


def test_stale_token_cannot_overwrite_new_attempt(tmp_path):
    """A fenced zombie completion never replaces the winner's result."""
    store, principal, run = build_env(tmp_path)
    w = make_worker(store, tmp_path, "ok")
    outcome = w.run_once()
    assert outcome["status"] == "succeeded"
    done1 = store.get_run(principal, run["run_id"])
    payload1 = done1["result_payload"]
    # Simulate a zombie write with a bogus token: store must fence it.
    assert not store.complete_job(run["run_id"], "att_bogus_token",
                                  payload={"schema": "worker-result/v1"})
    done2 = store.get_run(principal, run["run_id"])
    assert done2["result_payload"] == payload1
    assert done2["status"] == "succeeded"
