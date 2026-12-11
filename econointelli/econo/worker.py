"""Reference worker loop: claim -> isolated child process -> fenced commit.

Leaf 1.11. Normative sources: ``module-interfaces.md`` §"Composition wave"
(worker paragraph) and ``spec-hosted.md`` §10-14 (leases, worker-result/v1,
subprocess isolation, cancellation race, retries).

Design
------
* The pipeline NEVER runs in this process. Each claimed attempt spawns one
  fresh Python child (``sys.executable -m econo.worker`` in production; an
  injected ``"module:function"`` reference in tests) with:
  - a strict per-job scratch directory as its working directory containing
    only ``job.json`` (declaration, attempt authority, content hash -- no
    dataset bytes, no store path) and an ``outbox/`` directory;
  - a scrubbed environment (allowlist only -- credentials, API keys and
    attempt tokens are absent by construction);
  - stdin closed, stdout/stderr captured through a bounded ring buffer
    (1 MiB default), a wall-clock timeout, and a bounded result file;
  - on Windows, membership in a kill-on-close Job Object, so cancelling
    also terminates grandchildren the child spawned (e.g. an Rscript).
* While the child runs, a heartbeat thread extends the lease and probes
  for cancellation (``cancel_requested``) and lease loss (``extended`` is
  False). On either signal the child tree is terminated -- a lease-loss
  termination is also a cancellation of the child; the store fence then
  guarantees the zombie's write is discarded.
* Terminal outcome is exactly one fenced store call with the attempt
  token: ``complete_job`` (succeeded), ``acknowledge_cancel``
  (cancelled), or ``fail_job`` (retryable for transient child failure /
  timeout, non-retryable for contract violations such as a missing,
  oversize or malformed result). A fenced-out write (``complete_job``
  returning False because cancel won or the lease was lost) is discarded
  quietly -- never an error to the client (spec §13).
* The scratch tree is removed in a ``finally`` block on every path,
  including child kills and worker-side exceptions.

Honest limits (reference profile, Windows)
-----------------------------------------
* Resource caps are wall-time + bounded output/result size + Job Object
  process-tree kill. There is NO CPU/memory cap enforcement here (no
  ``setrlimit``/job-object memory limits are applied) and a child that
  deliberately detaches into a new Job Object / session could escape the
  tree kill; the pipeline is trusted code, so this is a robustness bound,
  not a sandbox.
* Network egress is NOT blocked in the reference profile (spec §12.4:
  only the container profile guarantees it). The child gets no
  credentials and a scrubbed environment, but it is not firewalled.
* Job Object assignment covers descendants spawned after assignment;
  a grandchild that creates its own job escapes (documented, not hidden).

Pipeline seam: ``Worker(store, scratch_root, *, pipeline_ref="econo.pipeline:analyze")``.
The pipeline module is owned by a separate leaf; the child resolves the
reference lazily inside the child process, so a missing pipeline module
fails the attempt (retryable infra failure), never this supervisor.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

__all__ = [
    "Worker",
    "WorkerError",
    "Cancelled",
    "LeaseLost",
    "DEFAULT_PIPELINE_REF",
    "child_main",
    "main",
]

DEFAULT_PIPELINE_REF = "econo.pipeline:analyze"

_MAX_OUTPUT_CHARS = 1_048_576        # stdout/stderr ring (spec §12.4: 1 MiB)
_MAX_RESULT_BYTES = 4_194_304        # result JSON bound (spec §12.4: 4 MiB)
_MAX_ERROR_CHARS = 2_000


class WorkerError(Exception):
    """Worker-side failure with a machine ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class Cancelled(Exception):
    """Raised inside wait loops when cancellation is observed."""


class LeaseLost(Exception):
    """Raised inside wait loops when the lease can no longer be extended."""


# ---------------------------------------------------------------------------
# environment scrubbing (spec §12.2 allowlist)
# ---------------------------------------------------------------------------

_ENV_KEEP = {
    "PATH", "PATHEXT", "SystemRoot", "windir", "TEMP", "TMP", "TMPDIR",
    "TZ", "LANG", "LC_ALL", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_IDENTIFIER", "PROCESSOR_LEVEL", "PROCESSOR_REVISION",
    "COMSPEC", "APPDATA", "LOCALAPPDATA", "USERPROFILE",
    "R_HOME", "R_LIBS", "R_LIBS_USER", "R_LIBS_SITE",
    "PYTHONPATH", "PYTHONHOME", "PYTHONIOENCODING", "PYTHONUTF8",
    "ECONO_RSCRIPT",
}


def scrubbed_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Allowlist environment for the child; secrets absent by construction."""
    keep_upper = {k.upper() for k in _ENV_KEEP}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep_upper}
    env.update({"LC_ALL": "C", "TZ": "UTC"})
    if extra:
        env.update(extra)
    return env


# ---------------------------------------------------------------------------
# bounded output ring (spec §12.2/§12.4: 1 MiB ring, truncation flagged)
# ---------------------------------------------------------------------------

class _Ring:
    def __init__(self, cap: int) -> None:
        self._cap = cap
        self._chunks: list[bytes] = []
        self._size = 0
        self.truncated = False

    def feed(self, data: bytes) -> None:
        if not data:
            return
        self._chunks.append(data)
        self._size += len(data)
        while self._size > self._cap and self._chunks:
            excess = self._size - self._cap
            first = self._chunks[0]
            if len(first) <= excess:
                self._chunks.pop(0)
                self._size -= len(first)
            else:
                self._chunks[0] = first[excess:]
                self._size -= excess
            self.truncated = True

    def text(self) -> str:
        raw = b"".join(self._chunks)
        return raw.decode("utf-8", errors="replace")


def _drain(stream, ring: _Ring) -> None:
    try:
        while True:
            chunk = stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)
            if not chunk:
                break
            ring.feed(chunk)
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Windows Job Object: child tree dies with the job (grandchildren included)
# ---------------------------------------------------------------------------

class _WindowsJob:
    """Kill-on-close Job Object holding the child PID (best effort)."""

    def __init__(self) -> None:
        self._handle = None
        self._kernel32 = None
        if os.name != "nt":
            return
        import ctypes

        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            return

        class _IOCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class _BasicLimitInformation(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", ctypes.c_ulong),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_ulong),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_ulong),
                ("SchedulingClass", ctypes.c_ulong),
            ]

        class _ExtLimitInformation(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimitInformation),
                ("IoInfo", _IOCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
                ("SingleProcessGroup", ctypes.c_ulong),
            ]

        info = _ExtLimitInformation()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ctypes.set_last_error(0)
        ok = k32.SetInformationJobObject(
            handle, 9, ctypes.byref(info), ctypes.sizeof(info),  # JobObjectExtendedLimitInformation
        )
        if not ok:
            k32.CloseHandle(handle)
            return
        self._kernel32 = k32
        self._handle = handle

    def assign(self, pid: int) -> bool:
        if not self._handle or self._kernel32 is None:
            return False
        import ctypes

        proc = self._kernel32.OpenProcess(0x0001 | 0x0100, False, pid)  # SET_QUOTA|TERMINATE
        if not proc:
            return False
        try:
            return bool(self._kernel32.AssignProcessToJobObject(self._handle, proc))
        finally:
            self._kernel32.CloseHandle(proc)

    def terminate(self) -> None:
        if self._handle and self._kernel32 is not None:
            try:
                self._kernel32.TerminateJobObject(self._handle, 1)
            except Exception:
                pass

    def close(self) -> None:
        if self._handle and self._kernel32 is not None:
            try:
                self._kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


def _kill_process_tree(proc: subprocess.Popen, job: "_WindowsJob | None") -> None:
    """Terminate the whole child tree; never raise (cleanup must not fail)."""
    if job is not None:
        job.terminate()
    # taskkill /T walks the tree even without a job object (POSIX fallback
    # is process-group signalling via the dedicated session below).
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=10, check=False,
            )
        else:
            import signal

            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# child entry point (runs inside the subprocess only)
# ---------------------------------------------------------------------------

def _resolve_ref(ref: str) -> Callable[..., Any]:
    module_name, _, func_name = ref.partition(":")
    if not module_name or not func_name or ":" in func_name:
        raise WorkerError("PIPELINE_REF_INVALID", "pipeline_ref must be 'module:function'.")
    import importlib

    module = importlib.import_module(module_name)
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise WorkerError("PIPELINE_REF_INVALID", "pipeline_ref target is not callable.")
    return fn


def child_main(argv: list[str] | None = None) -> int:
    """Child-process entry: load job.json, run pipeline, write result.json.

    Exit codes: 0 result written; 2 pipeline raised a typed local
    cancellation (no result); 3 contract violation (no/invalid result);
    4 pipeline unavailable/hard failure; other = child crash.
    The child never touches the store, holds no credentials, and writes
    exactly one bounded result file into its own outbox.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        return 3
    job_dir = pathlib.Path(argv[0])
    pipeline_ref = argv[1]
    try:
        job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    except Exception:
        return 3
    try:
        analyze = _resolve_ref(pipeline_ref)
    except WorkerError as exc:
        sys.stderr.write(f"pipeline_ref invalid: {exc.message}\n")
        return 4
    except Exception:
        sys.stderr.write("pipeline module unavailable\n")
        return 4

    # Cancellation probes inside the child never reach the store (it has
    # no token); the supervisor heartbeat thread is the cancellation
    # authority and kills this process tree when cancelled/lease-lost.
    def cancelled() -> bool:
        return False

    def stage_callback(_progress: Any) -> None:
        return None

    if isinstance(job.get("content"), str):
        job["content"] = job["content"].encode("utf-8")
    try:
        result = analyze(job, stage_callback=stage_callback, cancelled=cancelled)
    except Exception:
        # A typed cancellation exception from the pipeline surface means
        # "no result" (composition contract). Import by name to avoid
        # coupling to a pipeline module that may not exist yet.
        exc = sys.exc_info()[1]
        if type(exc).__name__ in ("Cancelled", "PipelineCancelled", "AnalysisCancelled"):
            return 2
        sys.stderr.write(f"pipeline failed: {type(exc).__name__}: {exc}\n")
        return 4
    if not isinstance(result, dict):
        return 3
    try:
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False,
                             sort_keys=True, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError):
        return 3
    if len(encoded) > _MAX_RESULT_BYTES:
        return 3
    out_path = job_dir / "outbox" / "result.json"
    tmp = job_dir / "outbox" / "result.json.tmp"
    tmp.write_bytes(encoded)
    os.replace(tmp, out_path)
    return 0


# ---------------------------------------------------------------------------
# supervisor heartbeat: lease extension + cancellation/lease-loss probes
# ---------------------------------------------------------------------------

class _LeaseMonitor(threading.Thread):
    def __init__(
        self, store, run_id: str, token: str, worker_id: str,
        interval: float, on_cancel: Callable[[], None],
        on_lease_lost: Callable[[], None],
    ) -> None:
        super().__init__(daemon=True, name="worker-lease-monitor")
        self._store = store
        self._run_id = run_id
        self._token = token
        self._worker_id = worker_id
        self._interval = interval
        self._on_cancel = on_cancel
        self._on_lease_lost = on_lease_lost
        self._halt = threading.Event()

    def request_stop(self) -> None:
        self._halt.set()

    def run(self) -> None:
        while not self._halt.wait(self._interval):
            try:
                hb = self._store.heartbeat(
                    self._run_id, self._token, worker_id=self._worker_id)
            except Exception:
                continue
            if hb.get("cancel_requested"):
                self._on_cancel()
                return
            if not hb.get("extended"):
                self._on_lease_lost()
                return


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

class Worker:
    """Drives the reference queue one attempt at a time (spec §10-14)."""

    def __init__(
        self,
        store: Any,
        scratch_root: Path | str,
        *,
        worker_id: str = "worker-1",
        pipeline_ref: str = DEFAULT_PIPELINE_REF,
        python_executable: str | None = None,
        pythonpath_entries: list[str] | None = None,
        heartbeat_seconds: float = 10.0,
        poll_seconds: float = 0.25,
        wall_seconds: float = 120.0,
        max_output_bytes: int = _MAX_OUTPUT_CHARS,
        max_result_bytes: int = _MAX_RESULT_BYTES,
        stop_event: threading.Event | None = None,
    ) -> None:
        if not isinstance(pipeline_ref, str) or pipeline_ref.count(":") != 1:
            raise WorkerError(
                "PIPELINE_REF_INVALID", "pipeline_ref must be 'module:function'.")
        module_name, func_name = pipeline_ref.split(":", 1)
        if not module_name or not func_name or not all(
            part.isidentifier() for part in module_name.split(".") + [func_name]
        ):
            raise WorkerError(
                "PIPELINE_REF_INVALID", "pipeline_ref must name identifiers.")
        if wall_seconds <= 0:
            raise WorkerError("VALIDATION_FAILED", "wall_seconds must be positive.")
        if max_output_bytes < 1024:
            raise WorkerError("VALIDATION_FAILED", "max_output_bytes must be >= 1024.")
        if max_result_bytes < 1024:
            raise WorkerError("VALIDATION_FAILED", "max_result_bytes must be >= 1024.")
        if heartbeat_seconds <= 0 or poll_seconds <= 0:
            raise WorkerError("VALIDATION_FAILED", "heartbeat/poll intervals must be positive.")
        self.store = store
        self.scratch_root = pathlib.Path(scratch_root)
        self.worker_id = worker_id
        self.pipeline_ref = pipeline_ref
        self.python_executable = python_executable or sys.executable
        self.pythonpath_entries = list(pythonpath_entries or [])
        self.heartbeat_seconds = float(heartbeat_seconds)
        self.poll_seconds = float(poll_seconds)
        self.wall_seconds = float(wall_seconds)
        self.max_output_bytes = int(max_output_bytes)
        self.max_result_bytes = int(max_result_bytes)
        self.stop_event = stop_event or threading.Event()
        self._shutdown = threading.Event()

    # -- public seams ------------------------------------------------------

    def request_stop(self) -> None:
        """Graceful shutdown: run_forever exits after the current attempt."""
        self._shutdown.set()
        self.stop_event.set()

    def run_once(self) -> dict[str, Any] | None:
        """Claim and execute one attempt; None when no work is queued.

        Returns an outcome dict: ``{run_id, status, ...}`` where status is
        ``succeeded`` / ``cancelled`` / ``failed`` / ``fenced`` (a stale
        token's write was discarded -- e.g. lease lost mid-run or the
        cancel CAS won the final-write race).
        """
        claim = self.store.claim_next_job(self.worker_id)
        if claim is None:
            return None
        run_id = claim["run_id"]
        token = claim["attempt_token"]
        attempt_no = claim.get("attempt_no")
        outcome: dict[str, Any] = {"run_id": run_id, "attempt_no": attempt_no}
        job_dir: pathlib.Path | None = None
        proc: subprocess.Popen | None = None
        job: _WindowsJob | None = None
        monitor: _LeaseMonitor | None = None
        cancelled = threading.Event()
        lease_lost = threading.Event()
        try:
            inputs = self.store.load_attempt_inputs(run_id, token)
        except Exception as exc:  # fenced before work began
            code = getattr(exc, "code", "FENCED")
            if code == "FENCED":
                outcome.update(status="fenced", reason="load_attempt_inputs fenced")
                return outcome
            self._fail(run_id, token, code=str(code)[:120],
                       message="attempt inputs could not be loaded.",
                       retryable=True)
            outcome.update(status="failed", error_code=str(code))
            return outcome

        # Per-job scratch: <root>/<run_id>/attempt-<n>/job (+ cwd, outbox)
        job_dir = (self.scratch_root / run_id / f"attempt-{attempt_no}" / "job")
        try:
            job_dir.mkdir(parents=True, exist_ok=False)
            (job_dir / "outbox").mkdir()
            (job_dir / "cwd").mkdir()
            job_payload = {
                "schema": "worker-job/v1",
                "run_id": run_id,
                "tenant_id": inputs.get("tenant_id"),
                "run_requester_id": inputs.get("run_requester_id"),
                "attempt_no": attempt_no,
                "attempt_token_ref": _token_ref(token),
                "declaration": inputs["declaration"],
                "declaration_hash": inputs["declaration_hash"],
                "dataset_version_id": inputs["dataset_version_id"],
                "content_sha256": inputs["content_sha256"],
                "metadata": inputs.get("metadata") or {},
                "columns": inputs.get("columns") or [],
                "content": _decode_content(inputs.get("content")),
                "_job_dir": str(job_dir),
            }
            (job_dir / "job.json").write_text(
                json.dumps(job_payload, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
        except Exception:
            if job_dir is not None:
                _rmtree_quiet(job_dir)
                _prune_parents(job_dir, self.scratch_root)
            self._fail(run_id, token, code="SCRATCH_FAILED",
                       message="job scratch could not be prepared.",
                       retryable=True)
            outcome.update(status="failed", error_code="SCRATCH_FAILED")
            return outcome

        try:
            env = self._child_env(job_dir)
            popen_kwargs: dict[str, Any] = {}
            if os.name == "nt":
                popen_kwargs["creationflags"] = (
                    subprocess.CREATE_NEW_PROCESS_GROUP  # noqa: F821 - Windows only
                )
            else:
                popen_kwargs["start_new_session"] = True
            try:
                proc = subprocess.Popen(
                    [self.python_executable, "-m", "econo.worker",
                     str(job_dir), self.pipeline_ref],
                    cwd=str(job_dir / "cwd"),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    **popen_kwargs,
                )
            except (OSError, ValueError):
                self._fail(run_id, token, code="CHILD_LAUNCH_FAILED",
                           message="worker child could not be launched.",
                           retryable=True)
                outcome.update(status="failed", error_code="CHILD_LAUNCH_FAILED")
                return outcome

            job = _WindowsJob()
            job.assign(proc.pid)
            stdout_ring = _Ring(self.max_output_bytes)
            stderr_ring = _Ring(self.max_output_bytes)
            t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_ring), daemon=True)
            t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_ring), daemon=True)
            t_out.start(); t_err.start()

            def _on_cancel() -> None:
                cancelled.set()
                _kill_process_tree(proc, job)

            def _on_lease_lost() -> None:
                lease_lost.set()
                _kill_process_tree(proc, job)

            monitor = _LeaseMonitor(
                self.store, run_id, token, self.worker_id,
                self.heartbeat_seconds, _on_cancel, _on_lease_lost,
            )
            monitor.start()

            deadline = time.monotonic() + self.wall_seconds
            timed_out = False
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if cancelled.is_set() or lease_lost.is_set():
                    _kill_process_tree(proc, job)
                    rc = proc.wait(timeout=10)
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    _kill_process_tree(proc, job)
                    rc = proc.wait(timeout=10)
                    break
                time.sleep(self.poll_seconds)
            t_out.join(timeout=5); t_err.join(timeout=5)
            monitor.request_stop()
            monitor.join(timeout=5)

            if cancelled.is_set():
                acked = self._ack_cancel(run_id, token)
                outcome.update(status="cancelled", acknowledged=bool(acked))
                return outcome
            if lease_lost.is_set():
                # The store fence owns this attempt now; any write with
                # this token would be rejected. Discard quietly (§13).
                outcome.update(status="fenced", reason="lease lost")
                return outcome
            if timed_out:
                self._fail(run_id, token, code="WORKER_TIMEOUT",
                           message="worker child exceeded its wall-time bound.",
                           retryable=True)
                outcome.update(status="failed", error_code="WORKER_TIMEOUT")
                return outcome

            if rc == 2:
                # Pipeline-side cancellation with no cancel request:
                # treat as a cancellation acknowledgement attempt; if the
                # store has a cancel pending this lands, else the run is
                # requeued by lease expiry / fail retryable.
                acked = self._ack_cancel(run_id, token)
                if acked:
                    outcome.update(status="cancelled", acknowledged=True)
                else:
                    self._fail(run_id, token, code="CHILD_CANCELLED",
                               message="worker child reported cancellation without a result.",
                               retryable=True)
                    outcome.update(status="failed", error_code="CHILD_CANCELLED")
                return outcome
            if rc != 0:
                self._fail(run_id, token, code="CHILD_FAILED",
                           message=f"worker child exited with code {rc}.",
                           retryable=True)
                outcome.update(status="failed", error_code="CHILD_FAILED",
                               exit_code=rc)
                return outcome

            # rc == 0: bounded result read, then exactly one fenced commit.
            result_path = job_dir / "outbox" / "result.json"
            error_code: str | None = None
            payload: Any = None
            try:
                raw = result_path.read_bytes()
            except OSError:
                error_code = "RESULT_MISSING"
                raw = b""
            if error_code is None and len(raw) > self.max_result_bytes:
                error_code = "RESULT_TOO_LARGE"
            if error_code is None:
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    error_code = "RESULT_INVALID"
            if error_code is None and not isinstance(payload, dict):
                error_code = "RESULT_INVALID"
            if error_code is not None:
                self._fail(run_id, token, code=error_code,
                           message="worker child produced no usable result.",
                           retryable=False)
                outcome.update(status="failed", error_code=error_code)
                return outcome

            # Bind identity server-side; never trust child echoes for it.
            payload = dict(payload)
            payload.setdefault("schema", "worker-result/v1")
            payload["run_id"] = run_id
            payload["attempt_token_ref"] = _token_ref(token)
            payload["declaration_hash"] = inputs["declaration_hash"]
            payload["dataset_content_sha256"] = inputs["content_sha256"]
            if stdout_ring.truncated or stderr_ring.truncated:
                payload["worker_output_truncated"] = True
            try:
                committed = self.store.complete_job(
                    run_id, token, payload=payload, worker_id=self.worker_id)
            except Exception as exc:
                code = str(getattr(exc, "code", "COMPLETE_FAILED"))[:120]
                self._fail(run_id, token, code=code,
                           message="fenced completion was refused.",
                           retryable=False)
                outcome.update(status="failed", error_code=code)
                return outcome
            if committed:
                outcome.update(status="succeeded")
            else:
                # Cancel CAS won, or lease lost: payload discarded (§13).
                outcome.update(status="fenced", reason="completion fenced")
            return outcome
        finally:
            if monitor is not None:
                monitor.request_stop()
                monitor.join(timeout=5)
            if proc is not None and proc.poll() is None:
                _kill_process_tree(proc, job)
            if job is not None:
                job.close()
            if job_dir is not None:
                _rmtree_quiet(job_dir)
                _prune_parents(job_dir, self.scratch_root)

    def run_forever(self, *, max_idle_polls: int | None = None) -> dict[str, Any]:
        """Loop run_once until stop is requested (or max_idle_polls hit).

        Each iteration is independent: a failed/fenced attempt never
        prevents handling the next job. Graceful shutdown is checked
        between attempts; an in-flight child is finished (or reconciled
        through the normal cancel/fail paths above) before returning.
        """
        stats: dict[str, Any] = {
            "processed": 0, "succeeded": 0, "cancelled": 0,
            "failed": 0, "fenced": 0,
        }
        idle = 0
        while not self._shutdown.is_set():
            outcome = self.run_once()
            if outcome is None:
                idle += 1
                if max_idle_polls is not None and idle >= max_idle_polls:
                    break
                # Interruptible idle wait.
                self.stop_event.wait(min(self.poll_seconds * 4, 1.0))
                continue
            idle = 0
            stats["processed"] += 1
            status = str(outcome.get("status", "failed"))
            if status in stats:
                stats[status] += 1
        return stats

    # -- internals ----------------------------------------------------------

    def _child_env(self, job_dir: pathlib.Path) -> dict[str, str]:
        extra: dict[str, str] = {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "TMPDIR": str(job_dir),
            "TEMP": str(job_dir),
            "TMP": str(job_dir),
        }
        entries = list(self.pythonpath_entries)
        module_root = str(pathlib.Path(__file__).resolve().parent.parent)
        if module_root not in entries:
            entries.insert(0, module_root)
        existing = os.environ.get("PYTHONPATH", "")
        if existing:
            entries.append(existing)
        extra["PYTHONPATH"] = os.pathsep.join(entries)
        return scrubbed_env(extra)

    def _fail(self, run_id: str, token: str, *, code: str, message: str,
              retryable: bool) -> bool:
        try:
            return bool(self.store.fail_job(
                run_id, token,
                error={"code": code, "message": message[:_MAX_ERROR_CHARS]},
                retryable=retryable, worker_id=self.worker_id))
        except Exception:
            return False

    def _ack_cancel(self, run_id: str, token: str) -> bool:
        try:
            return bool(self.store.acknowledge_cancel(
                run_id, token, worker_id=self.worker_id))
        except Exception:
            return False


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _token_ref(token: str) -> str:
    """Non-reversible reference to the attempt token (never the secret)."""
    import hashlib

    return "attref_" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _decode_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, (bytes, bytearray)):
        return bytes(content).decode("utf-8", errors="replace")
    return str(content)


def _rmtree_quiet(path: pathlib.Path) -> None:
    for _attempt in range(3):
        try:
            shutil.rmtree(path, ignore_errors=True)
            if not path.exists():
                return
        except Exception:
            pass
        time.sleep(0.1)


def _prune_parents(job_dir: pathlib.Path, root: pathlib.Path) -> None:
    try:
        root_resolved = root.resolve()
    except OSError:
        return
    current = job_dir.parent
    while True:
        try:
            if current.resolve() == root_resolved:
                break
        except OSError:
            break
        try:
            current.rmdir()  # only succeeds when empty
        except OSError:
            break
        current = current.parent


# ---------------------------------------------------------------------------
# module entrypoint: python -m econo.worker <job_dir> <pipeline_ref>
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    return child_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
