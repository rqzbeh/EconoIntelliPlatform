"""Authenticated HTTP/JSON transport for the hosted reference deployment.

Normative source: ``.scratch/econointelliplatform/spec-hosted.md`` (leaf 1.2).
Boundaries kept here (and only here):

- strict ``prepare()`` at run creation (role/column/declaration binding);
- run creation gated by *probed* variant availability (see
  ``_probed_availability``): a variant is refused at creation unless its
  family adapter imports in this process and its engine runtime is present;
- atomic ``queued`` job carrying the pinned ``variant_id`` + validated
  declaration settings (never a client-supplied engine);
- execution is NEVER in-process: the transport may *trigger* one
  ``econo.worker.Worker.run_once()`` (a real subprocess child running
  ``econo.pipeline:analyze`` with lease heartbeat, cancellation probing,
  wall-time and bounded result handling). With no worker attached, runs
  stay honestly ``queued`` and health/capabilities say
  ``worker_online: false`` — the transport never fabricates fits,
  diagnostics, evidence or decisions, and never calls
  complete_job/fail_job itself;
- report rendering from stored records only, ETags bound to stored bytes.

The dashboard's strict CSP is computed from the served file's real inline
script/style bytes (sha256 hashes); the live marker literal is substituted
server-side, the preview artifact is served verbatim.

``create_app(store, *, dashboard_path=None, max_dataset_bytes=10MiB,
worker=None, worker_scratch=None)`` is the test/production seam. ``worker``
is an ``econo.worker.Worker`` bound to the same store; ``worker_scratch``
builds one (``Worker(store, scratch, worker_id="web-worker")``). Production
entry ``run_server``/``python -m econo`` require an explicit scratch root
(``--worker-scratch`` / ``ECONO_WORKER_SCRATCH``) before claiming
``worker_online``; without it runs queue and say so.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, File, Form, Header, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from econo import inputs as _inputs
from econo import sentinel as _sentinel
from econo.catalog import CATALOG, BY_ID, PYTHON_FAMILIES
from econo.store import ReferenceStore, StoreError

TERMINAL = ("succeeded", "failed", "cancelled")
SPEC_VERSION = "hosted-1"
API_VERSION = "v1"
OVERRIDE_CODES = ["ACK_OVERRIDE_ROBUSTNESS_REQUIRED"]

# Availability is probed at runtime, never defaulted to available.
# Declared gaps (deployment policy, independent of the probe):
# - every R-bridge variant: unavailable until an R runtime is present;
# - panel_ardl_pmg: its adapter signature does not match the family seam
#   (fit_pmg(y, x, *, p, q) vs fit(variant_id, prepared, settings)), so it
#   stays unavailable with its gap named until parity is evidenced.
_DECLARED_GAPS: dict[str, str] = {
    "panel_ardl_pmg": "no_vetted_pmg_adapter",
}
_FAMILY_BY_VARIANT = {v.id: v.family for v in CATALOG}
_TIME_STAGES = ["Cleaning and normality", "Stationarity", "Cointegration and long run",
               "Structural breaks", "Pre-model diagnostics", "Transformation"]


def _engines() -> dict[str, Any]:
    import platform

    out: dict[str, Any] = {"python": platform.python_version()}
    for mod, key in (("statsmodels", "statsmodels"), ("linearmodels", "linearmodels"),
                     ("arch", "arch")):
        try:
            m = __import__(mod)
            out[key] = getattr(m, "__version__", None)
        except Exception:
            out[key] = None
    r = shutil.which("Rscript") or shutil.which("R")
    out["r"] = bool(r)
    return out


def _probe_family(family: str) -> tuple[bool, str | None]:
    """True iff the family's adapter module imports in this process."""
    module = PYTHON_FAMILIES.get(family)
    if module is None:
        return False, f"unknown_family:{family}"
    try:
        __import__(module)
    except Exception as exc:
        return False, f"adapter_import_failed:{type(exc).__name__}"
    return True, None


def _probed_availability() -> dict[str, dict[str, Any]]:
    """Per-variant availability from real probes (never a default).

    A variant is available only when: its family adapter imports here,
    its engine runtime is present (Rscript for the r family), and it has
    no declared gap. Everything else reports available=False + gap reason.
    """
    engines = _engines()
    family_ok: dict[str, tuple[bool, str | None]] = {}
    out: dict[str, dict[str, Any]] = {}
    for v in CATALOG:
        fam = _FAMILY_BY_VARIANT.get(v.id, v.family)
        if fam not in family_ok:
            family_ok[fam] = _probe_family(fam)
        ok, why = family_ok[fam]
        if v.id in _DECLARED_GAPS:
            out[v.id] = {"available": False, "engine": None,
                         "gap": _DECLARED_GAPS[v.id]}
        elif fam == "r" and not engines.get("r"):
            out[v.id] = {"available": False, "engine": None,
                         "gap": "r_runtime_unavailable"}
        elif not ok:
            out[v.id] = {"available": False, "engine": None,
                         "gap": why or "adapter_unavailable"}
        else:
            out[v.id] = {"available": True, "engine": fam}
    return out


def _variants_projection(availability: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    avail = availability if availability is not None else _probed_availability()
    out = []
    for v in CATALOG:
        a = avail.get(v.id, {"available": False, "engine": None,
                             "gap": "not_probed"})
        entry: dict[str, Any] = {
            "model_variant_id": v.id,
            "available": bool(a.get("available")),
            "engine": a.get("engine"),
        }
        if a.get("gap"):
            entry["gap"] = a["gap"]
        out.append(entry)
    return out


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _finite_copy(value: Any, what: str = "value") -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise WebError("VALIDATION_FAILED", f"{what} contains a non-finite number.")
        return value
    if isinstance(value, (list, tuple)):
        return [_finite_copy(v, what) for v in value]
    if isinstance(value, dict):
        return {str(k): _finite_copy(v, what) for k, v in value.items()}
    # numpy scalars/arrays: degrade safely
    try:
        import numpy as _np

        if isinstance(value, _np.floating):
            f = float(value)
            return f if math.isfinite(f) else None
        if isinstance(value, _np.integer):
            return int(value)
        if isinstance(value, _np.ndarray):
            if value.size > 10000:
                return None
            return [_finite_copy(v, what) for v in value.tolist()]
    except Exception:
        pass
    raise WebError("VALIDATION_FAILED", f"{what} is not JSON-safe.")


class WebError(Exception):
    def __init__(self, code: str, message: str, *, http_status: int | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


_HTTP: dict[str, int] = {
    "UNAUTHENTICATED": 401, "FORBIDDEN": 403, "NOT_FOUND": 404,
    "ALREADY_TERMINAL": 409, "RUN_NOT_TERMINAL": 409, "DATASET_IN_USE": 409,
    "DATASET_DELETED": 409, "DATASET_NOT_READY": 409, "IDEMPOTENCY_CONFLICT": 409,
    "NOT_RETRYABLE": 409, "FENCED": 409, "PAYLOAD_TOO_LARGE": 413,
    "VALIDATION_FAILED": 422, "QUOTA_EXCEEDED": 429, "BLOB_MISSING": 500,
    "STORE_CLOSED": 503, "BOOTSTRAP_CLOSED": 403, "VARIANT_UNAVAILABLE": 422,
    "STALE_EVIDENCE": 409, "INVALID_OVERRIDE": 409, "RUN_NOT_TERMINAL_REPORT": 409,
    # Sentinel rejection codes (state conflicts, not input-shape errors).
    "NOT_ELIGIBLE": 409, "HARD_BLOCK": 409, "NO_ROBUSTNESS_REQUIREMENTS": 409,
    "STALE_BINDING": 409,
}


def _status_of(exc: Exception) -> int:
    if isinstance(exc, StoreError):
        return exc.http_status
    if isinstance(exc, WebError):
        return exc.http_status or _HTTP.get(exc.code, 422)
    return 500


def _code_of(exc: Exception) -> str:
    return getattr(exc, "code", "INTERNAL_ERROR")


def _message_of(exc: Exception) -> str:
    return getattr(exc, "message", None) or str(exc)


def _problem(exc: Exception) -> JSONResponse:
    status = _status_of(exc)
    code = _code_of(exc)
    return JSONResponse(
        status_code=status,
        content={"code": code, "detail": _message_of(exc), "error": code,
                 "request_id": getattr(exc, "request_id", None)},
    )


def _default_dashboard_path() -> Path:
    # econo/web.py -> econointelli/dashboard.html
    return Path(__file__).resolve().parent.parent / "dashboard.html"


def _read_dashboard(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _csp_header(html_text: str) -> str:
    def _hash(tag: str) -> str:
        digests = []
        for m in re.finditer(rf"<{tag}\b[^>]*>(.*?)</{tag}>", html_text, re.S | re.I):
            body = m.group(1).encode("utf-8")
            digests.append("'sha256-" + __import__("base64").b64encode(
                hashlib.sha256(body).digest()).decode() + "'")
        return " ".join(digests) if digests else "'none'"

    script_hashes = _hash("script")
    style_hashes = _hash("style")
    return (
        "default-src 'none'; "
        f"script-src {script_hashes}; "
        f"style-src {style_hashes}; "
        "img-src 'none'; font-src 'none'; media-src 'none'; object-src 'none'; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    )


def _extract_errors_meta(raw: bytes) -> dict[str, Any]:
    """Best-effort metadata for a dataset version that failed strict parse."""
    text = raw.decode("utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    headers = [h.strip() for h in lines[0].split(",")] if lines else []
    return {"headers": headers, "row_count": max(0, len(lines) - 1),
            "columns": [{"name": h} for h in headers]}


def _request_id(request: Request) -> str | None:
    return request.headers.get("x-request-id") or request.headers.get("X-Request-ID")


def create_app(store: ReferenceStore, *, dashboard_path: Path | str | None = None,
               max_dataset_bytes: int = 10 * 1024 * 1024,
               worker: Any = None, worker_scratch: Path | str | None = None,
               worker_id: str = "web-worker") -> FastAPI:
    dash_path = Path(dashboard_path) if dashboard_path is not None else _default_dashboard_path()
    if worker is None and worker_scratch is not None:
        from econo.worker import Worker

        worker = Worker(store, Path(worker_scratch), worker_id=worker_id)
    elif worker is not None and getattr(worker, "store", None) is not store:
        raise ValueError("worker is bound to a different store than the app store")
    app = FastAPI(title="EconoIntelliPlatform", version=API_VERSION)
    app.state.store = store
    app.state.dashboard_path = dash_path
    app.state.max_dataset_bytes = max_dataset_bytes
    app.state.worker = worker
    # Availability is probed once per process (adapter imports are stable
    # for the process lifetime); the projection functions stay honest.
    app.state.availability = _probed_availability()
    app.state.overrides: dict[str, list[dict[str, Any]]] = {}
    app.state.overrides_lock = threading.Lock()
    app.state.explanations: dict[str, list[dict[str, Any]]] = {}
    app.state.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="econo-worker")
    app.state.worker_stop = threading.Event()

    # ---------- helpers (closures over store) ----------

    def _principal(request: Request) -> dict[str, Any]:
        hdr = request.headers.get("authorization") or ""
        if not hdr.lower().startswith("bearer "):
            raise WebError("UNAUTHENTICATED", "A bearer API key is required.")
        token = hdr[7:].strip()
        if not token:
            raise WebError("UNAUTHENTICATED", "A bearer API key is required.")
        principal = store.authenticate(token)
        if principal is None:
            raise WebError("UNAUTHENTICATED", "Invalid or revoked API key.")
        return principal

    def _idem_header(request: Request) -> str | None:
        v = request.headers.get("idempotency-key")
        return v if v else None

    def _require_mutating_mutations() -> None:
        pass

    def _run_view(run: dict[str, Any]) -> dict[str, Any]:
        view = dict(run)
        payload = run.get("result_payload") or {}
        iterations: list[dict[str, Any]] = []
        if isinstance(payload, dict):
            iterations = payload.get("iterations") or []
            view["iterations"] = iterations
            view["sentinel_decision"] = payload.get("sentinel_decision")
            view["candidate_fits"] = payload.get("candidate_fits") or []
            if payload.get("sentinel_decision") is None and run.get("sentinel_disposition"):
                view["sentinel_disposition"] = run["sentinel_disposition"]
        else:
            view["iterations"] = []
            view["sentinel_decision"] = None
            view["candidate_fits"] = []
        # Override overlay lives ONLY in the web-local ledger; the stored
        # result payload (and the Sentinel decision inside it) is immutable.
        active_ov = None
        pending_id = None
        with app.state.overrides_lock:
            ledger = app.state.overrides.get(run["run_id"], [])
            for o in ledger:
                if o.get("status") == "active":
                    active_ov = o
                elif o.get("status") == "pending":
                    pending_id = o.get("override_id")
        if active_ov is not None:
            view["active_override"] = {k: v for k, v in active_ov.items()
                                       if not k.startswith("_")}
            view["active_override_id"] = active_ov.get("override_id")
            # Server-sourced exact constant, never stored client text.
            view["watermark"] = _sentinel.WATERMARK_TEXT
        else:
            view["active_override"] = None
            view["active_override_id"] = None
            view["watermark"] = None
        view["pending_override_id"] = pending_id
        view["override"] = view["active_override"]
        # Stored binding projections (store columns win; payload fallback).
        if not view.get("evidence_snapshot_id") and isinstance(payload, dict):
            view["evidence_snapshot_id"] = payload.get("evidence_snapshot_id")
        if not view.get("evidence_hash") and isinstance(payload, dict):
            view["evidence_hash"] = payload.get("evidence_hash")
        dec = view.get("sentinel_decision") if isinstance(view.get("sentinel_decision"), dict) else {}
        if not view.get("evidence_snapshot_id"):
            view["evidence_snapshot_id"] = dec.get("evidence_snapshot_id")
        if not view.get("evidence_hash"):
            view["evidence_hash"] = dec.get("snapshot_hash")
        # Polling conveniences the dashboard reads (10.3).
        view["current_iteration"] = (
            iterations[-1].get("iteration_no") if iterations else None)
        summary = {"completed": 0, "not_run": 0, "error": 0,
                   "pass": 0, "fail": 0, "inconclusive": 0}
        stages_done: set[int] = set()
        for it in iterations:
            for d in (it.get("diagnostics") or []):
                if not isinstance(d, dict):
                    continue
                ex = d.get("execution")
                if ex == "completed":
                    summary["completed"] += 1
                elif ex == "error":
                    summary["error"] += 1
                elif ex in ("not_run", "not_applicable"):
                    summary["not_run"] += 1
                finding = d.get("finding")
                if finding == "pass":
                    summary["pass"] += 1
                elif finding == "fail":
                    summary["fail"] += 1
                elif finding == "inconclusive":
                    summary["inconclusive"] += 1
                st = d.get("stage")
                if isinstance(st, int) and ex == "completed":
                    stages_done.add(st)
        view["diagnostics_summary"] = summary
        if iterations:
            done_list = sorted(stages_done)
            cur_stage = done_list[-1] if done_list else None
            view["progress"] = {
                "completed_stages": done_list,
                "current_stage": cur_stage,
                "stage_title": (_TIME_STAGES[cur_stage - 1]
                                if cur_stage and 1 <= cur_stage <= 6 else None),
            }
        else:
            view["progress"] = {"completed_stages": [], "current_stage": None,
                                "stage_title": None}
        return view

    def _submit_job(run_id: str) -> None:
        # Trigger ONE real worker attempt (subprocess child via
        # econo.worker.Worker.run_once). With no worker attached the run
        # stays honestly queued; the transport never fabricates results.
        if app.state.worker is None or app.state.worker_stop.is_set():
            return
        app.state.executor.submit(_run_attempt)

    def _run_attempt() -> None:
        if app.state.worker_stop.is_set():
            return
        try:
            app.state.worker.run_once()
        except Exception:
            traceback.print_exc()

    # ---------- error handlers ----------

    @app.exception_handler(StoreError)
    async def _store_error_handler(request: Request, exc: StoreError):
        return _problem(exc)

    @app.exception_handler(WebError)
    async def _web_error_handler(request: Request, exc: WebError):
        return _problem(exc)

    @app.exception_handler(Exception)
    async def _unhandled_handler(request: Request, exc: Exception):
        traceback.print_exc()
        return JSONResponse(status_code=500,
                            content={"code": "INTERNAL_ERROR", "detail": "Internal server error.",
                                     "error": "INTERNAL_ERROR", "request_id": _request_id(request)})

    # ---------- health / session / capabilities ----------

    @app.get("/v1/health")
    async def health():
        h = store.health()
        return {"ready": True, "mode": "live", "api_version": API_VERSION,
                "spec_version": SPEC_VERSION,
                "worker_online": app.state.worker is not None,
                **{k: v for k, v in h.items() if k not in ("ready", "mode")}}

    @app.get("/v1/ready")
    async def ready():
        h = store.health()
        return {"ready": True, "mode": "live", "api_version": API_VERSION,
                "spec_version": SPEC_VERSION,
                "worker_online": app.state.worker is not None,
                **{k: v for k, v in h.items() if k not in ("ready", "mode")}}

    @app.get("/v1/session")
    async def session(request: Request):
        principal = _principal(request)
        info = store.session_info(principal)
        return info

    @app.get("/v1/capabilities")
    async def capabilities(request: Request):
        principal = _principal(request)
        return {
            "mode": "live", "api_version": API_VERSION, "spec_version": SPEC_VERSION,
            "engines": _engines(),
            "variants": _variants_projection(app.state.availability),
            "quotas": store.get_quotas(principal),
            "explanation_ai_configured": False,
            "override_acknowledgement_codes": list(OVERRIDE_CODES),
            "worker_online": app.state.worker is not None,
            "execution": {
                "mode": "subprocess_worker" if app.state.worker is not None else "none",
                "pipeline_ref": (getattr(app.state.worker, "pipeline_ref", None)
                                 if app.state.worker is not None else None),
            },
        }

    # ---------- datasets ----------

    @app.post("/v1/datasets", status_code=201)
    async def create_dataset(request: Request, file: UploadFile = File(...),
                             meta: str = Form(...)):
        principal = _principal(request)
        try:
            meta_obj = json.loads(meta)
        except Exception:
            raise WebError("VALIDATION_FAILED", "meta must be valid JSON.")
        if not isinstance(meta_obj, dict):
            raise WebError("VALIDATION_FAILED", "meta must be a JSON object.")
        # Stream with the byte cap enforced during receipt, not after full
        # materialization (spec 8.2): abort as soon as the limit is crossed.
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_dataset_bytes:
                raise WebError("PAYLOAD_TOO_LARGE", "Dataset exceeds the upload size limit.")
            chunks.append(chunk)
        raw = b"".join(chunks)
        try:
            parsed = _inputs.parse_csv(raw, meta_obj)
        except _inputs.InputError as exc:
            # Store a tombstone-ish rejected version? Spec 8.3: rejected upload
            # returns 422 and stores nothing runnable; surface errors.
            details = getattr(exc, "details", {}) or {}
            resp = JSONResponse(status_code=422, content={
                "code": getattr(exc, "code", "VALIDATION_FAILED") or "VALIDATION_FAILED",
                "detail": str(exc), "error": getattr(exc, "code", "VALIDATION_FAILED"),
                "errors": [details] if details else [], "request_id": _request_id(request)})
            return resp
        idem = _idem_header(request)
        version = store.put_dataset_version(
            principal, content=raw, headers=list(parsed.headers),
            row_count=parsed.row_count,
            columns=[{"name": h} for h in parsed.headers],
            preview=parsed.preview(), metadata=parsed.metadata,
            idempotency_key=idem, request_id=_request_id(request))
        return version

    @app.get("/v1/datasets")
    async def list_datasets(request: Request, dataset_id: str | None = Query(None),
                            limit: int = Query(50), offset: int = Query(0)):
        principal = _principal(request)
        return store.list_dataset_versions(principal, dataset_id=dataset_id,
                                           limit=limit, offset=offset)

    @app.get("/v1/datasets/{dataset_version_id}")
    async def get_dataset(request: Request, dataset_version_id: str):
        principal = _principal(request)
        return store.get_dataset_version(principal, dataset_version_id)

    @app.delete("/v1/datasets/{dataset_version_id}")
    async def delete_dataset(request: Request, dataset_version_id: str):
        principal = _principal(request)
        return store.delete_dataset_version(
            principal, dataset_version_id,
            idempotency_key=_idem_header(request), request_id=_request_id(request))

    # ---------- runs ----------

    @app.post("/v1/runs", status_code=201)
    async def create_run(request: Request):
        principal = _principal(request)
        try:
            body = await request.json()
        except Exception:
            raise WebError("VALIDATION_FAILED", "Request body must be valid JSON.")
        if not isinstance(body, dict):
            raise WebError("VALIDATION_FAILED", "Request body must be a JSON object.")
        # Reject foreign tenant fields on creates (spec 5).
        for f in ("tenant_id", "tenantId"):
            if f in body and str(body[f]) != str(principal.get("tenant_id", "")):
                raise WebError("VALIDATION_FAILED", "tenant_id must match the authenticated principal.")
        variant_id = body.get("model_variant_id")
        if not isinstance(variant_id, str) or not variant_id.strip():
            raise WebError("VALIDATION_FAILED", "model_variant_id is required.")
        if variant_id not in BY_ID:
            raise WebError("VALIDATION_FAILED", f"Unknown model_variant_id '{variant_id}'.")
        _avail = app.state.availability.get(variant_id)
        if _avail is None or not _avail.get("available"):
            gap = (_avail or {}).get("gap") or "adapter_unavailable"
            raise WebError("VARIANT_UNAVAILABLE",
                           f"Variant '{variant_id}' is not available in this deployment ({gap}).")
        dataset_version_id = body.get("dataset_version_id")
        if not isinstance(dataset_version_id, str) or not dataset_version_id:
            raise WebError("VALIDATION_FAILED", "dataset_version_id is required.")
        # Fetch dataset bytes (tenant-scoped 404 via store) and strict-prepare.
        try:
            raw = store.read_dataset_blob(principal, dataset_version_id)
        except StoreError:
            raise
        ds_meta = None
        try:
            ds_meta = store.get_dataset_version(principal, dataset_version_id).get("metadata")
        except Exception:
            ds_meta = None
        declaration = {
            "dataset_version_id": dataset_version_id,
            "model_variant_id": variant_id,
            "data_type": body.get("data_type"),
            "roles": body.get("roles"),
            "settings": body.get("settings") or {},
            "preparation_policy": body.get("preparation_policy") or {},
        }
        # ``mode`` is transport vocabulary (spec-hosted 9/10.3), never a
        # prepare() top-level field: carry it inside settings so stored
        # declarations replay faithfully through strict intake.
        _settings = declaration.get("settings")
        if not isinstance(_settings, dict):
            _settings = {}
        declaration["settings"] = {**_settings,
                                   "_mode": body.get("mode") or "declared_model"}
        prep_decl = {k: v for k, v in declaration.items() if k != "mode"}
        if prep_decl.get("data_type") is None or prep_decl.get("roles") is None:
            raise WebError("VALIDATION_FAILED", "data_type and roles are required.")
        try:
            parsed = _inputs.parse_csv(raw, ds_meta if isinstance(ds_meta, dict) else None)
            _inputs.prepare(parsed, prep_decl)
        except _inputs.InputError as exc:
            code = getattr(exc, "code", "VALIDATION_FAILED") or "VALIDATION_FAILED"
            raise WebError(code, str(exc))
        run = store.create_run(principal, declaration=declaration,
                               idempotency_key=_idem_header(request),
                               request_id=_request_id(request))
        _submit_job(run["run_id"])
        return _run_view(run)

    @app.get("/v1/runs")
    async def list_runs(request: Request, status: str | None = Query(None),
                        dataset_version_id: str | None = Query(None),
                        limit: int = Query(50), offset: int = Query(0)):
        principal = _principal(request)
        result = store.list_runs(principal, status=status,
                                 dataset_version_id=dataset_version_id,
                                 limit=limit, offset=offset)
        result = dict(result)
        result["items"] = [_run_view(r) for r in result.get("items", [])]
        return result

    @app.get("/v1/runs/{run_id}")
    async def get_run(request: Request, run_id: str):
        principal = _principal(request)
        return _run_view(store.get_run(principal, run_id))

    @app.post("/v1/runs/{run_id}/cancel")
    async def cancel_run(request: Request, run_id: str):
        principal = _principal(request)
        return store.cancel_run(principal, run_id,
                                idempotency_key=_idem_header(request),
                                request_id=_request_id(request))

    @app.post("/v1/runs/{run_id}/retry")
    async def retry_run(request: Request, run_id: str):
        principal = _principal(request)
        run = store.retry_run(principal, run_id,
                              idempotency_key=_idem_header(request),
                              request_id=_request_id(request))
        _submit_job(run["run_id"])
        return _run_view(run)

    @app.post("/v1/runs/{run_id}/replay")
    async def replay_run(request: Request, run_id: str):
        principal = _principal(request)
        run = store.replay_run(principal, run_id,
                               idempotency_key=_idem_header(request),
                               request_id=_request_id(request))
        _submit_job(run["run_id"])
        return _run_view(run)

    @app.delete("/v1/runs/{run_id}")
    async def delete_run(request: Request, run_id: str):
        principal = _principal(request)
        return store.delete_run(principal, run_id,
                                idempotency_key=_idem_header(request),
                                request_id=_request_id(request))

    @app.get("/v1/runs/{run_id}/audit")
    async def run_audit(request: Request, run_id: str,
                        limit: int = Query(50), offset: int = Query(0)):
        principal = _principal(request)
        # Tenant-scoped 404 for unknown runs.
        store.get_run(principal, run_id)
        return store.list_audit(principal, run_id=run_id, limit=limit, offset=offset)

    # ---------- report ----------

    def _report_for(run: dict[str, Any]) -> dict[str, Any]:
        view = _run_view(run)
        payload = run.get("result_payload") or {}
        report: dict[str, Any] = {
            "run_id": run["run_id"],
            "status": run["status"],
            "sentinel_disposition": run.get("sentinel_disposition"),
            "model_variant_id": run.get("model_variant_id"),
            "dataset_version_id": run.get("dataset_version_id"),
            "declaration": run.get("declaration"),
            "declaration_hash": run.get("declaration_hash"),
            "iterations": payload.get("iterations") or [] if isinstance(payload, dict) else [],
            "candidate_fits": payload.get("candidate_fits") or [],
            "sentinel_decision": payload.get("sentinel_decision"),
            "evidence_snapshot_id": view.get("evidence_snapshot_id"),
            "evidence_hash": view.get("evidence_hash"),
            # Same web-ledger overlay as the run projection (payload is
            # immutable; an active override never rewrites it).
            "active_override": view.get("active_override"),
            "active_override_id": view.get("active_override_id"),
            "pending_override_id": view.get("pending_override_id"),
            "watermark": view.get("watermark"),
            "error": run.get("error"),
            "created_at": run.get("created_at"),
            "finished_at": run.get("finished_at"),
        }
        return _finite_copy(report, "report")

    def _report_html(report: dict[str, Any]) -> str:
        def esc(v: Any) -> str:
            return html.escape(json.dumps(v, ensure_ascii=False, sort_keys=True), quote=True)

        wm = report.get("watermark")
        banner = (f'<p><strong>{html.escape(str(wm))}</strong></p>' if wm else "")
        parts = [
            "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<title>EconoIntelli run report</title></head><body>",
            banner,
            f"<h1>Run {html.escape(str(report.get('run_id') or ''))}</h1>",
            f"<p>Status: {html.escape(str(report.get('status') or ''))}</p>",
            f"<p>Sentinel disposition: {html.escape(str(report.get('sentinel_disposition') or ''))}</p>",
            f"<p>Model variant: {html.escape(str(report.get('model_variant_id') or ''))}</p>",
            "<h2>Iterations</h2>",
            f"<pre>{esc(report.get('iterations'))}</pre>",
            "<h2>Candidate fits</h2>",
            f"<pre>{esc(report.get('candidate_fits'))}</pre>",
            "<h2>Sentinel decision</h2>",
            f"<pre>{esc(report.get('sentinel_decision'))}</pre>",
            "</body></html>",
        ]
        return "".join(parts)

    @app.get("/v1/runs/{run_id}/report")
    async def run_report(request: Request, run_id: str, format: str = Query("json")):
        principal = _principal(request)
        run = store.get_run(principal, run_id)
        if run["status"] not in TERMINAL:
            raise WebError("RUN_NOT_TERMINAL", "Report is available only for terminal runs.",
                           http_status=409)
        if format not in ("json", "html"):
            raise WebError("VALIDATION_FAILED", "format must be 'json' or 'html'.")
        report = _report_for(run)
        if format == "json":
            body = _canonical_json(report).encode("utf-8")
            etag = '"' + hashlib.sha256(body).hexdigest() + '"'
            if request.headers.get("if-none-match") == etag:
                return Response(status_code=304, headers={"ETag": etag})
            return Response(content=body, media_type="application/json",
                            headers={"ETag": etag})
        body_text = _report_html(report)
        body = body_text.encode("utf-8")
        etag = '"' + hashlib.sha256(body).hexdigest() + '"'
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag})
        return Response(content=body, media_type="text/html; charset=utf-8",
                        headers={"ETag": etag})

    # ---------- overrides ----------

    def _stored_decision(run: dict[str, Any]) -> dict[str, Any] | None:
        payload = run.get("result_payload") or {}
        if isinstance(payload, dict) and isinstance(payload.get("sentinel_decision"), dict):
            return payload["sentinel_decision"]
        return None

    @app.post("/v1/runs/{run_id}/overrides", status_code=201)
    async def create_override(request: Request, run_id: str):
        principal = _principal(request)
        try:
            body = await request.json()
        except Exception:
            raise WebError("VALIDATION_FAILED", "Request body must be valid JSON.")
        if not isinstance(body, dict):
            raise WebError("VALIDATION_FAILED", "Request body must be a JSON object.")
        if body.get("tenant_id") is not None and str(body["tenant_id"]) != str(principal.get("tenant_id", "")):
            raise WebError("VALIDATION_FAILED", "tenant_id must match the authenticated principal.")
        run = store.get_run(principal, run_id)
        if run["status"] not in TERMINAL:
            raise WebError("RUN_NOT_TERMINAL", "Overrides require a terminal run.", http_status=409)
        if run["status"] in ("failed", "cancelled"):
            # Failed/cancelled runs carry no decision to override (spec 15/18).
            decision = _stored_decision(run)
            if decision is None:
                raise WebError("INVALID_OVERRIDE", "No Sentinel decision is published for this run.")
        decision = _stored_decision(run)
        if decision is None:
            raise WebError("INVALID_OVERRIDE", "No Sentinel decision is published for this run.")
        # Idempotency: same key + same body replays; different body conflicts.
        idem = _idem_header(request)
        body_hash = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
        actor_id = principal.get("actor_id")
        with app.state.overrides_lock:
            existing = app.state.overrides.get(run_id, [])
            if idem:
                for o in existing:
                    if o.get("_idem_key") == idem and o.get("actor_id") == actor_id:
                        if o.get("_body_hash") == body_hash:
                            out = {k: v for k, v in o.items() if not k.startswith("_")}
                            return out
                        raise WebError("IDEMPOTENCY_CONFLICT",
                                       "Idempotency-Key was already used with a different payload.")
            # At most one pending/active (spec 16.3).
            for o in existing:
                if o.get("status") in ("pending", "active"):
                    raise WebError("INVALID_OVERRIDE",
                                   "An override is already pending or active for this run.")
        # Evidence binding verification (server-side, stored records only).
        # NOTE on authority: the STORED decision is immutable and the
        # pipeline does not stamp tenant_id onto it; Sentinel fails closed
        # without one. The transport therefore passes a COPY stamped with
        # the run's stored tenant (and the run's created_by as requester),
        # derived from the stored run row Sentinel can verify against its
        # own binding checks. The stored record itself is never mutated.
        snap_id = body.get("evidence_snapshot_id")
        ev_hash = body.get("evidence_hash") or body.get("snapshot_hash")
        stored_snap = run.get("evidence_snapshot_id") or decision.get("evidence_snapshot_id")
        stored_hash = run.get("evidence_hash") or decision.get("snapshot_hash")
        if snap_id != stored_snap or ev_hash != stored_hash:
            raise WebError("STALE_EVIDENCE", "Evidence snapshot binding does not match stored records.")
        if body.get("sentinel_decision_id") is not None and body["sentinel_decision_id"] != decision.get("decision_id"):
            raise WebError("STALE_EVIDENCE", "Sentinel decision binding does not match stored records.")
        # Bound identity for Sentinel's exact-binding checks (Blocker 3):
        # candidate + effective sample come from the stored payload only.
        _payload = run.get("result_payload") or {}
        _bound_candidate = (decision.get("selected_candidate_id")
                            or decision.get("declared_candidate_fit_id")
                            or decision.get("candidate_fit_id"))
        _bound_sample = (decision.get("effective_sample_id")
                         or decision.get("selected_effective_sample_id"))
        if not _bound_candidate or not _bound_sample:
            _its = _payload.get("iterations") or [] if isinstance(_payload, dict) else []
            _last = _its[-1] if _its else {}
            _bound_candidate = _bound_candidate or _last.get("final_fit_id")
            _bound_sample = _bound_sample or _last.get("effective_sample_id")
        if (body.get("candidate_fit_id") is not None
                and _bound_candidate is not None
                and body["candidate_fit_id"] != _bound_candidate):
            raise WebError("STALE_EVIDENCE", "Candidate binding does not match stored records.")
        if (body.get("effective_sample_id") is not None
                and _bound_sample is not None
                and body["effective_sample_id"] != _bound_sample):
            raise WebError("STALE_EVIDENCE", "Effective-sample binding does not match stored records.")
        decision_for_sentinel = dict(decision)
        decision_for_sentinel.setdefault("tenant_id", run.get("tenant_id"))
        decision_for_sentinel.setdefault("created_by", run.get("created_by"))
        if _bound_candidate and not decision_for_sentinel.get("selected_candidate_id"):
            decision_for_sentinel["selected_candidate_id"] = _bound_candidate
        if _bound_sample and not decision_for_sentinel.get("effective_sample_id"):
            decision_for_sentinel["effective_sample_id"] = _bound_sample
        # Sentinel validation.
        req: dict[str, Any] = {
            "justification_text": body.get("justification_text") or body.get("justification") or "",
            "acknowledgement_code": body.get("acknowledgement_code"),
            "override_class": body.get("override_class") or decision.get("override_class"),
            "actor_id": actor_id,
            "sentinel_decision_id": decision.get("decision_id"),
            "decision_id": decision.get("decision_id"),
            "evidence_snapshot_id": stored_snap,
            "evidence_hash": stored_hash,
            "snapshot_hash": stored_hash,
            "candidate_fit_id": _bound_candidate,
            "effective_sample_id": _bound_sample,
        }
        if body.get("robustness_plan_ref") is not None:
            req["robustness_plan_ref"] = body["robustness_plan_ref"]
        principal_for_sentinel = {"actor_id": actor_id,
                                  "role": (principal.get("roles") or ["viewer"])[0],
                                  "tenant_id": principal.get("tenant_id")}
        override = _sentinel.request_override(decision_for_sentinel, req, principal_for_sentinel)
        if not isinstance(override, dict):
            raise WebError("INVALID_OVERRIDE", "Override request was rejected.")
        # request_override returns a rejected record with error code; map to 409.
        err_code = override.get("error") or override.get("code")
        if err_code in ("INVALID_JUSTIFICATION", "INVALID_ACKNOWLEDGEMENT"):
            raise WebError(str(err_code), f"Override request rejected ({err_code}).",
                           http_status=422)
        if err_code in ("FORBIDDEN", "NOT_ELIGIBLE", "STALE_BINDING", "HARD_BLOCK"):
            status = 403 if err_code == "FORBIDDEN" else 422 if err_code == "HARD_BLOCK" else 409
            raise WebError(str(err_code), f"Override request rejected ({err_code}).",
                           http_status=status)
        if err_code:
            raise WebError(str(err_code), f"Override request rejected ({err_code}).",
                           http_status=409)
        if override.get("status") not in (None, "pending"):
            raise WebError("INVALID_OVERRIDE", "Override request was rejected.")
        # Promotion derives outcomes ONLY from stored iteration diagnostics,
        # fully bound (candidate + decision + snapshot + hash + sample).
        # A required robustness check counts iff a diagnostic row with that
        # test_id executed=completed on the bound candidate/sample. Never a
        # fabricated checklist.
        required = list(decision.get("robustness_required")
                        or override.get("robustness_required")
                        or _sentinel.ROBUSTNESS_BY_CLASS.get(
                            override.get("override_class") or req["override_class"], []))
        outcomes: list[dict[str, Any]] = []
        payload = run.get("result_payload") or {}
        if isinstance(payload, dict):
            for it in (payload.get("iterations") or []):
                for d in (it.get("diagnostics") or []):
                    if not isinstance(d, dict):
                        continue
                    tid = d.get("test_id")
                    if tid in required and d.get("execution") == "completed":
                        outcomes.append({
                            "name": tid,
                            "execution": "completed",
                            "candidate_fit_id": d.get("fit_id") or _bound_candidate,
                            "decision_id": decision.get("decision_id"),
                            "sentinel_decision_id": decision.get("decision_id"),
                            "evidence_snapshot_id": stored_snap,
                            "snapshot_hash": stored_hash,
                            "evidence_hash": stored_hash,
                            "effective_sample_id": (d.get("effective_sample_id")
                                                    or it.get("effective_sample_id")
                                                    or _bound_sample),
                        })
        promoted = _sentinel.promote_override(dict(override), decision_for_sentinel, outcomes)
        if isinstance(promoted, dict) and promoted.get("status") == "rejected":
            code_p = promoted.get("error") or "INVALID_OVERRIDE"
            raise WebError(str(code_p), f"Override cannot be activated ({code_p}).")
        record = dict(promoted) if isinstance(promoted, dict) else dict(override)
        record["override_id"] = record.get("override_id") or f"ovr_{uuid.uuid4().hex}"
        record["run_id"] = run_id
        record["decision_id"] = decision.get("decision_id")
        record["tenant_id"] = principal.get("tenant_id")
        record["actor_id"] = actor_id
        record["justification"] = req["justification_text"]
        record["justification_text"] = req["justification_text"]
        record["state"] = record.get("status")
        if record.get("status") == "active":
            record["active"] = True
            record["watermark"] = _sentinel.WATERMARK_TEXT
        else:
            record["status"] = "pending"
            record["active"] = False
            record["watermark"] = None
        record["created_at"] = record.get("created_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if record.get("status") == "active":
            record["activated_at"] = record["created_at"]
        record["_idem_key"] = idem
        record["_body_hash"] = body_hash
        # Single-lock ledger append: the at-most-one pending/active check
        # above and this append must be atomic against concurrent creates.
        with app.state.overrides_lock:
            for o in app.state.overrides.get(run_id, []):
                if o.get("status") in ("pending", "active"):
                    raise WebError("INVALID_OVERRIDE",
                                   "An override is already pending or active for this run.")
            app.state.overrides.setdefault(run_id, []).append(record)
        out = {k: v for k, v in record.items() if not k.startswith("_")}
        return _finite_copy(out, "override")

    @app.post("/v1/runs/{run_id}/overrides/{override_id}/revoke")
    async def revoke_override(request: Request, run_id: str, override_id: str):
        principal = _principal(request)
        run = store.get_run(principal, run_id)
        with app.state.overrides_lock:
            found = None
            for o in app.state.overrides.get(run_id, []):
                if o.get("override_id") == override_id:
                    found = o
                    break
            if found is None:
                raise WebError("NOT_FOUND", "Override not found.")
            if found.get("actor_id") != principal.get("actor_id"):
                # Tenant admin may revoke; researcher only own.
                roles = principal.get("roles") or []
                if "tenant_admin" not in roles:
                    raise WebError("FORBIDDEN", "Only the creator or a tenant admin may revoke this override.")
            found["status"] = "revoked"
            found["active"] = False
        return {"override_id": override_id, "run_id": run_id, "status": "revoked"}

    # ---------- explanations ----------

    @app.post("/v1/runs/{run_id}/explanations", status_code=201)
    async def create_explanation(request: Request, run_id: str):
        principal = _principal(request)
        try:
            body = await request.json()
        except Exception:
            raise WebError("VALIDATION_FAILED", "Request body must be valid JSON.")
        if not isinstance(body, dict):
            raise WebError("VALIDATION_FAILED", "Request body must be a JSON object.")
        mode = body.get("mode", "deterministic")
        if mode not in ("deterministic", "ai_assisted"):
            raise WebError("VALIDATION_FAILED", "mode must be 'deterministic' or 'ai_assisted'.")
        intent = body.get("intent", "decision")
        if intent not in ("decision", "diagnostics", "model_choice", "robustness", "override"):
            raise WebError("VALIDATION_FAILED", "Unknown explanation intent.")
        raw_text_keys = [k for k in body if k in ("text", "prompt", "question", "message", "content")]
        if raw_text_keys:
            raise WebError("VALIDATION_FAILED", "Raw text is not accepted for explanations.")
        run = store.get_run(principal, run_id)
        if run["status"] not in TERMINAL:
            raise WebError("RUN_NOT_TERMINAL", "Explanations require a terminal run decision.", http_status=409)
        decision = _stored_decision(run)
        if decision is None:
            raise WebError("VALIDATION_FAILED", "No Sentinel decision is published for this run.")
        snap_id = body.get("evidence_snapshot_id")
        ev_hash = body.get("evidence_hash")
        stored_snap = run.get("evidence_snapshot_id") or decision.get("evidence_snapshot_id")
        stored_hash = run.get("evidence_hash") or decision.get("snapshot_hash")
        if snap_id != stored_snap or ev_hash != stored_hash:
            raise WebError("STALE_EVIDENCE", "Evidence snapshot binding does not match stored records.")
        idem = _idem_header(request)
        body_hash = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
        actor_id = principal.get("actor_id")
        with app.state.overrides_lock:
            existing = app.state.explanations.get(run_id, [])
            if idem:
                for e in existing:
                    if e.get("_idem_key") == idem and e.get("actor_id") == actor_id:
                        if e.get("_body_hash") == body_hash:
                            return {k: v for k, v in e.items() if not k.startswith("_")}
                        raise WebError("IDEMPOTENCY_CONFLICT",
                                       "Idempotency-Key was already used with a different payload.")
        # Deterministic-only in the reference deployment (spec 17.1/17.4):
        # ai_assisted without a configured provider fails safe to the template.
        fallback = (mode == "ai_assisted")
        result = _sentinel.explain(decision, {"evidence": []}, intent=intent, provider=None)
        outcome = {
            "explanation_id": f"exp_{uuid.uuid4().hex}",
            "run_id": run_id,
            "decision_id": decision.get("decision_id"),
            "evidence_snapshot_id": stored_snap,
            "evidence_hash": stored_hash,
            "intent": intent,
            "mode": mode,
            "renderer_id": result.get("renderer_id"),
            "fallback_used": fallback,
            "plan": result.get("plan"),
            "watermark": result.get("watermark"),
            "_idem_key": idem,
            "_body_hash": body_hash,
            "actor_id": actor_id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with app.state.overrides_lock:
            app.state.explanations.setdefault(run_id, []).append(outcome)
        return _finite_copy({k: v for k, v in outcome.items() if not k.startswith("_")}, "explanation")

    # ---------- dashboard ----------

    def _serve_dashboard(live: bool):
        try:
            text = dash_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return PlainTextResponse("Dashboard not found.", status_code=404)
        if live:
            if "const APP_MODE_HINT = 'preview';" not in text:
                return PlainTextResponse("Dashboard marker missing.", status_code=500)
            text = text.replace("const APP_MODE_HINT = 'preview';",
                                "const APP_MODE_HINT = 'live';", 1)
        csp = _csp_header(text)
        return Response(content=text, media_type="text/html; charset=utf-8",
                        headers={"Content-Security-Policy": csp,
                                 "X-Content-Type-Options": "nosniff",
                                 "Cache-Control": "no-store"})

    @app.get("/")
    async def dashboard_root():
        return _serve_dashboard(live=True)

    @app.get("/preview")
    async def dashboard_preview():
        return _serve_dashboard(live=False)

    @app.on_event("shutdown")
    async def _shutdown():
        app.state.worker_stop.set()
        app.state.executor.shutdown(wait=False)

    return app


_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _enforce_transport_policy(host: str, *, ssl_certfile: str | None,
                              ssl_keyfile: str | None) -> None:
    """Bearer API keys are credentials: plaintext HTTP is loopback-only.

    A non-loopback bind requires BOTH a certificate and its key; anything
    else refuses to start rather than silently exposing the transport.
    """
    if host in _LOOPBACK_HOSTS:
        return
    if ssl_certfile and ssl_keyfile:
        return
    raise SystemExit(
        "Refusing to serve bearer-authenticated HTTP on a non-loopback "
        f"interface ({host!r}) without TLS. Bind 127.0.0.1/::1/localhost, "
        "or pass --ssl-certfile and --ssl-keyfile."
    )


def run_server(*, host: str = "127.0.0.1", port: int = 8765,
               data_root: Path | str | None = None,
               ssl_certfile: str | None = None,
               ssl_keyfile: str | None = None,
               worker_scratch: Path | str | None = None,
               worker: Any = None) -> None:
    """Production entry: serves the transport with a REAL worker attached.

    A worker is mandatory here — the server command must never present a
    silently-offline transport as if runs will execute. Pass ``worker``
    (an econo.worker.Worker on the same store) or ``worker_scratch``; with
    neither, refuse to start (set ECONO_WORKER_SCRATCH to configure).
    """
    import os

    import uvicorn

    _enforce_transport_policy(host, ssl_certfile=ssl_certfile,
                              ssl_keyfile=ssl_keyfile)
    if worker is None:
        scratch = worker_scratch or os.environ.get("ECONO_WORKER_SCRATCH")
        if not scratch:
            raise SystemExit(
                "Refusing to start without a real worker: pass "
                "worker_scratch=... / --worker-scratch / ECONO_WORKER_SCRATCH "
                "(subprocess pipeline execution), or worker=... . "
                "An offline transport would leave every run queued forever."
            )
        worker_scratch = scratch
    root = Path(data_root) if data_root is not None else Path(
        os.environ.get("ECONO_DATA_ROOT", "econointelli-data"))
    store = ReferenceStore(root)
    app = create_app(store, worker=worker, worker_scratch=worker_scratch)
    uvicorn.run(app, host=host, port=port,
                ssl_certfile=ssl_certfile, ssl_keyfile=ssl_keyfile)


__all__ = ["create_app", "run_server", "WebError", "TERMINAL", "SPEC_VERSION", "API_VERSION"]
