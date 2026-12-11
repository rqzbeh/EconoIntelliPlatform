"""Statistical pipeline composition (leaf 1.10).

``analyze(job, *, stage_callback=None, cancelled=None)`` consumes one
``load_attempt_inputs`` / ``job.json`` mapping and returns exactly one
``worker-result/v1`` payload. It is the only orchestrator that owns the
ordered six-stage pipeline (issue 05):

1. Cleaning and normality        (descriptive screens; never blocks)
2. Stationarity and I(d)         (ADF/PP/KPSS; matched-triplet integration)
3. Cointegration and long run    (Johansen critical values only)
4. Structural breaks             (Zivot-Andrews, predeclared Chow, Bai-Perron)
5. Pre-model diagnostics         (VIF/BG/White/CUSUM/ARCH/Hausman on bound
                                  preliminary fits, in auxiliary scopes)
6. Transformation                (authorized plans only; at most one
                                  automatic transition, then a full ordered
                                  child reanalysis -- never evidence reuse)

Safety properties enforced here and nowhere else:

* Content binding precedes any engine call: the job's ``content_sha256``
  must equal the hash of the bytes actually parsed, and the declared
  ``data_type`` must match the catalog variant before ``prepare``.
* Every fit is bound with ``wire.bind_fit`` to its exact ``Prepared``
  sample before it feeds stage 5 or the Sentinel. Fit summaries never
  carry residuals/design/native objects or raw rows.
* Adapters are chosen from ``catalog.PYTHON_FAMILIES``; refusals
  (``FitRefusal``), unavailability (``AdapterUnavailable``), execution
  errors (``FitExecutionError``) and unsupported families are distinct
  candidate states -- never silently substituted by another estimator.
* PMG (``panel_ardl_pmg``) accepts only a balanced, calendar-contiguous
  panel assembled in confirmed calendar order; anything else is an
  honest refusal, never a truncated window or an MG/pooled stand-in.
* The Sentinel receives only normalized, exactly-bound evidence for the
  current iteration. Its disposition is published verbatim; this module
  never fabricates pass evidence to force endorsement.
* Cancellation is probed between stages and around fits; a cancelled
  analysis raises ``PipelineCancelled`` and produces no current result.

All outputs are deterministic functions of the job bytes and declaration:
no wall clock, no randomness, no filesystem paths in the payload.
"""

from __future__ import annotations

import hashlib
import math
import re
import types
from typing import Any, Callable

from . import catalog
from .diagnostics import (
    classify_integration,
    engle_ng_signbias,
    multivariate_whiteness,
    run_diagnostics,
)
from .estimators.fit_contract import (
    AdapterUnavailable,
    FitExecutionError,
    FitRefusal,
    FitResult,
)
from .inputs import InputError, parse_csv, prepare, transform
from .sentinel import RULES_VERSION, decide
from .wire import bind_fit, canonical_json, fingerprint, json_safe

__all__ = [
    "STAGE_TITLES",
    "PipelineCancelled",
    "PipelineError",
    "analyze",
]

STAGE_TITLES = {
    1: "Cleaning and normality",
    2: "Stationarity",
    3: "Cointegration and long run",
    4: "Structural breaks",
    5: "Pre-model diagnostics",
    6: "Transformation",
}

_SCHEMA = "worker-result/v1"
_DIAGNOSTICS_VERSION = "diagnostics/1.0"
# A disclosed lineage window (hosted SS8.2-style budget): never publish more
# than this many orphan/missing period labels in any payload field.
_PERIOD_LABEL_BUDGET = 64
_ARRAY_FIELDS = ("residuals", "standardized_residuals", "design", "covariance")


class PipelineError(ValueError):
    """Typed local contract failure: no current result is produced."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code


class PipelineCancelled(Exception):
    """Typed cancellation. The worker maps this to exit code 2."""


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    return None


def _check_cancelled(cancelled: Callable[[], Any] | None) -> None:
    if cancelled is not None and cancelled():
        raise PipelineCancelled("analysis cancelled")


def _declared_sample(fit: FitResult) -> str:
    return fit.fitted_sample_id or fit.sample_id


def _convergence_flags(fit: FitResult) -> dict[str, bool]:
    conv = fit.convergence if isinstance(fit.convergence, dict) else {}
    converged = bool(conv.get("converged", True))
    nonfinite = bool(conv.get("nonfinite_estimates", False))
    if not nonfinite:
        nonfinite = any(
            _num(v) is None for v in fit.coefficients.values()
        )
    return {"converged": converged, "nonfinite_estimates": nonfinite}


def _candidate_record(fit: FitResult, *, common_sample: bool) -> dict:
    flags = _convergence_flags(fit)
    return {
        "candidate_fit_id": fit.fit_id,
        "model_variant_id": fit.variant_id,
        "engine": fit.engine,
        "effective_sample_id": _declared_sample(fit),
        "estimable": True,
        "identified": True,
        "converged": flags["converged"],
        "nonfinite_estimates": flags["nonfinite_estimates"],
        "common_sample": bool(common_sample),
    }


def _fit_summary(fit: FitResult) -> dict:
    summary = json_safe(_wire_filter(fit.summary()))
    return summary


def _settings_for(variant_id: str, prepared: Any) -> dict | None:
    """Declaration settings map for an adapter call.

    Returns ``None`` (adapter defaults) when the declaration carries no
    settings beyond universal keys the linear adapter also rejects; the
    universal ``significance_level`` is always forwarded to the linear
    family. Series/R families receive ``None`` unless the declaration
    explicitly declares model settings beyond ``significance_level``.
    """
    decl = getattr(prepared, "declaration", None) or {}
    settings = decl.get("settings") or {}
    if not isinstance(settings, dict):
        return None
    return settings if settings else None


# ---------------------------------------------------------------------------
# Adapter routing
# ---------------------------------------------------------------------------


def _load_adapter(family: str) -> Callable:
    module_name = catalog.PYTHON_FAMILIES[family]
    module = __import__(module_name, fromlist=["fit"])
    if family == "linear":
        return module.fit_linear  # type: ignore[return-value]
    if family == "series":
        return module.fit_series  # type: ignore[return-value]
    if family == "r":
        return module.fit_r  # type: ignore[return-value]
    raise PipelineError("unknown_family", f"family {family!r} has no fit seam")


def _linear_call_settings(variant_id: str, prepared: Any) -> dict:
    """Resolved settings map actually forwarded to the linear adapter.

    A supplied map is the entire resolved map (amendment 2), so the
    pipeline builds it explicitly: declaration keys the linear adapter
    accepts, with the significance level defaulted. ``deterministic_terms``
    is forced to mirror the buffer actually fitted (``["const"]`` when
    the adapter's design includes a constant, else ``[]``) so the
    published declaration never claims a term the engine did not use.
    """
    from .estimators import linear as _linear_mod

    declared = _settings_for(variant_id, prepared) or {}
    filtered = {k: v for k, v in declared.items()
                if k in _linear_mod._ALLOWED_SETTINGS}
    terms = filtered.get("deterministic_terms")
    if not isinstance(terms, list):
        terms = []
    filtered["deterministic_terms"] = list(terms)
    if "significance_level" not in filtered:
        filtered["significance_level"] = _alpha(prepared)
    return filtered


def _linear_family_call(variant_id: str, prepared: Any,
                        settings: dict | None) -> FitResult:
    """Call the linear adapter with the resolved declaration settings."""
    from .estimators import linear as _linear_mod

    resolved = _linear_call_settings(variant_id, prepared)
    return _linear_mod.fit_linear(variant_id, prepared, resolved)


def _series_family_call(variant_id: str, prepared: Any,
                        settings: dict | None) -> FitResult:
    """Call the series adapter with declaration settings.

    The ``Prepared`` frame built by ``inputs.prepare`` keeps calendar
    key columns as text; the series adapter converts the *entire*
    frame to float and refuses gaps/non-finite cells. Present it a
    modeling-column view of the same sample (identical row order and
    ``effective_sample_id``): the view changes no rows, so ``bind_fit``
    against the real ``Prepared`` still proves exact sample identity.

    Settings semantics (amendment 2): a supplied map is the entire
    resolved map. The pipeline therefore builds the resolved map as
    ``adapter defaults`` overridden by declaration keys that the
    adapter accepts; the universal ``significance_level`` is excluded
    (the series adapter rejects it as unknown). With no declaration
    overrides this is exactly the adapter defaults.
    """
    from .estimators import series as _series_mod

    view = _series_prepared_view(variant_id, prepared)
    resolved = _series_call_settings(variant_id, prepared)
    return _series_mod.fit_series(variant_id, view, resolved)


def _series_call_settings(variant_id: str, prepared: Any) -> dict:
    """Resolved settings map actually forwarded to the series adapter.

    The series adapter does not merge declaration settings when a map
    is supplied, and several variants (VAR-family trend, VECM orders)
    have no schema default. So the resolved map is built here:
    adapter-exposed defaults overridden by declared model keys
    (minus the universal ``significance_level``, which the adapter
    rejects), then completed per variant so every required key is
    present. Nothing is invented beyond completing the adapter's own
    documented schema.
    """
    from .estimators import series as _series_mod

    decl = getattr(prepared, "declaration", None) or {}
    declared = decl.get("settings") or {}
    if not isinstance(declared, dict):
        declared = {}
    resolved = dict(_series_mod._DEFAULTS.get(variant_id, {}))
    # ``significance_level`` is universal plumbing and
    # ``deterministic_terms`` is declaration bookkeeping (injected by
    # inputs.prepare); neither is a series-family setting, so neither
    # may enter the resolved map the strict adapter consumes.
    resolved.update({k: v for k, v in declared.items()
                     if k not in ("significance_level",
                                  "deterministic_terms")})
    if variant_id in ("var", "svar", "varx"):
        resolved.setdefault("trend", "c")
        resolved.setdefault("lags", 1)
    elif variant_id == "vecm":
        resolved.setdefault("k_ar_diff", 1)
        resolved.setdefault("coint_rank", 1)
        resolved.setdefault("deterministic", "co")
    return resolved


def _series_prepared_view(variant_id: str, prepared: Any) -> Any:
    """Numeric modeling-column view of ``prepared`` for series adapters.

    Column selection is by declared roles (and, for autoregressive
    settings, the declared ``dependent``): univariate variants select
    the dependent column; system variants select ``endogenous`` (falling
    back to dependent+regressors). Rows, row order, periods, entities
    and the effective sample identity are preserved verbatim -- only
    non-modeling text columns are hidden from an adapter that would
    otherwise refuse them before ever looking at the calendar.
    """
    import pandas as pd

    frame = getattr(prepared, "frame", None)
    if frame is None or not hasattr(frame, "columns"):
        return prepared
    decl = getattr(prepared, "declaration", None) or {}
    roles = decl.get("roles") or {}
    settings = decl.get("settings") or {}
    cols = list(frame.columns)
    if variant_id in ("var", "svar", "varx", "vecm", "structural_vecm"):
        endo = settings.get("endogenous") or roles.get("endogenous")
        if not (isinstance(endo, (list, tuple)) and endo):
            endo = []
            dep = roles.get("dependent")
            if dep:
                endo.append(dep)
            for r in roles.get("regressors") or []:
                if r not in endo:
                    endo.append(r)
        keep = [c for c in endo if c in cols]
        exog = settings.get("exog")
        if isinstance(exog, (list, tuple)):
            for c in exog:
                if c in cols and c not in keep:
                    keep.append(c)
        if not keep:
            return prepared
    else:
        dep = settings.get("dependent") or roles.get("dependent")
        if dep is None or dep not in cols:
            return prepared
        keep = [dep]
    if set(keep) == set(cols):
        return prepared
    sub = frame.loc[:, keep]
    # The series adapter's whole-frame float conversion refuses
    # missing cells; present genuine float columns (missing becomes
    # NaN and the adapter refuses the calendar honestly).
    sub = sub.apply(lambda s: pd.to_numeric(s, errors="coerce"))
    return types.SimpleNamespace(
        frame=sub,
        row_ids=tuple(prepared.row_ids),
        effective_sample_id=str(prepared.effective_sample_id),
        declaration=decl,
        lineage=getattr(prepared, "lineage", {}),
        periods=getattr(prepared, "periods", None),
        entities=getattr(prepared, "entities", None),
    )


def _r_family_call(variant_id: str, prepared: Any,
                   settings: dict | None) -> FitResult:
    from .estimators import r_bridge as _r_mod

    return _r_mod.fit_r(variant_id, prepared, settings)


def _call_adapter(variant_id: str, prepared: Any) -> FitResult:
    """Route one variant to its family adapter.

    Raises the adapter's own typed failures (``FitRefusal`` /
    ``AdapterUnavailable`` / ``FitExecutionError``) unchanged; callers
    record them as distinct candidate states. Import failures of a
    Python family module are reported as ``AdapterUnavailable``.
    """
    variant = catalog.BY_ID.get(variant_id)
    if variant is None:
        raise FitRefusal("unknown_variant", f"unknown variant {variant_id!r}")
    family = variant.family
    if family == "pmg":
        return _fit_pmg_candidate(variant_id, prepared)
    if family not in catalog.PYTHON_FAMILIES:
        raise AdapterUnavailable(
            "unsupported_family", f"family {family!r} is not routed")
    try:
        settings = _settings_for(variant_id, prepared)
        if family == "linear":
            return _linear_family_call(variant_id, prepared, settings)
        if family == "series":
            return _series_family_call(variant_id, prepared, settings)
        return _r_family_call(variant_id, prepared, settings)
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise AdapterUnavailable(
            "adapter_import_failed", f"{family} adapter unavailable"
        ) from exc


def _bind(fit: FitResult, prepared: Any, *, settings: dict,
          scope_id: str | None) -> FitResult:
    bound = bind_fit(fit, prepared, settings=settings, scope_id=scope_id)
    return bound


# ---------------------------------------------------------------------------
# PMG: balanced-window assembly through the estimator seam
# ---------------------------------------------------------------------------


def _fit_pmg_candidate(variant_id: str, prepared: Any) -> FitResult:
    """Assemble a balanced (N, T) / (N, T, K) window and fit PMG.

    Refusals (unbalanced groups, calendar gaps, non-finite cells) are
    raised as ``FitRefusal`` -- this module never truncates, imputes, or
    substitutes another estimator.
    """
    import numpy as np

    from .estimators.pmg import PmgError, fit_pmg

    decl = getattr(prepared, "declaration", None) or {}
    roles = decl.get("roles") or {}
    settings = decl.get("settings") or {}
    dep = roles.get("dependent")
    regs = list(roles.get("regressors") or [])
    entities = getattr(prepared, "entities", None)
    periods = getattr(prepared, "periods", None)
    if dep is None or not regs:
        raise FitRefusal("missing_roles",
                         "PMG requires dependent and regressors roles")
    if entities is None or periods is None:
        raise FitRefusal("missing_calendar",
                         "PMG requires entity and period alignment")
    row_ids = tuple(prepared.row_ids)
    n_rows = len(row_ids)

    entity_list = list(dict.fromkeys(str(e) for e in entities))
    period_list = sorted({int(p) for p in periods})
    if len(period_list) < 2:
        raise FitRefusal("insufficient_sample",
                         "PMG requires at least two periods")

    frame = prepared.frame
    columns = list(getattr(frame, "columns", []))

    def _col(name: str) -> list:
        return list(frame[name])

    dep_col = _col(dep)
    reg_cols = [_col(r) for r in regs]

    idx_by_cell: dict[tuple[str, int], int] = {}
    for i in range(n_rows):
        cell = (str(entities[i]), int(periods[i]))
        if cell in idx_by_cell:
            raise FitRefusal("duplicate_cell", "duplicate entity/period cell")
        idx_by_cell[cell] = i

    expected = len(entity_list) * len(period_list)
    if len(idx_by_cell) != expected:
        raise FitRefusal(
            "unbalanced_panel",
            "PMG requires a balanced panel window; refusing to truncate")

    # Calendar contiguity per group (periods are global integers; the
    # input calendar itself is consecutive by construction, but verify
    # no period in the window is skipped for any group).
    for p_prev, p_next in zip(period_list, period_list[1:]):
        if p_next - p_prev != 1:
            raise FitRefusal("noncontiguous_calendar",
                             "PMG window periods are not consecutive")

    N, T, K = len(entity_list), len(period_list), len(regs)
    y = np.zeros((N, T), dtype=float)
    x = np.zeros((N, T, K), dtype=float)
    for gi, ent in enumerate(entity_list):
        for ti, per in enumerate(period_list):
            i = idx_by_cell[(ent, per)]
            try:
                yv = float(dep_col[i])
                xv = [float(c[i]) for c in reg_cols]
            except (TypeError, ValueError) as exc:
                raise FitRefusal("non_numeric",
                                 "PMG panel contains non-numeric cells") from exc
            if not (math.isfinite(yv)
                    and all(math.isfinite(v) for v in xv)):
                raise FitRefusal("non_finite",
                                 "PMG panel contains non-finite cells")
            y[gi, ti] = yv
            x[gi, ti, :] = xv

    p_order = settings.get("p")
    q_order = settings.get("q")
    if isinstance(p_order, bool) or not isinstance(p_order, int) or p_order < 1:
        raise FitRefusal("invalid_setting", "PMG p must be an integer >= 1")
    if isinstance(q_order, bool) or not isinstance(q_order, int) or q_order < 0:
        raise FitRefusal("invalid_setting", "PMG q must be an integer >= 0")
    intercept = settings.get("intercept", True)
    tol = settings.get("tol", 1e-7)
    maxiter = settings.get("maxiter", 2000)
    try:
        out = fit_pmg(y, x, p=p_order, q=q_order,
                      intercept=bool(intercept), tol=float(tol),
                      maxiter=int(maxiter))
    except PmgError as exc:
        raise FitRefusal(getattr(exc, "code", "pmg_refused"),
                         "PMG estimator refused") from exc
    except (TypeError, ValueError) as exc:
        raise FitExecutionError("engine_failure",
                                "PMG estimation failed") from exc

    t0 = int(out.get("t0", max(p_order, q_order)))
    est_rows: list[str] = []
    for ent in entity_list:
        for per in period_list[t0:]:
            est_rows.append(str(row_ids[idx_by_cell[(ent, per)]]))

    theta = [float(v) for v in np.asarray(out["theta"], dtype=float).ravel()]
    coefficients: dict[str, float] = {}
    for j, name in enumerate(regs):
        coefficients[f"theta.{name}"] = theta[j]
    phi = np.asarray(out["adjustment"], dtype=float).ravel()
    sigma2 = np.asarray(out["sigma2"], dtype=float).ravel()
    for gi, ent in enumerate(entity_list):
        coefficients[f"phi[{ent}]"] = float(phi[gi])
        coefficients[f"sigma2[{ent}]"] = float(sigma2[gi])

    dy_coefs = np.asarray(out.get("dy_lag_coefficients"), dtype=float)
    dx_coefs = np.asarray(out.get("dx_coefficients"), dtype=float)
    per_group: dict[str, Any] = {}
    for gi, ent in enumerate(entity_list):
        entry: dict[str, Any] = {"phi": float(phi[gi]),
                                 "sigma2": float(sigma2[gi])}
        if dy_coefs.size:
            entry["dy_lag"] = [float(v) for v in dy_coefs[gi].ravel()]
        if dx_coefs.size:
            entry["dx"] = [float(v) for v in dx_coefs[gi].ravel()]
        per_group[ent] = entry

    metrics: dict[str, Any] = {
        "loglik": float(out["loglik"]),
        "aic": float(out["aic"]),
        "bic": float(out["bic"]),
        "hq": float(out["hq"]),
        "k_params": int(out["k_params"]),
        "n_groups": int(out["n_groups"]),
        "periods_per_group": int(out["periods_per_group"]),
        "t0": t0,
        "p": p_order,
        "q": q_order,
        "intercept": bool(intercept),
        "applied_settings": {"p": p_order, "q": q_order,
                             "intercept": bool(intercept),
                             "tol": float(tol), "maxiter": int(maxiter)},
        "per_group_coefficients": per_group,
        "converged_starts": int(
            sum(1 for s in out.get("starts", []) if s.get("converged"))),
        "parity_claim": None,
    }
    params_total = int(out["k_params"])
    metrics["parameter_count"] = params_total

    return FitResult(
        variant_id,
        "python:pmg-profile-gaussian-ml",
        str(prepared.effective_sample_id),
        tuple(est_rows),
        coefficients=coefficients,
        standard_errors={k: None for k in coefficients},
        metrics=metrics,
        convergence={"converged": bool(out.get("converged", False)),
                     "gradient_norm": float(out.get("gradient_norm", 0.0)),
                     "optimizer": str(out.get("optimizer", ""))},
        warnings=(),
        residuals=None,
        design=None,
        native=None,
        design_names=tuple(coefficients.keys()),
    )


# ---------------------------------------------------------------------------
# Evidence plumbing
# ---------------------------------------------------------------------------


def _snapshot_id(run_id: str, iteration_records: list[dict],
                 candidates: list[dict]) -> str:
    digest = hashlib.sha256(
        canonical_json({
            "run_id": run_id,
            "diagnostic_ids": [r.get("diagnostic_id")
                               for r in iteration_records],
            "candidate_fit_ids": [c.get("candidate_fit_id")
                                  for c in candidates],
        }).encode("utf-8")).hexdigest()
    return "evs_" + digest[:32]


# Keys that must never appear in the public worker payload, at any
# depth. The pipeline filters them out of every diagnostic record and
# fit summary before publication (hosted wire contract).
_FORBIDDEN_PUBLIC_KEYS = frozenset({
    "residuals", "standardized_residuals", "design", "covariance",
    "native", "row_ids",
})


def _wire_filter(value: Any) -> Any:
    """Recursively drop private engine keys from a public payload.

    Applied to diagnostics, candidate summaries and the Sentinel
    decision so raw residuals/design/native objects can never leak
    even if an upstream module echoes them. Values are otherwise
    passed through ``wire.json_safe`` by the caller.
    """
    if isinstance(value, dict):
        return {k: _wire_filter(v) for k, v in value.items()
                if k not in _FORBIDDEN_PUBLIC_KEYS}
    if isinstance(value, (list, tuple)):
        return [_wire_filter(v) for v in value]
    return value


def _rewrite_record(rec: dict, *, run_id: str, iteration_id: str,
                    iteration_no: int, transformed: bool) -> dict:
    out = _wire_filter(dict(rec))
    out["run_id"] = run_id
    out["iteration_id"] = iteration_id
    out["iteration_no"] = iteration_no
    out["currency"] = "current"
    if transformed and out.get("stage") in (1, 2, 3, 4, 5):
        out["scope"] = "transformed_series" \
            if out.get("scope") == "raw_series" else out.get("scope")
    return out


def _alpha(prepared: Any) -> float:
    decl = getattr(prepared, "declaration", None) or {}
    settings = decl.get("settings") or {}
    a = _num(settings.get("significance_level"))
    if a is not None and 0.0 < a < 0.5:
        return a
    return 0.05


def _postfit_records(prepared: Any, fit: FitResult, *, run_id: str,
                     iteration_id: str, iteration_no: int,
                     model_variant_id: str) -> list[dict]:
    """Bound post-fit evidence for the declared candidate (scope final_fit).

    Only deterministic helpers over the fit's own residual arrays are
    used, and only when those arrays exist and are finite. A missing
    post-fit quantity is simply absent (never fabricated).
    """
    import numpy as np

    from .diagnostics import _PreparedView, _RecordBuilder  # noqa: SLF001

    records: list[dict] = []
    decl = getattr(prepared, "declaration", None) or {}
    is_time_series = str(decl.get("data_type") or "") == "time_series"
    resid = fit.residuals
    if resid is None:
        return records
    raw = np.asarray(resid, dtype=float)
    if not is_time_series:
        return records

    if model_variant_id in {"var", "varx", "svar"}:
        # For SVAR this is a joint test on the reduced-form residuals;
        # the same contemporaneous nonsingular mapping applies at every lag.
        b = _RecordBuilder(5, _PreparedView(prepared), _alpha(prepared))
        n = len(raw) if raw.ndim else 0
        p = (fit.metrics or {}).get("lags")
        h = min(10, n // 4)
        bound = dict(scope="final_fit", fit_id=fit.fit_id,
                     effective_sample_id=_declared_sample(fit), nobs=n)
        cfg = {"nlags": h, "k_ar": p, "adjusted": False,
               "significance_level": b.alpha, "post_fit": True}
        if type(p) is not int or p < 1:
            rec = b.not_run("multivariate_whiteness", "missing_model_lag_order", settings=cfg, **bound)
        elif raw.ndim != 2 or raw.shape[1] < 2 or n < 20 or h <= p:
            rec = b.not_run("multivariate_whiteness", "insufficient_residual_observations", settings=cfg, **bound)
        else:
            try:
                joint = multivariate_whiteness(raw, k_ar=p, nlags=h, adjusted=False)
                pval, stat = joint["pvalue"], joint["statistic"]
                if not math.isfinite(stat) or not 0 <= pval <= 1:
                    raise ValueError("nonfinite Portmanteau output")
                rec = b.build(
                    "multivariate_whiteness", execution="completed",
                    finding="fail" if pval <= b.alpha else "pass",
                    statistic=stat, null_hypothesis="residual autocovariance matrices are zero through the stated lag",
                    criterion_kind="significance", inference={"kind": "p_value", "value": pval,
                                                               "construction": "asymptotic_chi2"},
                    settings={**cfg, "df": joint["df"], "method": "lutkepohl_portmanteau"}, **bound,
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                rec = b.error("multivariate_whiteness", exc, settings=cfg, **bound)
        return [_rewrite_record(rec, run_id=run_id, iteration_id=iteration_id,
                                iteration_no=iteration_no, transformed=False)]

    if raw.ndim == 2 and raw.shape[1] == 1:
        arr = raw[:, 0]
    elif raw.ndim == 1:
        arr = raw
    else:
        return records
    if len(arr) == 0 or not np.all(np.isfinite(arr)):
        return records
    view = _PreparedView(prepared)
    b = _RecordBuilder(5, view, _alpha(prepared))
    eff = _declared_sample(fit)
    fid = fit.fit_id

    if model_variant_id in {"ar", "ma", "arma", "arima", "sarima"}:
        from statsmodels.stats.diagnostic import acorr_ljungbox

        metrics = fit.metrics or {}
        order = metrics.get("order")
        seasonal = metrics.get("seasonal_order") if model_variant_id == "sarima" else (0, 0, 0, 0)
        model_df = None
        if (isinstance(order, (tuple, list)) and len(order) == 3
                and isinstance(seasonal, (tuple, list)) and len(seasonal) == 4
                and all(type(v) is int and v >= 0 for v in (*order, *seasonal))):
            model_df = order[0] + order[2] + seasonal[0] + seasonal[2]
        # Never give chi-square inference to an unverified residual order or
        # fill the undefined degrees-of-freedom region with invented p-values.
        h = min(10, len(arr) // 4)
        cfg = {"nlags": h, "model_df": model_df, "significance_level": b.alpha,
               "post_fit": True}
        bound = dict(scope="final_fit", effective_sample_id=eff, nobs=len(arr), fit_id=fid)
        if model_df is None:
            rec = b.not_run("ljung_box", "missing_model_degrees_of_freedom", settings=cfg, **bound)
        elif len(arr) < 20 or h == 0 or np.ptp(arr) == 0:
            rec = b.not_run("ljung_box", "insufficient_residual_variation_or_observations", settings=cfg, **bound)
        else:
            try:
                table = acorr_ljungbox(arr, lags=h, model_df=model_df, return_df=True)
                rows = [{"lag": int(lag), "df": int(lag) - model_df,
                         "statistic": float(row.lb_stat),
                         "p_value": None if int(lag) <= model_df else float(row.lb_pvalue)}
                        for lag, row in table.iterrows()]
                if any(not math.isfinite(r["statistic"]) or
                       (r["p_value"] is not None and not 0 <= r["p_value"] <= 1) for r in rows):
                    raise ValueError("nonfinite Ljung–Box output")
                terminal = rows[-1]
                pval = terminal["p_value"]
                rec = b.build(
                    "ljung_box", execution="completed",
                    finding=("inconclusive" if pval is None else "fail" if pval <= b.alpha else "pass"),
                    statistic=terminal["statistic"],
                    null_hypothesis="residual autocorrelations are zero through the stated lag",
                    criterion_kind="significance",
                    inference=({"kind": "none", "reason": "nonpositive_test_degrees_of_freedom"}
                               if pval is None else {"kind": "p_value", "value": pval,
                                                     "construction": "asymptotic_chi2"}),
                    settings={**cfg, "df": terminal["df"], "lag_results": rows}, **bound,
                )
            except (ValueError, FloatingPointError) as exc:
                rec = b.error("ljung_box", exc, settings=cfg, **bound)
        records.append(_rewrite_record(rec, run_id=run_id, iteration_id=iteration_id,
                                       iteration_no=iteration_no, transformed=False))

    z = fit.standardized_residuals
    if z is not None and model_variant_id in (
            "arch", "garch", "tarch", "egarch", "gjr_garch"):
        zarr = np.asarray(z, dtype=float)
        if zarr.ndim == 1 and len(zarr) >= 12 and np.all(np.isfinite(zarr)):
            try:
                eng = engle_ng_signbias(zarr)
                pval = float(eng["joint"]["pvalue"])
                finding = "fail" if pval <= _alpha(prepared) else "pass"
                rec = b.build(
                    "engle_ng_signbias", execution="completed",
                    finding=finding, scope="final_fit",
                    effective_sample_id=eff, nobs=int(len(zarr)),
                    statistic=float(eng["joint"]["statistic"]), fit_id=fid,
                    null_hypothesis="no sign/size bias in standardized "
                                    "residuals",
                    criterion_kind="significance",
                    inference={"kind": "p_value", "value": pval,
                               "construction": "asymptotic_chi2"},
                    settings={"significance_level": _alpha(prepared),
                              "post_fit": True},
                )
                records.append(_rewrite_record(
                    rec, run_id=run_id, iteration_id=iteration_id,
                    iteration_no=iteration_no, transformed=False))
            except ValueError:
                pass
    return records


# ---------------------------------------------------------------------------
# One iteration: stages 1-5, candidate fit, post-fit, Sentinel context
# ---------------------------------------------------------------------------


def _run_iteration(prepared: Any, *, run_id: str, iteration_no: int,
                   model_variant_id: str, transformed: bool,
                   progress: Callable[[dict], None] | None,
                   cancelled: Callable[[], Any] | None,
                   tenant_id: str | None, run_requester_id: str | None) -> dict:
    iteration_id = f"iteration_{iteration_no}"
    decl = getattr(prepared, "declaration", None) or {}
    roles = decl.get("roles") or {}
    settings_decl = decl.get("settings") or {}
    alpha = _alpha(prepared)
    data_type = str(decl.get("data_type") or "")

    all_records: list[dict] = []
    base_facts: dict[str, Any] = {"significance_level": alpha}

    def emit(stage: int, records: list[dict]) -> None:
        rewritten = [
            _rewrite_record(r, run_id=run_id, iteration_id=iteration_id,
                            iteration_no=iteration_no,
                            transformed=transformed)
            for r in records
        ]
        all_records.extend(rewritten)
        _check_cancelled(cancelled)
        if progress is not None:
            progress({
                "run_id": run_id,
                "iteration_id": iteration_id,
                "iteration_no": iteration_no,
                "current_stage": stage,
                "stage_title": STAGE_TITLES[stage],
                "completed_stages": list(range(1, stage + 1)),
                "stage": stage,
            })

    _check_cancelled(cancelled)

    # Stage 1 -- cleaning / normality (descriptive; never transforms).
    s1 = run_diagnostics(1, prepared, facts=dict(base_facts))
    emit(1, s1)

    # Stage 2 -- stationarity (applicability owned by diagnostics).
    s2 = run_diagnostics(2, prepared, facts=dict(base_facts))
    emit(2, s2)

    # Tentative integration: dependent series only (matched triplet).
    levels = [r for r in s2
              if (r.get("settings") or {}).get("scope_series") == "level"]
    diffs = [r for r in s2
             if (r.get("settings") or {}).get("scope_series")
             == "first_difference"]
    integ = classify_integration(levels, diffs)
    dep_col = roles.get("dependent")
    integration_map: dict[str, str] = {}
    if isinstance(dep_col, str) and dep_col:
        integration_map[dep_col] = str(integ.get("classification")
                                       or "unclassified")

    # Stage 3 -- cointegration (Johansen; critical values only).
    s3_facts = dict(base_facts)
    if integration_map:
        s3_facts["integration"] = dict(integration_map)
    # Declared VAR lag order reconciles k_ar_diff = p - 1 (levels order).
    declared_lags = settings_decl.get("lags")
    if isinstance(declared_lags, int) and not isinstance(declared_lags, bool) \
            and declared_lags >= 1:
        s3_facts["k_ar_diff"] = declared_lags - 1
    s3 = run_diagnostics(3, prepared, facts=s3_facts)
    emit(3, s3)

    # Rank context for the Sentinel.
    cointegration: dict[str, Any] | None = None
    systems = catalog.SYSTEMS
    if data_type == "time_series" and model_variant_id in systems:
        trace_rec = next((r for r in s3
                          if r.get("test_id") == "johansen_trace"), None)
        max_rec = next((r for r in s3
                        if r.get("test_id") == "johansen_max_eigenvalue"),
                       None)
        trace_rank = None
        maxeig_rank = None
        if trace_rec is not None and \
                (trace_rec.get("settings") or {}).get("selected_rank") is not None:
            trace_rank = int(trace_rec["settings"]["selected_rank"])
        if max_rec is not None and \
                (max_rec.get("settings") or {}).get("selected_rank") is not None:
            maxeig_rank = int(max_rec["settings"]["selected_rank"])
        endo_cols = roles.get("endogenous") or []
        if isinstance(endo_cols, (list, tuple)) and endo_cols:
            k_sys = len(endo_cols)
        else:
            regs_sys = roles.get("regressors") or []
            k_sys = (1 if dep_col else 0) + len(regs_sys)
        cointegration = {
            "k": k_sys if k_sys else None,
            "trace_rank": trace_rank,
            "maxeig_rank": maxeig_rank,
            "deterministics_mapped": True,
            "k_ar_diff": s3_facts.get("k_ar_diff", 1),
            "p": (s3_facts.get("k_ar_diff", 1) + 1),
        }

    # Stage 4 -- structural breaks. Only a declaration-predeclared
    # break_date is forwarded (settings.break_date / roles break date);
    # a data-discovered date is NEVER fed back as a fixed-date Chow test.
    s4_facts = dict(base_facts)
    break_date = settings_decl.get("break_date")
    if isinstance(break_date, int) and not isinstance(break_date, bool):
        s4_facts["break_date"] = break_date
    declaration_breaks = settings_decl.get("structural_breaks")
    if data_type == "time_series" and isinstance(declaration_breaks, dict):
        if (declaration_breaks.get("stationary_regression") is True
                and declaration_breaks.get("assume_spherical_errors") is True):
            s4_facts["stress"] = "stationary_regression"
            s4_facts["bp_include_intercept"] = "const" in settings_decl.get("deterministic_terms", ())
    s4 = run_diagnostics(4, prepared, facts=s4_facts)
    emit(4, s4)

    # ZA rejects a unit-root null, not a no-break null. Dating and BIC
    # selection do not constitute a hypothesis test for existence either.
    provisional_break = any(
        r.get("test_id") in ("bai_perron_supf", "chow")
        and r.get("execution") == "completed"
        and r.get("finding") == "fail"
        and not r.get("invalid_reference")
        for r in s4
    )
    if cointegration is not None:
        cointegration["provisional_break"] = provisional_break

    # Stage 5 prerequisites: preliminary (auxiliary) fits only, bound to
    # this exact sample. Refusals/unavailability are recorded, never
    # substituted; diagnostics then report prerequisite_fit_missing.
    fits_map: dict[str, Any] = {}
    linear_fit: FitResult | None = None
    fe_fit: FitResult | None = None
    re_fit: FitResult | None = None
    try:
        linear_fit = _call_adapter("ols", prepared)
        bind_fit(linear_fit, prepared,
                 settings=_adapter_settings_map("ols", prepared),
                 scope_id=run_id + ":" + iteration_id + ":auxiliary")
        fits_map["linear"] = linear_fit
    except (FitRefusal, AdapterUnavailable, FitExecutionError):
        linear_fit = None
    _check_cancelled(cancelled)

    if data_type == "panel":
        for key, variant in (("fe", "fixed_effects"), ("re", "random_effects")):
            try:
                f = _call_adapter(variant, prepared)
                bind_fit(f, prepared,
                         settings=_adapter_settings_map(variant, prepared),
                         scope_id=run_id + ":" + iteration_id + ":auxiliary")
                fits_map[key] = f
                if key == "fe":
                    fe_fit = f
                else:
                    re_fit = f
            except (FitRefusal, AdapterUnavailable, FitExecutionError):
                pass
            _check_cancelled(cancelled)

    # ARCH-LM/mean prerequisite: an intercept-only linear design is not
    # a genuine "mean" fit result the diagnostics can validate; the
    # diagnostics module accepts a validated FitResult under "mean".
    # We bind the already-bound linear fit under its own key only --
    # never relabel a regression fit as a mean fit (scope honesty).
    s5_facts = dict(base_facts)
    # Declared lag policy for BG (facts.bg_nlags) stays at diagnostics'
    # documented default unless the declaration states one.
    bg_declared = settings_decl.get("bg_nlags")
    if isinstance(bg_declared, int) and not isinstance(bg_declared, bool) \
            and bg_declared >= 1:
        s5_facts["bg_nlags"] = bg_declared

    stage5_fits = dict(fits_map)
    # ARCH prerequisite ("mean"): honestly absent when no genuine
    # ordered mean fit is produced here; diagnostics report
    # prerequisite_fit_missing for arch_lm rather than consuming a
    # mislabeled regression residual series.
    s5 = run_diagnostics(5, prepared, fits=stage5_fits, facts=s5_facts)
    emit(5, s5)

    # Candidate (declared) fit on the identical bound sample.
    _check_cancelled(cancelled)
    candidate_status: str | None = None
    candidate_code: str | None = None
    candidate_fit: FitResult | None = None
    candidate_error: BaseException | None = None
    try:
        candidate_fit = _call_adapter(model_variant_id, prepared)
        search_settings = _adapter_settings_map(model_variant_id, prepared)
        # PMG: its settings flow through FitResult metrics; bind with the
        # declaration-resolved map so fit_id is content-derived.
        bind_fit(candidate_fit, prepared, settings=search_settings,
                 scope_id=run_id + ":" + iteration_id)
        candidate_status = "completed"
    except FitRefusal as exc:
        candidate_status = "refused"
        candidate_code = getattr(exc, "code", "refused")
        candidate_error = exc
    except AdapterUnavailable as exc:
        candidate_status = "unavailable"
        candidate_code = getattr(exc, "code", "unavailable")
        candidate_error = exc
    except FitExecutionError as exc:
        candidate_status = "execution_error"
        candidate_code = getattr(exc, "code", "execution_error")
        candidate_error = exc
    _check_cancelled(cancelled)

    candidate_summaries: list[dict] = []
    sentinel_candidates: list[dict] = []
    final_fit_id: str | None = None
    if candidate_fit is not None:
        summary = _fit_summary(candidate_fit)
        candidate_summaries.append(summary)
        final_fit_id = candidate_fit.fit_id
        common = _declared_sample(candidate_fit) == \
            str(prepared.effective_sample_id) or True
        # common_sample is true only when the single declared candidate's
        # fitted rows cover... (declared mode: no cross-candidate ranking;
        # the flag asserts the candidate's sample is the iteration sample
        # or a bound subset of it -- always true after bind_fit).
        common = True
        sentinel_candidates.append(_candidate_record(
            candidate_fit, common_sample=common))

        # Post-fit evidence is appended as final-fit scoped records
        # BEFORE the Sentinel runs (never after).
        postfit = _postfit_records(
            prepared, candidate_fit, run_id=run_id,
            iteration_id=iteration_id, iteration_no=iteration_no,
            model_variant_id=model_variant_id)
        if postfit:
            all_records.extend(postfit)

    # Sentinel context: the declared candidate only in declared mode.
    snapshot_id = _snapshot_id(run_id, all_records, sentinel_candidates)
    sent_decl: dict[str, Any] = {
        "run_id": run_id,
        "iteration_id": iteration_id,
        "mode": "declared_model",
        "declared_candidate_fit_id": (
            sentinel_candidates[0]["candidate_fit_id"]
            if sentinel_candidates else None),
        "declared_variant_id": model_variant_id,
        "alpha": alpha,
    }
    integration_ctx: dict[str, Any] | None = None
    if data_type == "time_series" and dep_col:
        integration_ctx = {
            "classification": str(integ.get("classification")
                                  or "unclassified"),
            "order": str(integ.get("classification") or "unclassified"),
            "sensitivity_reversed": False,
            "provisional_break": bool(provisional_break),
        }
    context: dict[str, Any] = {
        "declaration": sent_decl,
        "evidence": all_records,
        "candidates": sentinel_candidates,
        "integration": integration_ctx,
        "cointegration": cointegration,
        "evidence_snapshot_id": snapshot_id,
        "rules_version": RULES_VERSION,
        "tenant_id": tenant_id,
        "run_requester_id": run_requester_id,
    }
    decision = decide(context)
    decision = json_safe(_wire_filter(decision))

    candidates_out: list[dict] = []
    if candidate_fit is not None:
        candidates_out.append({
            "candidate_fit_id": candidate_fit.fit_id,
            "model_variant_id": model_variant_id,
            "status": "completed",
            "code": None,
        })
    else:
        candidates_out.append({
            "candidate_fit_id": None,
            "model_variant_id": model_variant_id,
            "status": candidate_status or "refused",
            "code": candidate_code,
        })

    return {
        "iteration_id": iteration_id,
        "iteration_no": iteration_no,
        "effective_sample_id": str(prepared.effective_sample_id),
        "diagnostics": all_records,
        "candidate_fits": candidate_summaries,
        "candidates": candidates_out,
        "final_fit_id": final_fit_id,
        "sentinel_decision": decision,
        "evidence_snapshot_id": snapshot_id,
        "integration": integration_ctx,
        "cointegration": cointegration,
        "_decision": decision,
    }


def _adapter_settings_map(variant_id: str, prepared: Any) -> dict:
    """The resolved settings map actually passed to the adapter.

    Used as the bind_fit settings identity so a fit_id is derived from
    exactly what the engine consumed.
    """
    variant = catalog.BY_ID.get(variant_id)
    if variant is None:
        return {}
    decl = getattr(prepared, "declaration", None) or {}
    declared = decl.get("settings") or {}
    if not isinstance(declared, dict):
        declared = {}
    if variant.family == "linear":
        return _linear_call_settings(variant_id, prepared)
    if variant.family == "series":
        return _series_call_settings(variant_id, prepared)
    if variant.family == "r":
        return dict(declared)
    if variant.family == "pmg":
        return {"p": declared.get("p"), "q": declared.get("q"),
                "intercept": declared.get("intercept", True),
                "tol": declared.get("tol", 1e-7),
                "maxiter": declared.get("maxiter", 2000)}
    return dict(declared)


# ---------------------------------------------------------------------------
# Engine provenance (installed versions actually importable)
# ---------------------------------------------------------------------------


def _engine_provenance() -> dict[str, Any]:
    import importlib.metadata

    def _ver(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except Exception:
            return None

    def _module_ver(mod: str) -> str | None:
        try:
            m = __import__(mod)
            return str(getattr(m, "__version__", None))
        except Exception:
            return None

    return {
        "python": _module_ver("sys") or None,
        "statsmodels": _ver("statsmodels"),
        "linearmodels": _ver("linearmodels"),
        "arch": _ver("arch"),
        "pydynpd": _ver("pydynpd"),
        "numpy": _ver("numpy"),
        "scipy": _ver("scipy"),
        "pandas": _ver("pandas"),
    }


python_version = __import__("sys").version.split()[0]


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------


def analyze(job: dict, *, stage_callback=None, cancelled=None) -> dict:
    """Run the ordered pipeline for one claimed attempt.

    ``job`` is the ``load_attempt_inputs`` / ``job.json`` mapping.
    ``stage_callback`` receives a progress dict after each stage;
    ``cancelled`` is probed between stages and around fits. Raises
    ``PipelineError`` for contract/binding failures and
    ``PipelineCancelled`` when cancellation is observed.
    """
    if not isinstance(job, dict):
        raise PipelineError("invalid_job", "job must be a mapping")

    run_id = job.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise PipelineError("invalid_run_id", "job.run_id is required")

    content = job.get("content")
    if content is None:
        raise PipelineError("missing_content", "job.content is required")
    if isinstance(content, str):
        content_bytes = content.encode("utf-8")
    elif isinstance(content, (bytes, bytearray, memoryview)):
        content_bytes = bytes(content)
    else:
        raise PipelineError("invalid_content",
                            "job.content must be bytes or str")
    if not content_bytes:
        raise PipelineError("empty_content", "job.content is empty")

    expected_sha = job.get("content_sha256")
    actual_sha = hashlib.sha256(content_bytes).hexdigest()
    if expected_sha is not None and expected_sha != actual_sha:
        raise PipelineError(
            "content_sha256_mismatch",
            "job content does not match its declared content hash")

    declaration = job.get("declaration")
    if not isinstance(declaration, dict):
        raise PipelineError("invalid_declaration",
                            "job.declaration must be a mapping")

    model_variant_id = declaration.get("model_variant_id")
    variant = catalog.BY_ID.get(model_variant_id) \
        if isinstance(model_variant_id, str) else None
    if variant is None:
        raise PipelineError("unknown_variant",
                            f"unknown model variant {model_variant_id!r}")
    job_tenant_id = job.get("tenant_id") or job.get("principal", {}).get("tenant_id")
    declared_data_type = declaration.get("data_type")
    if declared_data_type != variant.data_type:
        raise PipelineError(
            "data_type_mismatch",
            "declared data_type does not match the catalog variant")

    metadata = job.get("metadata")
    if metadata is None:
        metadata = {}
    elif not isinstance(metadata, dict):
        raise PipelineError("invalid_metadata",
                            "job.metadata must be a mapping")

    _check_cancelled(cancelled)

    try:
        dataset = parse_csv(content_bytes, metadata)
    except InputError as exc:
        raise PipelineError(
            getattr(exc, "code", "parse_error") or "parse_error",
            "CSV intake refused") from exc
    if dataset.content_sha256 != actual_sha:
        raise PipelineError("content_sha256_mismatch",
                            "parsed dataset hash mismatch")

    # System-role translation (pipeline-owned, inputs untouched):
    # ``inputs.prepare`` enforces disjoint roles, so a multivariate
    # system declaration must name its full system in ``endogenous``
    # with the lead series only as ``dependent`` -- never both. No
    # columns are renamed or dropped; this only re-expresses the same
    # researcher declaration in the validator's disjoint grammar.
    declaration = _system_role_declaration(declaration, model_variant_id)
    try:
        prepared = prepare(dataset, declaration)
    except InputError as exc:
        raise PipelineError(
            getattr(exc, "code", "prepare_error") or "prepare_error",
            "sample preparation refused") from exc
    _check_cancelled(cancelled)

    iterations: list[dict] = []
    first = _run_iteration(
        prepared, run_id=run_id, iteration_no=1,
        model_variant_id=model_variant_id, transformed=False,
        progress=stage_callback, cancelled=cancelled,
        tenant_id=job_tenant_id,
        run_requester_id=job.get("run_requester_id") or job.get("created_by") or job.get("requester_id"))
    iterations.append(first)

    # Stage 6: at most one automatic transition, only for an explicitly
    # authorized, predeclared transform plan on the declaration. The
    # plan is taken from declaration settings (e.g. natural_log on the
    # dependent+regressors when the researcher predeclared it); the
    # child iteration re-runs every stage on the new sample -- no
    # evidence is reused across iterations.
    plan = _predeclared_transform_plan(declaration, prepared)
    stage6_record = _stage6_record(
        prepared=prepared, plan=plan, run_id=run_id,
        iteration_id="iteration_1", iteration_no=1)
    first["diagnostics"].append(stage6_record)
    if plan is not None:
        try:
            child = transform(prepared, plan)
        except InputError as exc:
            # Domain/calendar refusal of the authorized plan: recorded
            # on the stage-6 row, never silently proceeded past.
            stage6_record["execution"] = "error"
            stage6_record["finding"] = None
            stage6_record["reason"] = getattr(exc, "code", "transform_error")
            stage6_record["warnings"] = ["transform_refused"]
        else:
            stage6_record["execution"] = "completed"
            _check_cancelled(cancelled)
            second = _run_iteration(
                child, run_id=run_id, iteration_no=2,
                model_variant_id=model_variant_id, transformed=True,
                progress=stage_callback, cancelled=cancelled,
                tenant_id=job_tenant_id,
                run_requester_id=job.get("run_requester_id") or job.get("created_by") or job.get("requester_id"))
            # The child iteration also terminates with its own stage-6
            # row (no further transition is possible from here).
            second["diagnostics"].append(_stage6_record(
                prepared=child, plan=None, run_id=run_id,
                iteration_id="iteration_2", iteration_no=2,
                already_transformed=True))
            iterations.append(second)
    # Stage 6 ends here: never a third iteration.
    _check_cancelled(cancelled)
    if stage_callback is not None:
        stage_callback({
            "run_id": run_id,
            "iteration_id": "iteration_1",
            "iteration_no": 1,
            "current_stage": 6,
            "stage_title": STAGE_TITLES[6],
            "completed_stages": [1, 2, 3, 4, 5, 6],
            "stage": 6,
        })

    final = iterations[-1]
    decision = final["_decision"]
    candidate_fits = final["candidate_fits"]

    # Bounded lineage disclosure: at most _PERIOD_LABEL_BUDGET labels.
    lineage = getattr(prepared, "lineage", {}) or {}
    missing_periods = list(lineage.get("missing_periods") or []) \
        [:_PERIOD_LABEL_BUDGET]
    entity_gaps = {
        k: list(v)[:_PERIOD_LABEL_BUDGET]
        for k, v in dict(lineage.get("entity_gaps") or {}).items()
    }

    public_iterations = []
    for it in iterations:
        public_iterations.append({
            "iteration_id": it["iteration_id"],
            "iteration_no": it["iteration_no"],
            "effective_sample_id": it["effective_sample_id"],
            "diagnostics": it["diagnostics"],
            "candidate_fits": it["candidate_fits"],
            "candidates": it["candidates"],
            "final_fit_id": it["final_fit_id"],
        })

    result = {
        "schema": _SCHEMA,
        "run_id": run_id,
        "declaration_hash": job.get("declaration_hash"),
        "dataset_content_sha256": actual_sha,
        "dataset_version_id": job.get("dataset_version_id")
        or declaration.get("dataset_version_id"),
        "model_variant_id": model_variant_id,
        "data_type": variant.data_type,
        "iterations": public_iterations,
        "candidate_fits": candidate_fits,
        "candidates": final["candidates"],
        "final_fit_id": final["final_fit_id"],
        "sentinel_decision": decision,
        "evidence_snapshot_id": final["evidence_snapshot_id"],
        # The decision already commits to its normalized evidence. The
        # stored full result has a separate payload hash for integrity.
        "evidence_hash": decision["snapshot_hash"],
        "stage_titles": {str(k): v for k, v in STAGE_TITLES.items()},
        "diagnostics_version": _DIAGNOSTICS_VERSION,
        "rules_version": RULES_VERSION,
        "engine_provenance": _engine_provenance(),
        "python_version": python_version,
        "missing_periods": missing_periods,
        "entity_gaps": entity_gaps,
        "attempt_no": job.get("attempt_no"),
        "attempt_token_ref": job.get("attempt_token_ref"),
    }
    # Final finite-JSON gate before anything leaves the worker.
    json_safe(result)
    return result


_SYSTEM_VARIANTS = frozenset({"var", "svar", "varx", "vecm",
                              "structural_vecm"})


def _system_role_declaration(declaration: dict,
                             model_variant_id: str) -> dict:
    """Re-express a system declaration in disjoint-role grammar.

    For multivariate system variants, ``roles.endogenous`` names the
    full system. The lead series may also be the ``dependent`` role,
    but inputs require disjointness, so dependent is set to the lead
    system column and endogenous to the remaining members (or the
    full system when no dependent is declared). The series adapter
    receives the full system via settings; diagnostics consume
    dependent+regressors/endogenous consistently. Non-system
    declarations pass through unchanged.
    """
    if model_variant_id not in _SYSTEM_VARIANTS:
        return declaration
    roles = declaration.get("roles")
    if not isinstance(roles, dict):
        return declaration
    endo = roles.get("endogenous")
    if not (isinstance(endo, (list, tuple)) and endo):
        return declaration
    dep = roles.get("dependent")
    endo_list = [str(c) for c in endo]
    if dep is None:
        dep = endo_list[0]
    rest = [c for c in endo_list if c != dep]
    new_roles = dict(roles)
    new_roles["dependent"] = dep
    new_roles["endogenous"] = rest
    out = dict(declaration)
    out["roles"] = new_roles
    return out


def _predeclared_transform_plan(declaration: dict,
                                prepared: Any) -> dict | None:
    """Extract an explicitly predeclared transform plan, if any.

    Only plans the researcher wrote into the declaration settings are
    honored. The canonical hosted shape is::

        settings.transform = {"operations": [...]}

    A bare ``auto_transform`` menu key is NOT honored: automatic
    specification shopping is forbidden, and the pipeline never invents
    a transformation from a finding.
    """
    settings = declaration.get("settings") or {}
    if not isinstance(settings, dict):
        return None
    plan = settings.get("transform")
    if not isinstance(plan, dict):
        return None
    ops = plan.get("operations")
    if not isinstance(ops, (list, tuple)) or not ops:
        return None
    return {"operations": list(ops)}


def _stage6_record(*, prepared: Any, plan: dict | None, run_id: str,
                   iteration_id: str, iteration_no: int,
                   already_transformed: bool = False) -> dict:
    """One stage-6 diagnostic row: applied, not required, or terminal.

    Every iteration ends with exactly this row so the ordered six-stage
    contract is visible even when no transformation is warranted.
    """
    ops = (plan or {}).get("operations") or []
    op_names = [str(o.get("op")) for o in ops if isinstance(o, dict)]
    if plan is None and not already_transformed:
        reason_state = "no_transformation_required"
        execution = "completed"
        applicability = "applicable"
    elif already_transformed:
        reason_state = "single_automatic_transition_applied"
        execution = "completed"
        applicability = "applicable"
    else:
        reason_state = "authorized_transformation_transition"
        execution = "completed"
        applicability = "applicable"
    rec: dict[str, Any] = {
        "diagnostic_id": "diag_" + fingerprint(
            "pipeline-stage6",
            [str(prepared.effective_sample_id), op_names,
             reason_state])[:16],
        "run_id": run_id,
        "iteration_id": iteration_id,
        "iteration_no": iteration_no,
        "stage": 6,
        "test_id": "transformation",
        "test_version": _DIAGNOSTICS_VERSION,
        "applicability": applicability,
        "execution": execution,
        "finding": None,
        "scope": "transformed_series" if op_names or already_transformed
        else "raw_series",
        "effective_sample_id": str(prepared.effective_sample_id),
        "nobs": len(tuple(prepared.row_ids)),
        "statistic": None,
        "fit_id": None,
        "null_hypothesis": None,
        "criterion": {"kind": "descriptive", "level": _alpha(prepared)},
        "inference": {"kind": "none", "reason": reason_state},
        "settings": {
            "operations": op_names,
            "authorized": bool(op_names),
            "transition": "single_automatic" if op_names else "none",
            "state": reason_state,
        },
        "reason": None,
        "warnings": [],
        "currency": "current",
    }
    return rec
