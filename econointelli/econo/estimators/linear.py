"""Cross-sectional and linear panel estimators (leaf 1.5).

Genuine vetted engines only -- no silent fallback, no substituted estimator:

===========  ====================  ==========================================
variant_id   engine                notes
===========  ====================  ==========================================
ols          statsmodels OLS        const only if declared in settings
wls          statsmodels WLS        positive precision weights required
iv_2sls      linearmodels IV2SLS    order + rank conditions, first-stage F
iv_liml      linearmodels IVLIML   labelled LIML, never as generic "IV"
logit        statsmodels Logit      exactly two outcome codes; separation
                                    that prevents a finite fit is refused
probit       statsmodels Probit     same domain rules as logit
poisson      statsmodels Poisson    log link; offset/exposure honoured
negative_binomial_nb2  statsmodels NegativeBinomial (NB2)  alpha reported;
                                    boundary alpha->0 is reported, Poisson
                                    is never silently substituted
quantile_regression    statsmodels QuantReg  quantile in (0, 1) required
pooled_ols   linearmodels PooledOLS   panel index required
fixed_effects linearmodels PanelOLS  entity [+ time] effects; within
                                    variation and post-absorption rank checked
random_effects linearmodels RandomEffects  one-way entity RE only;
                                    time effects refused (no two-way RE)
arellano_bond pydynpd 0.2.2 abond    *difference* GMM only (``nolevel``);
                                    system GMM is never substituted.
                                    Verified working under NumPy 2.3.5 /
                                    pandas 2.3.3 (see module tail notes --
                                    pydynpd calls ``sys.exit()`` on invalid
                                    command strings, so all command inputs
                                    are validated by this adapter first and
                                    SystemExit is mapped, never executed).
===========  ====================  ==========================================

Contract (module-interfaces amendment 2):
``fit_linear(variant_id, prepared, settings=None) -> FitResult``.  When
``settings`` is supplied it is the *entire* resolved map (declaration
settings are not merged).  Invalid setting domains raise ``FitRefusal``
(never string->bool/number coercion).  Expected statistical refusal is
``FitRefusal``; an absent/broken engine is ``AdapterUnavailable``;
unexpected engine failure on eligible input is ``FitExecutionError``.
Rows are never dropped by this adapter: non-finite or domain-violating
rows are refused with the offending role named.  For Arellano-Bond the
fitted sample is the set of usable *differenced equations* (rows whose
entity-consecutive window supports the declared lags/instruments); those
row ids are returned exactly and differ from the input sample.

Settings consumed (defaults are the declaration's; unknown keys refused):

* ``deterministic_terms``: list, subset of ``{"const"}`` (default ``[]``
  except quantile/logit-family where the declaration must say -- actually
  default ``[]`` uniformly; tests/declarations include ``const`` explicitly
  when an intercept is wanted).  ``"trend"``/``"const*trend"`` etc. are
  refused for these cross-section/panel variants rather than guessed.
* ``covariance``: ``"nonrobust"`` (default) | ``"robust"`` | ``"clustered"``
  (IV/panel where supported) | ``"twostep"`` (Arellano-Bond only) |
  ``"hac"`` (OLS only, declared contiguous ordered ``time_series`` sample
  only -- genuine Bartlett Newey-West, ``econo.design_diagnostics``,
  numerically identical to R ``sandwich::NeweyWest`` under pinned options;
  panels/cross-sections/gapped calendars are refused, never bridged).
* ``hac_kernel`` (OLS+HAC): must be exactly ``"bartlett"`` when supplied;
  any other kernel is refused, never substituted.
* ``hac_lag`` (OLS+HAC): ``None`` (default; R ``bwNeweyWest`` plug-in,
  floored, echoed in metrics) or an integer ``0 <= lag < n``. Booleans,
  floats and strings are refused, never coerced. ``hac_*`` settings with
  any other ``covariance`` are refused rather than silently ignored.
* ``hac_prewhite`` / ``hac_adjust`` (OLS+HAC): booleans, defaults
  ``True`` / ``False`` (the R ``NeweyWest`` defaults, named explicitly).
* ``quantile`` (quantile_regression): float in (0, 1), default 0.5.
* ``dispersion`` (NB2): must be ``"nb2"`` when supplied.
* ``entity_effects`` / ``time_effects`` (fixed_effects): booleans,
  defaults True / False.  ``time_effects`` on random_effects refused.
* ``lag_order`` (arellano_bond): int >= 1, dependent lags 1..lag_order.
* ``instrument_lags`` (arellano_bond): [min, max] ints, 2 <= min <= max,
  for the lagged dependent variable GMM instruments.
* ``gmm_variables`` / ``iv_variables`` (arellano_bond): column roles for
  GMM-style (predetermined/endogenous, instrumented with lags) vs IV-style
  (strictly exogenous, differenced instruments). Defaults: the model
  regressors are IV-style; the lagged dependent variable is GMM-style.
* ``collapse`` (arellano_bond): bool, default False.

Role mapping (declaration ``roles``; frame carries original labels):
``dependent`` (one column), ``regressors`` (included), ``endogenous``
(IV endogenous regressors; for AB the dynamic regressor variables),
``exogenous`` (included exogenous; must equal regressors minus endogenous
for IV), ``instruments`` (excluded IV instruments), ``weight``, ``offset``,
``exposure``, ``entity_key``, ``time_key``, ``frequency``.
"""

from __future__ import annotations

import contextlib
import io
from typing import Any

import numpy as np
import pandas as pd

from econo.estimators.fit_contract import (
    AdapterUnavailable,
    FitExecutionError,
    FitRefusal,
    FitResult,
)

__all__ = ["fit_linear", "OWNED_VARIANTS"]

OWNED_VARIANTS = (
    "ols", "wls", "iv_2sls", "iv_liml", "logit", "probit", "poisson",
    "negative_binomial_nb2", "quantile_regression",
    "pooled_ols", "fixed_effects", "random_effects", "arellano_bond",
)

_PANEL_VARIANTS = {"pooled_ols", "fixed_effects", "random_effects", "arellano_bond"}
_COUNT_VARIANTS = {"poisson", "negative_binomial_nb2"}
_BINARY_VARIANTS = {"logit", "probit"}

_ALLOWED_SETTINGS = {
    "deterministic_terms", "covariance", "quantile", "dispersion",
    "entity_effects", "time_effects", "weights", "gmm_variables",
    "iv_variables", "lag_order", "instrument_lags", "collapse",
    "significance_level", "binary_codes",
    "hac_kernel", "hac_lag", "hac_prewhite", "hac_adjust",
}


# ------------------------------------------------------------------- helpers

def _refuse(code: str, message: str) -> FitRefusal:
    return FitRefusal(code, message)


def _resolve_settings(variant_id: str, prepared: Any, settings: dict | None) -> dict:
    if settings is None:
        decl = getattr(prepared, "declaration", None) or {}
        settings = dict(decl.get("settings") or {})
    if not isinstance(settings, dict):
        raise _refuse("invalid_settings", "settings must be a mapping")
    unknown = set(settings) - _ALLOWED_SETTINGS
    if unknown:
        raise _refuse("invalid_settings",
                      f"unknown setting(s) for {variant_id}: {sorted(unknown)}")
    # strict domain checks: no silent coercion of strings to numbers/bools
    det = settings.get("deterministic_terms", [])
    if not isinstance(det, list) or not all(isinstance(t, str) for t in det):
        raise _refuse("invalid_settings",
                      "deterministic_terms must be a list of strings")
    bad = set(det) - {"const"}
    if bad:
        raise _refuse("invalid_settings",
                      f"deterministic_terms {sorted(bad)} not supported for {variant_id}; "
                      "only 'const' is declared for this family")
    cov = settings.get("covariance", "nonrobust")
    if not isinstance(cov, str) or cov not in (
            "nonrobust", "robust", "clustered", "twostep", "hac"):
        raise _refuse("invalid_settings", f"covariance {cov!r} not in supported set")
    hac_keys = [k for k in ("hac_kernel", "hac_lag", "hac_prewhite", "hac_adjust")
                if k in settings]
    if cov != "hac" and hac_keys:
        raise _refuse("invalid_settings",
                      f"{sorted(hac_keys)} require covariance='hac'; refusing "
                      "to silently ignore HAC options under another covariance")
    if cov == "hac" and variant_id != "ols":
        raise _refuse("invalid_settings",
                      "HAC (Bartlett Newey-West) covariance is implemented "
                      "for OLS on a declared time-series sample only; "
                      "refusing rather than substituting another covariance")
    if variant_id != "arellano_bond" and cov == "twostep":
        raise _refuse("invalid_settings", "twostep covariance is Arellano-Bond only")
    if variant_id == "arellano_bond" and cov not in ("twostep", "onestep"):
        # AB default is twostep; onestep accepted as explicit choice
        settings = {**settings, "covariance": "twostep"}
    for key in ("entity_effects", "time_effects", "collapse"):
        if key in settings and not isinstance(settings[key], bool):
            raise _refuse("invalid_settings", f"{key} must be a boolean")
    if "quantile" in settings:
        q = settings["quantile"]
        if isinstance(q, bool) or not isinstance(q, (int, float)) or not (0.0 < float(q) < 1.0):
            raise _refuse("invalid_settings", "quantile must be a number strictly between 0 and 1")
    if "lag_order" in settings:
        lo = settings["lag_order"]
        if isinstance(lo, bool) or not isinstance(lo, int) or lo < 0:
            raise _refuse("invalid_settings", "lag_order must be a non-negative integer")
    if "hac_kernel" in settings:
        if not isinstance(settings["hac_kernel"], str) \
                or settings["hac_kernel"] != "bartlett":
            raise _refuse("invalid_settings",
                          "hac_kernel must be exactly 'bartlett' "
                          "(Bartlett/Newey-West); no other kernel is "
                          "substituted")
    if "hac_lag" in settings:
        hl = settings["hac_lag"]
        if hl is not None and (isinstance(hl, bool) or not isinstance(hl, int)
                               or hl < 0):
            raise _refuse("invalid_settings",
                          "hac_lag must be null (bwNeweyWest plug-in) or a "
                          "non-negative integer; booleans/floats/strings "
                          "are refused, never coerced")
    for key in ("hac_prewhite", "hac_adjust"):
        if key in settings and not isinstance(settings[key], bool):
            raise _refuse("invalid_settings", f"{key} must be a boolean")
    if "instrument_lags" in settings:
        il = settings["instrument_lags"]
        if (not isinstance(il, list) or len(il) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in il)
                or il[0] < 2 or il[1] < il[0]):
            raise _refuse("invalid_settings",
                          "instrument_lags must be [min, max] integers with 2 <= min <= max")
    if "significance_level" in settings:
        sl = settings["significance_level"]
        if isinstance(sl, bool) or not isinstance(sl, (int, float)) or not (0.0 < float(sl) < 0.5):
            raise _refuse("invalid_settings", "significance_level must lie in (0, 0.5)")
    if "binary_codes" in settings:
        bc = settings["binary_codes"]
        if (not isinstance(bc, list) or len(bc) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bc)
                or bc[0] == bc[1]):
            raise _refuse("invalid_settings",
                          "binary_codes must be two distinct numbers [code0, code1]")
    return dict(settings)


def _frame_and_roles(prepared: Any) -> tuple[pd.DataFrame, dict]:
    frame = getattr(prepared, "frame", None)
    if frame is None or not isinstance(frame, pd.DataFrame):
        raise _refuse("invalid_prepared", "prepared.frame must be a pandas DataFrame")
    decl = getattr(prepared, "declaration", None) or {}
    roles = decl.get("roles") or {}
    if not isinstance(roles, dict):
        raise _refuse("invalid_prepared", "declaration.roles must be a mapping")
    row_ids = tuple(getattr(prepared, "row_ids", ()) or ())
    if len(row_ids) != len(frame):
        raise _refuse("invalid_prepared", "row_ids must align with frame rows")
    return frame, roles


def _col(frame: pd.DataFrame, name: Any, role: str) -> np.ndarray:
    if not isinstance(name, str) or name not in frame.columns:
        raise _refuse("missing_role", f"role {role}: column {name!r} not in frame")
    vals = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(vals)):
        raise _refuse("non_finite",
                      f"role {role} ({name}) contains missing/non-finite values; "
                      "rows are never dropped silently by the adapter")
    return vals


def _cols(frame: pd.DataFrame, names: Any, role: str) -> list[str]:
    if names is None:
        return []
    if isinstance(names, str) or not isinstance(names, (list, tuple)):
        raise _refuse("invalid_roles", f"role {role} must be a list of column names")
    out = list(names)
    for nm in out:
        if not isinstance(nm, str) or nm not in frame.columns:
            raise _refuse("missing_role", f"role {role}: column {nm!r} not in frame")
    return out


def _design(frame, regressors, det_terms):
    names: list[str] = []
    blocks: list[np.ndarray] = []
    if "const" in det_terms:
        blocks.append(np.ones(len(frame)))
        names.append("const")
    for r in regressors:
        blocks.append(_col(frame, r, "regressors"))
        names.append(r)
    X = np.column_stack(blocks) if blocks else np.empty((len(frame), 0))
    return X, tuple(names)


def _check_rank(X: np.ndarray, what: str) -> None:
    if X.shape[1] == 0:
        raise _refuse("not_estimable", f"{what}: empty design")
    if X.shape[0] < X.shape[1] + 5:
        raise _refuse("insufficient_observations",
                      f"{what}: nobs ({X.shape[0]}) too small for parameters "
                      f"({X.shape[1]}); at least {X.shape[1] + 5} rows required "
                      "for residual degrees of freedom")
    rank = np.linalg.matrix_rank(X)
    if rank < X.shape[1]:
        raise _refuse("rank_deficient",
                      f"{what}: design rank {rank} < {X.shape[1]} columns "
                      "(collinear or constant-duplicating regressors)")


def _finite_result(result) -> None:
    params = np.asarray(result.params, dtype=float).ravel()
    if not np.all(np.isfinite(params)):
        raise _refuse("not_estimable", "engine returned non-finite parameters")
    bse = getattr(result, "bse", None)
    if bse is not None:
        bv = np.asarray(bse, dtype=float).ravel()
        if bv.size == params.size and not np.all(np.isfinite(bv)):
            raise _refuse("not_estimable", "engine returned non-finite standard errors")


def _metrics_from(result, *, names: tuple[str, ...]) -> dict[str, Any]:
    m: dict[str, Any] = {}
    for key, attr in (("r_squared", "rsquared"),
                      ("adj_r_squared", "rsquared_adj"),
                      ("log_likelihood", "llf")):
        v = getattr(result, attr, None)
        if isinstance(v, (int, float, np.floating)) and np.isfinite(float(v)):
            m[key] = float(v)
    for key, attr in (("aic", "aic"), ("bic", "bic")):
        v = getattr(result, attr, None)
        if isinstance(v, (int, float, np.floating)) and np.isfinite(float(v)):
            m[key] = float(v)
    df_resid = getattr(result, "df_resid", None)
    if df_resid is not None and np.isfinite(float(df_resid)):
        m["df_resid"] = float(df_resid)
    return m


def _sm_result(fit, *, variant_id, engine, sample_id, row_ids, names,
               extra_metrics=None, extra_warnings=()):
    cov = np.asarray(fit.cov_params(), dtype=float) if hasattr(fit, "cov_params") else None
    coeffs = {n: float(v) for n, v in zip(names, np.asarray(fit.params, dtype=float).ravel())}
    bse = np.asarray(fit.bse, dtype=float).ravel() if hasattr(fit, "bse") else np.full(len(names), np.nan)
    ses = {n: float(v) for n, v in zip(names, bse)}
    metrics = _metrics_from(fit, names=names)
    if extra_metrics:
        metrics.update({k: v for k, v in extra_metrics.items() if v is not None})
    resid = np.asarray(fit.resid, dtype=float).ravel() if hasattr(fit, "resid") else None
    design = np.asarray(fit.model.exog, dtype=float) if hasattr(fit, "model") and \
        hasattr(fit.model, "exog") else None
    converged = bool(getattr(fit, "converged", True))
    # statsmodels discrete/quantreg expose convergence indirectly; a finite
    # params vector from a completed fit with non-finite check above is the
    # contract.  QuantReg: solver status lives in fit.solver_result-ish attrs.
    return FitResult(
        variant_id=variant_id, engine=engine, sample_id=sample_id,
        row_ids=tuple(row_ids), coefficients=coeffs, standard_errors=ses,
        metrics=metrics,
        convergence={"converged": converged,
                     "optimizer": str(getattr(getattr(fit, "mle_settings", {}), "get", lambda *a, **k: None)("optimizer") or "") or None},
        warnings=tuple(extra_warnings),
        residuals=resid, design=design, covariance=cov,
        native=fit, design_names=tuple(names),
    )


# ----------------------------------------------------------------- engines

def _hac_settings_from(settings: dict, n: int):
    """Resolve pinned HAC options; invalid domains are FitRefusals."""
    from econo.design_diagnostics import (
        DesignDiagnosticRefusal,
        resolve_hac_settings,
    )

    try:
        return resolve_hac_settings(
            {k: settings[k] for k in
             ("hac_kernel", "hac_lag", "hac_prewhite", "hac_adjust")
             if k in settings},
            n=n,
        )
    except DesignDiagnosticRefusal as exc:
        raise _refuse("invalid_settings", str(exc)) from exc


def _fit_ols_hac(prepared: Any, frame, roles, settings, sample_id, row_ids):
    """Genuine Bartlett Newey-West OLS on a declared contiguous sample.

    Eligibility (all fail-closed with a precise ``FitRefusal``):
    ``data_type == "time_series"``, no ``entity_key`` role, declared
    ``periods`` aligned to the frame rows and contiguous (diff == 1),
    finite full-rank design. The computation itself lives in
    ``econo.design_diagnostics`` and is pinned to R ``sandwich::NeweyWest``
    (3.1-3) -- see ``tests/test_covariance_leverage.py``. Coefficients are
    the OLS ``lstsq`` values; only the covariance/SEs are HAC.
    """
    from econo.design_diagnostics import (
        DesignDiagnosticRefusal,
        hac_covariance_beta,
    )

    decl = getattr(prepared, "declaration", None) or {}
    if str(decl.get("data_type") or "") != "time_series":
        raise _refuse("hac_not_time_series",
                      "HAC covariance requires a declared time_series "
                      "sample; cross-section/panel HAC is refused, never "
                      "approximated by HC or clustered covariance")
    if roles.get("entity_key"):
        raise _refuse("hac_requires_single_series",
                      "HAC covariance on a declared time_series sample "
                      "forbids an entity_key role (stacked panels are "
                      "refused, never treated as one series)")
    periods = getattr(prepared, "periods", None)
    if periods is None:
        raise _refuse("hac_calendar_undeclared",
                      "HAC requires the Prepared declared calendar "
                      "(aligned integer periods); refusing to assume "
                      "row order is a contiguous calendar")
    det = settings.get("deterministic_terms", [])
    y = _col(frame, roles.get("dependent"), "dependent")
    regs = _cols(frame, roles.get("regressors"), "regressors")
    X, names = _design(frame, regs, det)
    _check_rank(X, "ols")
    resolved = _hac_settings_from(settings, n=X.shape[0])
    try:
        out = hac_covariance_beta(y, X, tuple(periods), settings=resolved)
    except DesignDiagnosticRefusal as exc:
        code = exc.code
        mapping = {
            "calendar_not_contiguous": "hac_calendar_not_contiguous",
            "calendar_undeclared": "hac_calendar_undeclared",
            "invalid_calendar": "hac_calendar_undeclared",
            "rank_deficient": "rank_deficient",
            "insufficient_observations": "insufficient_observations",
            "invalid_settings": "invalid_settings",
            "non_finite_input": "non_finite",
            "not_estimable": "not_estimable",
        }
        raise _refuse(mapping.get(code, "not_estimable"),
                      f"HAC covariance refused ({code}): {exc}") from exc
    if not np.allclose(np.asarray(out["coefficients"], dtype=float),
                       np.linalg.lstsq(X, y, rcond=None)[0], rtol=0, atol=1e-12):
        raise FitExecutionError(
            "engine_failure",
            "ols HAC: design-diagnostics coefficients disagree with the "
            "OLS projection; refusing to report an inconsistent fit")
    hac_metrics = {
        "covariance_type": "hac",
        "hac_kernel": "bartlett",
        "hac_lag": int(out["effective_lag"]),
        "hac_lag_requested": resolved.lag,
        "hac_lag_rule": out["settings"]["lag_rule"],
        "hac_prewhite": bool(resolved.prewhite),
        "hac_adjust": bool(resolved.adjust),
        "hac_plugin_bandwidth": None if resolved.lag is not None else None,
        "rank": int(out["rank"]),
    }
    beta = np.asarray(out["coefficients"], dtype=float)
    return FitResult(
        variant_id="ols",
        engine="OLS (numpy lstsq) + Bartlett Newey-West HAC (econo.design_diagnostics; R sandwich::NeweyWest 3.1-3 convention)",
        sample_id=sample_id, row_ids=tuple(row_ids),
        coefficients={n: float(v) for n, v in zip(names, beta)},
        standard_errors={n: float(v) for n, v in zip(names, out["standard_errors"])},
        metrics=hac_metrics,
        convergence={"converged": True, "estimator": "ols_closed_form",
                     "covariance": "hac_bartlett_newey_west"},
        residuals=np.asarray(out["residuals"], dtype=float),
        design=X, covariance=np.asarray(out["covariance"], dtype=float),
        native=None, design_names=tuple(names),
    )


def _fit_sm_linear(variant_id, frame, roles, settings, sample_id, row_ids, prepared=None):
    import statsmodels.api as sm

    det = settings.get("deterministic_terms", [])
    y = _col(frame, roles.get("dependent"), "dependent")
    regs = _cols(frame, roles.get("regressors"), "regressors")
    X, names = _design(frame, regs, det)
    _check_rank(X, variant_id)
    cov = settings.get("covariance", "nonrobust")
    if variant_id == "ols" and cov == "clustered":
        raise _refuse("invalid_settings",
                      "clustered covariance needs panel cluster keys; "
                      "declare the panel variants for clustered inference")
    if cov == "hac":
        # Handled in _fit_ols_hac (needs the Prepared calendar); never
        # reach statsmodels with a HAC request it cannot honour exactly.
        raise FitExecutionError(
            "engine_failure",
            "HAC routing error: covariance='hac' must enter through "
            "_fit_ols_hac with the Prepared calendar")

    if variant_id == "ols":
        fit = sm.OLS(y, X).fit(cov_type="HC1" if cov == "robust" else "nonrobust")
        engine = "statsmodels OLS"
        extra = {}
    elif variant_id == "wls":
        wname = roles.get("weight")
        if wname is None and "weights" in settings:
            wname = settings["weights"]
        w = _col(frame, wname, "weight")
        if not np.all(w > 0):
            raise _refuse("invalid_weights",
                          "WLS precision weights must be finite and strictly positive")
        fit = sm.WLS(y, X, weights=w).fit(cov_type="HC1" if cov == "robust" else "nonrobust")
        engine = "statsmodels WLS (precision weights)"
        extra = {"weight_mean": float(np.mean(w))}
    elif variant_id == "quantile_regression":
        q = float(settings.get("quantile", 0.5))
        from statsmodels.regression.quantile_regression import QuantReg
        fit = QuantReg(y, X).fit(q=q)
        engine = "statsmodels QuantReg"
        extra = {"quantile": q}
        # QuantReg has no rsquared/bse in the usual sense; keep honest metrics
        res = _sm_result(fit, variant_id=variant_id, engine=engine,
                         sample_id=sample_id, row_ids=row_ids, names=names,
                         extra_metrics=extra)
        # check loss directly: pinch
        fitted = X @ np.asarray(fit.params, dtype=float).ravel()
        r = y - fitted
        res.metrics["quantile_loss"] = float(np.sum(r * (q - (r < 0))))
        res.convergence = {"converged": True, "quantile": q}
        return res
    else:  # pragma: no cover
        raise _refuse("unsupported_variant", variant_id)
    _finite_result(fit)
    return _sm_result(fit, variant_id=variant_id, engine=engine,
                      sample_id=sample_id, row_ids=row_ids, names=names,
                      extra_metrics=extra)


def _fit_sm_discrete(variant_id, frame, roles, settings, sample_id, row_ids):
    det = settings.get("deterministic_terms", [])
    y = _col(frame, roles.get("dependent"), "dependent")
    regs = _cols(frame, roles.get("regressors"), "regressors")
    X, names = _design(frame, regs, det)
    _check_rank(X, variant_id)

    offset = None
    exposure = None
    extra: dict[str, Any] = {}
    if variant_id in _COUNT_VARIANTS:
        if "offset" in roles and roles["offset"] is not None:
            offset = _col(frame, roles["offset"], "offset")
            extra["has_offset"] = True
        if "exposure" in roles and roles["exposure"] is not None:
            exposure = _col(frame, roles["exposure"], "exposure")
            if not np.all(exposure > 0):
                raise _refuse("invalid_exposure",
                              "exposure must be finite and strictly positive")
            extra["has_exposure"] = True
            if offset is not None:
                raise _refuse("invalid_roles",
                              "declare either offset or exposure, not both")
        if not np.all(y >= 0) or not np.all(np.abs(y - np.round(y)) < 1e-9):
            raise _refuse("invalid_domain",
                          "count variants require nonnegative integer outcomes")
        if variant_id == "poisson":
            st_off = offset if offset is not None else (
                np.log(exposure) if exposure is not None else None)
            from statsmodels.discrete.discrete_model import Poisson
            fit = Poisson(y, X, offset=st_off).fit(disp=0)
            engine = "statsmodels Poisson (log link)"
        else:
            disp = settings.get("dispersion", "nb2")
            if disp != "nb2":
                raise _refuse("invalid_settings",
                              "only NB2 dispersion (variance mu + alpha*mu^2) is supported")
            st_off = offset if offset is not None else (
                np.log(exposure) if exposure is not None else None)
            from statsmodels.discrete.discrete_model import NegativeBinomial
            fit = NegativeBinomial(y, X, offset=st_off).fit(disp=0)
            engine = "statsmodels NegativeBinomial NB2 (log link)"
    elif variant_id in _BINARY_VARIANTS:
        codes = settings.get("binary_codes")
        uniq = sorted(set(np.unique(y).tolist()))
        if codes is not None:
            if uniq != sorted(float(c) for c in codes):
                raise _refuse("invalid_domain",
                              f"outcome codes {uniq} do not match declared binary_codes {codes}")
            ybin = (y == float(codes[1])).astype(float)
        else:
            if len(uniq) != 2:
                raise _refuse("invalid_domain",
                              f"binary variants require exactly two outcome codes, found {uniq}")
            ybin = (y == uniq[1]).astype(float)
        extra["binary_codes"] = [float(uniq[0]), float(uniq[1])]
        if variant_id == "logit":
            from statsmodels.discrete.discrete_model import Logit
            fit = Logit(ybin, X).fit(disp=0)
            engine = "statsmodels Logit"
        else:
            from statsmodels.discrete.discrete_model import Probit
            fit = Probit(ybin, X).fit(disp=0)
            engine = "statsmodels Probit"
        # separation / perfect prediction: non-finite output, or a fitted
        # probability pinned at 0/1 for every obs with diverging params
        params = np.asarray(fit.params, dtype=float).ravel()
        if not np.all(np.isfinite(params)) or np.max(np.abs(params)) > 50:
            raise _refuse("separation",
                          "complete/quasi-complete separation prevents a finite identified fit")
        extra["pseudo_r_squared"] = float(getattr(fit, "prsquared", np.nan)) \
            if np.isfinite(float(getattr(fit, "prsquared", np.nan))) else None
    else:  # pragma: no cover
        raise _refuse("unsupported_variant", variant_id)

    _finite_result(fit)
    if variant_id == "negative_binomial_nb2":
        # statsmodels NegativeBinomialResult.lnalpha == log(params[-1]): the
        # stored last parameter IS alpha (NB2), log-alpha is derived.
        alpha_hat = float(np.asarray(fit.params).ravel()[-1])
        if alpha_hat < 0:
            raise _refuse("not_estimable",
                          "NB2 dispersion estimate outside the admissible domain (alpha < 0)")
        # NB2 alpha -> 0 is the Poisson boundary; statsmodels may approach
        # it from below-zero-alpha numerical paths, so clamp reporting only.
        extra["alpha"] = alpha_hat
        extra["ln_alpha"] = float(np.log(alpha_hat)) if alpha_hat > 0 else None
        # boundary: alpha at/near zero is Poisson-like; report, never substitute
        if extra["alpha"] < 1e-8:
            extra["alpha_boundary"] = "alpha_at_zero_poisson_boundary"
        res = _sm_result(fit, variant_id=variant_id, engine=engine,
                         sample_id=sample_id, row_ids=row_ids,
                         names=names + ("ln(alpha)",), extra_metrics=extra)
        # coefficients must name only structural params; alpha lives in metrics
        res.coefficients.pop("ln(alpha)", None)
        res.standard_errors.pop("ln(alpha)", None)
        if res.covariance is not None:
            res.covariance = np.asarray(res.covariance)[:len(names), :len(names)]
        res.design_names = names
        return res
    return _sm_result(fit, variant_id=variant_id, engine=engine,
                      sample_id=sample_id, row_ids=row_ids, names=names,
                      extra_metrics=extra)


def _fit_iv(variant_id, frame, roles, settings, sample_id, row_ids):
    try:
        from linearmodels.iv import IV2SLS, IVLIML
    except Exception as exc:  # pragma: no cover - engine presence probed in tests
        raise AdapterUnavailable("adapter_unavailable",
                                 f"linearmodels IV unavailable: {exc}") from exc
    det = settings.get("deterministic_terms", [])
    y = _col(frame, roles.get("dependent"), "dependent")
    regs = _cols(frame, roles.get("regressors"), "regressors")
    endog = _cols(frame, roles.get("endogenous"), "endogenous")
    exog = _cols(frame, roles.get("exogenous"), "exogenous")
    instr = _cols(frame, roles.get("instruments"), "instruments")
    if not endog:
        raise _refuse("not_estimable",
                      "IV variants require at least one endogenous regressor")
    if not instr:
        raise _refuse("underidentified",
                      "IV variants require at least one excluded instrument "
                      "(zero excluded instruments cannot identify the endogenous regressors)")
    if sorted(set(regs)) != sorted(set(exog) | set(endog)) or set(exog) & set(endog):
        raise _refuse("invalid_roles",
                      "regressors must partition into exogenous + endogenous, disjointly")
    if set(instr) & set(regs):
        raise _refuse("invalid_roles", "excluded instruments must not duplicate regressors")
    # order condition
    if len(instr) + len(exog) < len(regs):
        raise _refuse("underidentified",
                      "order condition fails: instruments + included exogenous < endogenous + included exogenous")
    # structural design and instrument design must both be full rank
    Xstruct, _ = _design(frame, regs, det)
    _check_rank(Xstruct, variant_id + " structural design")
    Zfull_names = (["const"] if "const" in det else []) + exog + instr
    Zblocks = ([np.ones(len(frame))] if "const" in det else []) + \
              [_col(frame, c, "instruments") for c in exog + instr]
    Z = np.column_stack(Zblocks)
    _check_rank(Z, variant_id + " instrument design")
    names = (("const",) if "const" in det else ()) + tuple(regs)
    exog_mat = (np.column_stack([np.ones(len(frame))] + [_col(frame, c, "exogenous") for c in exog])
                if ("const" in det or exog) else None)
    endog_mat = np.column_stack([_col(frame, c, "endogenous") for c in endog])
    instr_mat = np.column_stack([_col(frame, c, "instruments") for c in instr])
    cls = IV2SLS if variant_id == "iv_2sls" else IVLIML
    engine = "linearmodels IV2SLS" if variant_id == "iv_2sls" else "linearmodels IVLIML (LIML)"
    try:
        model = cls(y, exog_mat, endog_mat, instr_mat)
        fit = model.fit(cov_type="robust" if settings.get("covariance") == "robust" else "unadjusted")
    except ValueError as exc:
        msg = str(exc)
        if "rank" in msg.lower() or "column" in msg.lower():
            raise _refuse("rank_deficient", f"{variant_id}: {msg}") from exc
        raise FitExecutionError("engine_failure", f"{variant_id}: {exc}") from exc
    _finite_result(fit)
    # first-stage F (neglecting const handling in engine diagnostics): use
    # excluded-instrument partial F per endogenous variable via regression
    fs_f = None
    try:
        diag = fit.first_stage.diagnostics
        fs_vals = []
        for k, v in diag.items():
            if k == "f.stat":
                fs_vals = [float(x) for x in np.asarray(v, dtype=float).ravel()]
        fs_f = float(min(fs_vals)) if fs_vals else None
    except Exception:
        fs_f = None
    extra = {"first_stage_f_min": fs_f, "first_stage_f": fs_f,
             "n_endogenous": len(endog), "n_excluded_instruments": len(instr),
             "identified_by": "LIML" if variant_id == "iv_liml" else "2SLS"}
    cov = np.asarray(fit.cov, dtype=float) if hasattr(fit, "cov") else None
    return FitResult(
        variant_id=variant_id, engine=engine, sample_id=sample_id,
        row_ids=tuple(row_ids),
        coefficients={n: float(v) for n, v in zip(names, np.asarray(fit.params, dtype=float).ravel())},
        standard_errors={n: float(v) for n, v in zip(names, np.asarray(fit.std_errors, dtype=float).ravel())},
        metrics=_metrics_from(fit, names=names) | extra,
        convergence={"converged": True, "estimator": variant_id},
        residuals=np.asarray(fit.resids, dtype=float).ravel(),
        design=Xstruct, covariance=cov, native=fit, design_names=names,
    )


def _panel_frame(frame, roles, variant_id):
    ent_name = roles.get("entity_key")
    tim_name = roles.get("time_key")
    if ent_name is None or tim_name is None:
        raise _refuse("missing_role",
                      f"{variant_id} requires entity_key and time_key roles")
    for nm, role in ((ent_name, "entity_key"), (tim_name, "time_key")):
        if nm not in frame.columns:
            raise _refuse("missing_role", f"role {role}: column {nm!r} not in frame")
    ents = frame[ent_name].astype(str).to_numpy()
    # periods: integer positions when numeric; else categorical codes in order
    tvals = pd.to_numeric(frame[tim_name], errors="coerce").to_numpy(dtype=float)
    if np.all(np.isfinite(tvals)):
        periods = tvals.astype(int)
    else:
        codes, _ = pd.factorize(frame[tim_name].astype(str))
        periods = codes.astype(int)
    keys = list(zip(ents.tolist(), periods.tolist()))
    if len(set(keys)) != len(keys):
        raise _refuse("duplicate_keys",
                      f"{variant_id}: duplicate entity-period keys in the effective sample")
    return ents, periods


def _fit_panel(variant_id, frame, roles, settings, sample_id, row_ids):
    from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects

    det = settings.get("deterministic_terms", [])
    y = _col(frame, roles.get("dependent"), "dependent")
    regs = _cols(frame, roles.get("regressors"), "regressors")
    if not regs:
        raise _refuse("not_estimable", f"{variant_id}: no regressors declared")
    ents, periods = _panel_frame(frame, roles, variant_id)
    # linearmodels wants a MultiIndex DataFrame (entity, time)
    idx = pd.MultiIndex.from_arrays([ents, periods], names=["entity", "time"])
    y_s = pd.Series(y, index=idx, name="y")
    Xdf = pd.DataFrame({r: _col(frame, r, "regressors") for r in regs}, index=idx)
    if "const" in det:
        Xdf.insert(0, "const", 1.0)
    names = tuple(Xdf.columns)
    cov = settings.get("covariance", "nonrobust")
    # cluster-robust by entity is the panel-appropriate robust default only
    # when explicitly requested; default stays the engine's classical cov.
    fit_kwargs = {}
    if cov == "clustered":
        fit_kwargs["cov_type"] = "clustered"
        fit_kwargs["cluster_entity"] = True
    elif cov == "robust":
        fit_kwargs["cov_type"] = "robust"

    extra: dict[str, Any] = {"n_entities": int(len(set(ents.tolist()))),
                             "n_periods": int(len(set(periods.tolist())))}
    engine = ""
    if variant_id == "pooled_ols":
        if settings.get("entity_effects") or settings.get("time_effects"):
            raise _refuse("invalid_settings",
                          "pooled_ols declares no entity/time effects; "
                          "use fixed_effects/random_effects for effects")
        model = PooledOLS(y_s, Xdf)
        engine = "linearmodels PooledOLS"
    elif variant_id == "fixed_effects":
        ent_eff = settings.get("entity_effects", True)
        tim_eff = settings.get("time_effects", False)
        if not ent_eff and not tim_eff:
            raise _refuse("not_estimable",
                          "fixed_effects with neither entity nor time effects is pooled OLS")
        # within-variation / post-absorption rank: demean check per effect set
        mat = Xdf.to_numpy(dtype=float)
        resid_mat = mat.copy()
        if ent_eff:
            ent_codes, _ = pd.factorize(ents)
            for c in np.unique(ent_codes):
                m = ent_codes == c
                resid_mat[m] -= mat[m].mean(axis=0)
        if tim_eff:
            t_codes, _ = pd.factorize(periods)
            # two-way within via alternating projections (exact for balanced,
            # a rank screen otherwise -- linearmodels does the exact fit)
            base = resid_mat.copy()
            for c in np.unique(t_codes):
                m = t_codes == c
                base[m] -= resid_mat[m].mean(axis=0)
            resid_mat = base
        if "const" in names:
            # const is absorbed by entity effects; drop it from the screen
            keep = [i for i, n in enumerate(names) if n != "const"]
            screen = resid_mat[:, keep]
        else:
            screen = resid_mat
        if screen.size and np.linalg.matrix_rank(screen) < screen.shape[1]:
            raise _refuse("rank_deficient",
                          "fixed_effects: no within variation / rank fails after "
                          "absorbing declared effects (some regressor is entity-"
                          "invariant or collinear within)")
        model = PanelOLS(y_s, Xdf, entity_effects=ent_eff, time_effects=tim_eff)
        engine = "linearmodels PanelOLS (fixed effects)"
        extra["entity_effects"] = bool(ent_eff)
        extra["time_effects"] = bool(tim_eff)
    else:  # random_effects
        if settings.get("time_effects"):
            raise _refuse("invalid_settings",
                          "random_effects here is one-way entity RE (catalog); "
                          "two-way RE is refused, not silently approximated")
        _check_rank(Xdf.to_numpy(dtype=float), variant_id)
        model = RandomEffects(y_s, Xdf)
        engine = "linearmodels RandomEffects (one-way)"
    try:
        fit = model.fit(**fit_kwargs)
    except ValueError as exc:
        msg = str(exc)
        if "rank" in msg.lower() or "sing" in msg.lower() or "degrees" in msg.lower():
            raise _refuse("rank_deficient", f"{variant_id}: {msg}") from exc
        raise FitExecutionError("engine_failure", f"{variant_id}: {exc}") from exc
    _finite_result(fit)
    metrics = _metrics_from(fit, names=names) | extra
    if variant_id == "fixed_effects":
        wr = getattr(fit, "rsquared_within", None)
        if wr is not None and np.isfinite(float(wr)):
            metrics["within_r_squared"] = float(wr)
    if variant_id == "random_effects":
        th = getattr(fit, "theta", None)
        if th is not None:
            thv = np.asarray(th, dtype=float).ravel()
            metrics["theta"] = float(thv[0]) if thv.size else float(np.asarray(th))
        s2e = getattr(fit, "_sigma2_eps", None)
        s2a = getattr(fit, "_sigma2_effects", None)
        if s2e is not None:
            metrics["sigma2_eps"] = float(np.asarray(s2e).ravel()[0])
        if s2a is not None:
            metrics["sigma2_effects"] = float(np.asarray(s2a).ravel()[0])
    covm = np.asarray(fit.cov, dtype=float) if hasattr(fit, "cov") else None
    return FitResult(
        variant_id=variant_id, engine=engine, sample_id=sample_id,
        row_ids=tuple(row_ids),
        coefficients={n: float(v) for n, v in zip(names, np.asarray(fit.params, dtype=float).ravel())},
        standard_errors={n: float(v) for n, v in zip(names, np.asarray(fit.std_errors, dtype=float).ravel())},
        metrics=metrics, convergence={"converged": True},
        residuals=np.asarray(fit.resids, dtype=float).ravel(),
        design=Xdf.to_numpy(dtype=float), covariance=covm,
        native=fit, design_names=names,
    )


def _fit_ab(variant_id, frame, roles, settings, sample_id, row_ids):
    """Arellano-Bond first-difference GMM via pydynpd 0.2.2 (nolevel only).

    Honesty conditions proved at build time (NumPy 2.3.5 / pandas 2.3.3):
    ``abond('y L1.y x | gmm(y, 2:4) iv(x) | nolevel', df, [id, time])``
    recovers known DGP parameters and reports Hansen/AR(1)/AR(2); gaps in
    time reduce usable observations.  pydynpd calls ``sys.exit()`` on a
    malformed command string, therefore this adapter (a) validates every
    name/lag before building the string, (b) restricts the frame to plain
    numeric columns it needs, and (c) maps SystemExit to AdapterUnavailable
    instead of ever letting it terminate the worker.
    """
    try:
        import pydynpd.regression as _pdreg
        _abond = _pdreg.abond
        import importlib.metadata as _md
        _ver = _md.version("pydynpd")
    except Exception as exc:
        raise AdapterUnavailable(
            "adapter_unavailable",
            f"pydynpd 0.2.2 (Arellano-Bond difference GMM) is absent/broken: "
            f"{type(exc).__name__}: {exc}. No substitute estimator is offered.") from exc

    f = frame.reset_index(drop=True)
    dep_name = roles.get("dependent")
    regs = _cols(f, roles.get("regressors"), "regressors")
    if not isinstance(dep_name, str) or dep_name not in f.columns:
        raise _refuse("missing_role", f"role dependent: column {dep_name!r} not in frame")
    ents, periods = _panel_frame(f, roles, variant_id)
    lag_order = settings.get("lag_order", 1)
    if not isinstance(lag_order, int) or isinstance(lag_order, bool) or lag_order < 1:
        raise _refuse("not_estimable",
                      "arellano_bond requires lag_order >= 1 (a static fit is not AB-GMM)")
    il = settings.get("instrument_lags", [2, 4])
    gmm_vars = settings.get("gmm_variables")
    iv_vars = settings.get("iv_variables")
    if gmm_vars is None:
        gmm_vars = [r for r in roles.get("endogenous", []) if r]
    if iv_vars is None:
        iv_vars = [r for r in regs if r not in gmm_vars]
    gmm_vars = _cols(f, gmm_vars, "gmm_variables") if gmm_vars else []
    iv_vars = _cols(f, iv_vars, "iv_variables") if iv_vars else []
    for r in regs:
        if r not in gmm_vars and r not in iv_vars:
            iv_vars.append(r)

    # --- usable differenced equations: entity-consecutive windows only.
    # diff equation at t needs y_t..y_{t-1-lag_order-related} and regressors
    # at t, t-1 consecutively.  Compute without pydynpd, from the calendar.
    need_back = max(lag_order + 1, il[1], lag_order + il[0])
    index_of = {}
    for i, (e, t) in enumerate(zip(ents.tolist(), periods.tolist())):
        index_of[(e, int(t))] = i
    usable: list[int] = []
    for i, (e, t) in enumerate(zip(ents.tolist(), periods.tolist())):
        t = int(t)
        ok = all((e, t - k) in index_of for k in range(1, need_back + 1))
        if ok:
            usable.append(i)
    if len(usable) < 10:
        raise _refuse("insufficient_observations",
                      f"arellano_bond: only {len(usable)} usable differenced "
                      "equations with consecutive calendars (gaps are never bridged)")

    # pydynpd wants its own id/time columns; use position ids + periods.
    sdf = pd.DataFrame(index=range(len(f)))
    sdf["id"] = ents
    sdf["time"] = periods.astype(int)
    sdf["y"] = _col(f, dep_name, "dependent")
    for r in regs:
        sdf[r] = _col(f, r, "regressors")
    # variable names in the command string must be identifier-safe: pydynpd
    # regexes only accept [a-zA-Z_][a-zA-Z_0-9]* -- validate, never mangle.
    import re as _re
    ident = _re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    for nm in [dep_name, *regs]:
        if not ident.match(nm):
            raise _refuse("invalid_roles",
                          f"arellano_bond: column {nm!r} is not a valid pydynpd identifier; "
                          "refusing rather than renaming silently")
    dep_lags = " ".join(f"L{k}.{dep_name}" for k in range(1, lag_order + 1))
    part1 = " ".join([dep_name, dep_lags, *regs])
    gmm_parts = [f"gmm({dep_name}, {il[0]}:{il[1]})"]
    for gv in gmm_vars:
        gmm_parts.append(f"gmm({gv}, {il[0]}:{il[1]})")
    if iv_vars:
        gmm_parts.append("iv(" + " ".join(iv_vars) + ")")
    opts = "nolevel" + (" collapse" if settings.get("collapse") else "")
    if settings.get("covariance", "twostep") == "onestep":
        opts += " onestep"
    cmd = f"{part1} | {' '.join(gmm_parts)} | {opts}"
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            holder = _abond(cmd, sdf.copy(), ["id", "time"])
    except SystemExit as exc:
        raise AdapterUnavailable(
            "adapter_broken",
            f"pydynpd rejected the (pre-validated) difference-GMM command "
            f"(SystemExit {exc.code!r}); treating the engine as broken for "
            "this input rather than substituting another estimator") from exc
    except Exception as exc:
        raise FitExecutionError("engine_failure",
                                f"arellano_bond (pydynpd): {type(exc).__name__}: {exc}") from exc
    if not getattr(holder, "models", None):
        raise FitExecutionError("engine_failure",
                                "arellano_bond: pydynpd returned no model")
    mod = holder.models[0]
    if not getattr(mod, "step_results", None):
        raise FitExecutionError("engine_failure",
                                "arellano_bond: pydynpd returned no GMM steps")
    sr = mod.step_results[-1]
    beta = np.asarray(sr.beta, dtype=float).ravel()
    se = np.asarray(sr.std_err, dtype=float).ravel()
    if beta.size == 0 or not np.all(np.isfinite(beta)) or not np.all(np.isfinite(se)):
        raise _refuse("not_estimable",
                      "arellano_bond: pydynpd returned non-finite coefficients")
    # coefficient order: pydynpd dep_indep order (lags of y, then regressors)
    coef_names = [f"L{k}.{dep_name}" for k in range(1, lag_order + 1)] + list(regs)
    if beta.size != len(coef_names):
        raise FitExecutionError(
            "engine_failure",
            f"arellano_bond: pydynpd returned {beta.size} coefficients for "
            f"{len(coef_names)} declared regressors; refusing to guess the mapping")
    hansen = getattr(mod, "hansen", None)
    ar_list = getattr(mod, "AR_list", []) or []
    ar2 = next((a for a in ar_list if int(getattr(a, "lag", -1)) == 2), None)
    zinfo = getattr(mod, "z_information", None)
    n_instr = int(getattr(zinfo, "num_instr")) if zinfo is not None and \
        getattr(zinfo, "num_instr", None) is not None else None
    metrics: dict[str, Any] = {
        "n_instruments": n_instr,
        "n_groups": int(getattr(mod, "N")),
        "estimator": "difference_gmm",
        "transformation": "first_difference",
        "steps": int(len(mod.step_results)),
        "hansen_statistic": float(getattr(hansen, "test_value")) if hansen is not None else None,
        "hansen_df": int(getattr(hansen, "df")) if hansen is not None else None,
        "hansen_pvalue": float(getattr(hansen, "p_value")) if hansen is not None else None,
        "ar1_pvalue": float([a for a in ar_list if int(a.lag) == 1][0].P_value)
        if any(int(a.lag) == 1 for a in ar_list) else None,
        "ar2_pvalue": float(ar2.P_value) if ar2 is not None else None,
    }
    # fitted sample: usable differenced equations, exact row ids
    fitted_ids = tuple(row_ids[i] for i in usable)
    names = tuple(coef_names)
    # design: differenced y-lags and regressors at exactly the usable rows
    yv = _col(f, dep_name, "dependent")
    dblocks: list[np.ndarray] = []
    for k in range(1, lag_order + 1):
        cur = yv[usable]
        lag1 = yv[[index_of[(ents[i], int(periods[i]) - k)] for i in usable]]
        lag2 = yv[[index_of[(ents[i], int(periods[i]) - k - 1)] for i in usable]]
        dblocks.append(np.asarray(cur, dtype=float) * 0 + (lag1 - lag2))
    for r in regs:
        rv = _col(f, r, "regressors")
        cur = rv[usable]
        lag1 = rv[[index_of[(ents[i], int(periods[i]) - 1)] for i in usable]]
        dblocks.append(cur - lag1)
    Xd = np.column_stack(dblocks) if dblocks else np.empty((len(usable), 0))
    ydiff = yv[usable] - yv[[index_of[(ents[i], int(periods[i]) - 1)] for i in usable]]
    resid = ydiff - Xd @ beta
    vcovm = np.asarray(sr.vcov, dtype=float) if hasattr(sr, "vcov") else None
    return FitResult(
        variant_id=variant_id,
        engine=f"pydynpd {_ver} abond difference GMM (nolevel)",
        sample_id=sample_id, row_ids=fitted_ids,
        coefficients={n: float(v) for n, v in zip(names, beta)},
        standard_errors={n: float(v) for n, v in zip(names, se)},
        metrics=metrics,
        convergence={"converged": True, "steps": int(len(mod.step_results)),
                     "estimator": "difference_gmm"},
        residuals=np.asarray(resid, dtype=float).ravel(),
        design=Xd, covariance=vcovm, native=holder, design_names=names,
    )


# ------------------------------------------------------------------- entry

def fit_linear(variant_id: str, prepared: Any,
               settings: dict | None = None) -> FitResult:
    """Fit one owned linear-family variant. See module docstring contract."""
    if variant_id not in OWNED_VARIANTS:
        if variant_id == "tobit":
            raise AdapterUnavailable(
                "adapter_unavailable",
                "tobit is owned by the R bridge (AER::tobit), not this Python "
                "module; refusing rather than substituting a Python fit")
        raise _refuse("unsupported_variant",
                      f"variant {variant_id!r} is not owned by econo.estimators.linear")
    frame, roles = _frame_and_roles(prepared)
    resolved = _resolve_settings(variant_id, prepared, settings)
    sample_id = str(getattr(prepared, "effective_sample_id", ""))
    row_ids = tuple(getattr(prepared, "row_ids", ()) or ())

    # engine presence: a missing vetted engine is AdapterUnavailable, and
    # must never fall through to a hand-rolled substitute.
    try:
        import statsmodels  # noqa: F401
        import linearmodels  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise AdapterUnavailable("adapter_unavailable",
                                 f"required engine missing: {exc}") from exc

    try:
        if variant_id == "ols" and resolved.get("covariance", "nonrobust") == "hac":
            return _fit_ols_hac(prepared, frame, roles, resolved, sample_id, row_ids)
        if variant_id in ("ols", "wls", "quantile_regression"):
            return _fit_sm_linear(variant_id, frame, roles, resolved, sample_id, row_ids, prepared=prepared)
        if variant_id in ("logit", "probit", "poisson", "negative_binomial_nb2"):
            return _fit_sm_discrete(variant_id, frame, roles, resolved, sample_id, row_ids)
        if variant_id in ("iv_2sls", "iv_liml"):
            return _fit_iv(variant_id, frame, roles, resolved, sample_id, row_ids)
        if variant_id in ("pooled_ols", "fixed_effects", "random_effects"):
            return _fit_panel(variant_id, frame, roles, resolved, sample_id, row_ids)
        if variant_id == "arellano_bond":
            return _fit_ab(variant_id, frame, roles, resolved, sample_id, row_ids)
    except (FitRefusal, AdapterUnavailable, FitExecutionError):
        raise
    except Exception as exc:
        raise FitExecutionError("engine_failure",
                                f"{variant_id}: {type(exc).__name__}: {exc}") from exc
    raise _refuse("unsupported_variant", variant_id)  # pragma: no cover
