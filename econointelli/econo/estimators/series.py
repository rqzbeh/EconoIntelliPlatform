"""Time-series and volatility fits (leaf 1.6): econo.estimators.series.

Public seam: ``fit_series(variant_id, prepared, settings=None) -> FitResult``
(signature per module-interfaces amendment 2). ``settings`` defaults to the
variant declaration defaults below; when supplied it is the entire resolved
setting map. Invalid domains are refused (FitRefusal), never coerced; absent
adapter/runtime is AdapterUnavailable; unexpected engine failures are
FitExecutionError.

Owned variants (catalog 04): ar, ma, arma, arima, sarima (Gaussian state-space
via statsmodels SARIMAX); arch, garch, tarch, egarch, gjr_garch (via arch);
var, varx, svar, vecm (via statsmodels). ``structural_vecm`` belongs to the R
leaf and is refused here — never substituted by a reduced-form VECM/SVAR.

Shared likelihood/IC conventions (recorded in every FitResult.metrics):
- SARIMAX: Gaussian exact state-space loglikelihood from the engine (filter
  forecast-error variances F_t); aic=-2*llf+2k, bic=-2*llf+k*ln(n),
  hqic=-2*llf+2k*ln(ln(n)) with k = number of estimated parameters including
  sigma2. Residuals are one-step forecast errors resid_t = y_t - yhat_{t|t-1}
  (resid + fittedvalues == y exactly); standardized_residuals are
  resid_t/sqrt(F_t). sigma2 is the constant innovation variance parameter.
- arch: Gaussian or Student-t loglikelihood from resid_t/conditional_volatility
  (standardized residuals are resid/vol exactly);
  aic=-2*llf+2k, bic=-2*llf+k*ln(n) (hqic uses the same form; arch reports no
  hqic). nobs excludes AR-mean burn-in rows.
- VAR/VARX/SVAR: llf = -(n/2)(k*ln(2pi) + ln|Sigma_mle| + k) with
  Sigma_mle = resid'resid/n (statsmodels var_loglike). Information criteria are
  the Lutkepohl per-observation forms reported by statsmodels:
  aic=ln|Sigma_mle|+2*free_params/n, bic=ln|Sigma_mle|+ln(n)*free_params/n,
  hqic=ln|Sigma_mle|+2*ln(ln(n))*free_params/n, where
  free_params = lags*k^2 + k_exog*k (k_exog counts trend + exog columns).
  Stored covariance is the df-adjusted sigma_u = resid'resid/(n-q),
  q = number of regressors per equation (statsmodels VARResults.sigma_u).
- VECM: llf is the Johansen concentrated likelihood reported by statsmodels
  VECMResults.llf (Lutkepohl 7.2.20), NOT the Gaussian residual form; recorded
  as loglikelihood_convention="vecm_johansen_concentrated". ICs use the
  standard -2*llf+2k / -2*llf+k*ln(n) / -2*llf+2k*ln(ln(n)) forms with
  k = free parameters (alpha k*r, beta k*r-r(r+1)/2, gamma k*k*k_ar_diff,
  deterministics, exog coefficients, sigma k(k+1)/2). Stored covariance is
  sigma_u = resid'resid/n (MLE).

Prepared seam (structurally usable in unit tests): an object exposing
``frame`` (pandas DataFrame with typed numeric columns), ``row_ids`` (aligned
tuple), ``effective_sample_id`` (str) and ``periods`` (aligned integer
frequency positions or None). When ``periods`` is present it must be strictly
increasing by exactly 1 (contiguous calendar); gaps/duplicates/descent inside
the input are refused, never imputed or dropped. ``entities`` must be unset
(single-series/system adapters never fit stacked panels).
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np

from econo.estimators.fit_contract import (
    AdapterUnavailable,
    FitExecutionError,
    FitRefusal,
    FitResult,
)

__all__ = ["fit_series"]

_UNI = ("ar", "ma", "arma", "arima", "sarima")
_VOL = ("arch", "garch", "tarch", "egarch", "gjr_garch")
_MULTI = ("var", "varx", "svar", "vecm")
_OWNED = frozenset(_UNI + _VOL + _MULTI)

# Declaration defaults (used only when settings is None). Every consumer must
# validate even these: defaults are declarations, not trusted input.
_DEFAULTS: dict[str, dict[str, Any]] = {
    "ar": {"p": 1, "trend": "c"},
    "ma": {"q": 1, "trend": "c"},
    "arma": {"p": 1, "q": 1, "trend": "c"},
    "arima": {"p": 1, "d": 1, "q": 1, "trend": "n"},
    "sarima": {"p": 1, "d": 0, "q": 1, "P": 0, "D": 0, "Q": 1, "s": 4,
               "trend": "c"},
    "arch": {"p": 1, "o": 0, "q": 0, "mean": "constant", "dist": "normal"},
    "garch": {"p": 1, "o": 0, "q": 1, "mean": "constant", "dist": "normal"},
    "tarch": {"p": 1, "o": 1, "q": 1, "mean": "constant", "dist": "normal"},
    "egarch": {"p": 1, "o": 1, "q": 1, "mean": "constant", "dist": "normal"},
    "gjr_garch": {"p": 1, "o": 1, "q": 1, "mean": "constant", "dist": "normal"},
    "var": {"lags": 1, "trend": "c"},
    "varx": {"lags": 1, "trend": "c", "exog": None, "exog_lags": 0},
    "svar": {"lags": 1, "trend": "c", "svar_type": None, "A": None, "B": None},
    "vecm": {"k_ar_diff": 1, "coint_rank": 1, "deterministic": "co",
             "exog": None},
}

_TRENDS_STATE = ("n", "c", "t", "ct")
_TRENDS_VAR = ("c", "n", "ct")
_DET_VECM = ("n", "co", "ci", "lo", "li")
_MEANS_VOL = ("zero", "constant", "ar")
_DISTS_VOL = ("normal", "t")


def _refuse(code: str, msg: str) -> FitRefusal:
    return FitRefusal(code, msg)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite_floats(vals: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in vals.items():
        f = float(v)
        if not math.isfinite(f):
            raise FitExecutionError(
                "nonfinite_estimate",
                f"non-finite estimate for parameter {k!r}")
        out[str(k)] = f
    return out


def _check_keys(settings: dict, allowed: set[str], variant: str) -> None:
    extra = set(settings) - allowed
    if extra:
        raise _refuse("invalid_setting",
                      f"unknown settings for {variant}: {sorted(extra)}")


def _require_typed_int(settings: dict, key: str, variant: str,
                       lo: int | None = None, hi: int | None = None) -> int:
    v = settings.get(key)
    if not _is_int(v):
        raise _refuse("invalid_setting",
                      f"setting {key!r} for {variant} must be an integer, "
                      f"got {type(v).__name__}")
    if lo is not None and v < lo:
        raise _refuse("invalid_orders",
                      f"setting {key!r} for {variant} must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        raise _refuse("invalid_orders",
                      f"setting {key!r} for {variant} must be <= {hi}, got {v}")
    return int(v)


def _extract(prepared: Any, ncols_expected: str) -> tuple[Any, tuple[str, ...],
                                                          str, np.ndarray,
                                                          np.ndarray | None]:
    """Validate Prepared seam and return (frame, row_ids, sample_id, X, periods)."""
    frame = getattr(prepared, "frame", None)
    row_ids = getattr(prepared, "row_ids", None)
    sample_id = getattr(prepared, "effective_sample_id", None)
    entities = getattr(prepared, "entities", None)
    if frame is None or row_ids is None or not isinstance(sample_id, str) \
            or not sample_id:
        raise _refuse("invalid_prepared",
                      "prepared must expose frame, row_ids and "
                      "effective_sample_id")
    if entities is not None and len(set(entities)) > 1:
        raise _refuse("invalid_prepared",
                      "series adapters fit a single regular series/system; "
                      "stacked panel input refused")
    import pandas as pd
    if not isinstance(frame, pd.DataFrame):
        raise _refuse("invalid_prepared", "prepared.frame must be a DataFrame")
    if len(frame) != len(row_ids):
        raise _refuse("invalid_prepared",
                      "frame and row_ids are misaligned")
    if len(row_ids) == 0:
        raise _refuse("insufficient_observations", "prepared sample is empty")
    if len(set(row_ids)) != len(row_ids):
        raise _refuse("invalid_prepared", "duplicate row_ids in prepared sample")
    periods = getattr(prepared, "periods", None)
    parr = None
    if periods is not None:
        parr = np.asarray(periods, dtype=float)
        if parr.shape != (len(frame),) or not np.all(np.isfinite(parr)):
            raise _refuse("invalid_prepared",
                          "periods must be finite and aligned to frame rows")
        if not np.all(np.diff(parr) == 1):
            raise _refuse(
                "noncontiguous_calendar",
                "periods must be strictly increasing by exactly 1 "
                "(contiguous regular calendar); gaps, duplicates and "
                "descent are refused, never imputed or dropped")
    try:
        X = frame.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise _refuse("invalid_prepared",
                      f"prepared frame is not numeric: {exc}") from exc
    if not np.all(np.isfinite(X)):
        raise _refuse("noncontiguous_calendar",
                      "prepared frame contains non-finite values; "
                      "missing/non-finite rows are refused, never imputed "
                      "or dropped")
    return frame, tuple(str(r) for r in row_ids), sample_id, X, parr


def _single_series(frame: Any, X: np.ndarray, declared: str | None) -> tuple[Any, str]:
    import pandas as pd
    cols = list(frame.columns)
    if declared is not None:
        if declared not in cols:
            raise _refuse("invalid_prepared",
                          f"declared dependent column {declared!r} absent")
        return frame[declared], str(declared)
    if len(cols) != 1:
        raise _refuse("invalid_prepared",
                      "univariate variants require exactly one series column; "
                      "declare dependent=<column> to select from a wider frame")
    return frame[cols[0]], str(cols[0])


# --------------------------------------------------------------------------
# Univariate Gaussian state-space (statsmodels SARIMAX)
# --------------------------------------------------------------------------

def _resolve_uni(variant: str, settings: dict) -> dict[str, Any]:
    allowed = {"p", "d", "q", "P", "D", "Q", "s", "trend", "dependent",
               "enforce_stationarity", "enforce_invertibility", "maxiter"}
    _check_keys(settings, allowed, variant)
    out: dict[str, Any] = {}
    for k in ("p", "d", "q", "P", "D", "Q", "s"):
        if k in settings:
            out[k] = _require_typed_int(settings, k, variant)
    trend = settings.get("trend")
    if trend not in _TRENDS_STATE:
        raise _refuse("invalid_setting",
                      f"trend for {variant} must be one of {_TRENDS_STATE}, "
                      f"got {trend!r}")
    out["trend"] = trend
    dep = settings.get("dependent")
    if dep is not None and not isinstance(dep, str):
        raise _refuse("invalid_setting", "dependent must be a column name")
    out["dependent"] = dep
    for k in ("enforce_stationarity", "enforce_invertibility"):
        v = settings.get(k, True)
        if not isinstance(v, bool):
            raise _refuse("invalid_setting", f"{k} must be boolean")
        out[k] = v
    mi = settings.get("maxiter", 500)
    if not _is_int(mi) or mi <= 0:
        raise _refuse("invalid_setting", "maxiter must be a positive integer")
    out["maxiter"] = mi
    # Variant order/domain rules (catalog 04). Missing keys default to 0 for
    # this branch; the variant itself enforces which must be positive/active.
    p = out.get("p", 0); d = out.get("d", 0); q = out.get("q", 0)
    P = out.get("P", 0); D = out.get("D", 0); Q = out.get("Q", 0)
    s = out.get("s", 0)
    seasonal_active = (P > 0 or D > 0 or Q > 0)
    if variant == "ar":
        if p <= 0 or q != 0 or d != 0 or seasonal_active or s not in (0,):
            raise _refuse("invalid_orders",
                          "AR requires p>0, d=q=0 and no seasonal terms")
    elif variant == "ma":
        if q <= 0 or p != 0 or d != 0 or seasonal_active or s not in (0,):
            raise _refuse("invalid_orders",
                          "MA requires q>0, p=d=0 and no seasonal terms")
    elif variant == "arma":
        if p <= 0 or q <= 0 or d != 0 or seasonal_active or s not in (0,):
            raise _refuse("invalid_orders",
                          "ARMA requires p>0, q>0, d=0 and no seasonal terms")
    elif variant == "arima":
        if d < 1 or seasonal_active:
            raise _refuse("invalid_orders",
                          "ARIMA requires d>=1 and no seasonal terms "
                          "(use sarima for seasonal orders)")
        if s != 0:
            raise _refuse("invalid_orders",
                          "ARIMA must not declare a seasonal period")
    elif variant == "sarima":
        if s < 2:
            raise _refuse("invalid_orders",
                          "SARIMA requires seasonal period s>=2")
        if not seasonal_active:
            raise _refuse("invalid_orders",
                          "SARIMA requires at least one active seasonal term")
        if min(p, d, q, P, D, Q) < 0:
            raise _refuse("invalid_orders", "orders must be nonnegative")
    # trend compatibility with total differencing: SARIMAX eliminates trend
    # terms of order < d+D. 'c' (order 0) survives only when d+D <= 1 (drift
    # convention); 't' needs d+D <= 1 as well? Engine probe: d+D=2 with 'ct'
    # works (intercept survives as ... ) -- we refuse only the eliminated
    # cases the engine would silently drop: trend 'c' or 't' when d+D>=2,
    # trend 'n' never eliminated. 'ct' always survives (trend part).
    total_d = d + D
    if trend in ("c",) and total_d >= 2:
        raise _refuse("trend_incompatible_with_differencing",
                      "constant is eliminated when total differencing "
                      "d+D>=2; declare 'ct'/'t' explicitly or reduce "
                      "differencing")
    if trend == "t" and total_d >= 2:
        raise _refuse("trend_incompatible_with_differencing",
                      "linear trend is eliminated when total differencing "
                      "d+D>=2; declare 'ct' explicitly or reduce differencing")
    out.update({"p": p, "d": d, "q": q, "P": P, "D": D, "Q": Q, "s": s})
    return out


def _fit_univariate(variant: str, prepared: Any, settings: dict) -> FitResult:
    cfg = _resolve_uni(variant, settings)
    frame, row_ids, sample_id, X, _ = _extract(prepared, "single")
    yser, yname = _single_series(frame, X, cfg["dependent"])
    n = len(yser)
    nparams_min = 1  # sigma2
    total_d = cfg["d"] + cfg["D"]
    n_trend = {"n": 0, "c": 1, "t": 1, "ct": 2}[cfg["trend"]]
    nparams = cfg["p"] + cfg["q"] + cfg["P"] + cfg["Q"] + n_trend + 1
    if n < max(20, 5 * nparams + total_d * (cfg["s"] if cfg["s"] else 1) + 10):
        raise _refuse("insufficient_observations",
                      f"univariate fit needs materially more observations "
                      f"than {nparams} parameters")
    if np.all(yser.to_numpy() == yser.to_numpy()[0]):
        raise _refuse("insufficient_observations",
                      "constant series cannot identify an ARMA likelihood")
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except Exception as exc:  # pragma: no cover - import failure path
        raise AdapterUnavailable("engine_unavailable",
                                 f"statsmodels unavailable: {exc}") from exc
    seasonal = (cfg["P"], cfg["D"], cfg["Q"], cfg["s"]) if variant == "sarima" \
        else (0, 0, 0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = SARIMAX(
                yser, order=(cfg["p"], cfg["d"], cfg["q"]),
                seasonal_order=seasonal, trend=cfg["trend"],
                enforce_stationarity=cfg["enforce_stationarity"],
                enforce_invertibility=cfg["enforce_invertibility"],
            )
            res = model.fit(maxiter=cfg["maxiter"], disp=False)
        except Exception as exc:
            raise FitExecutionError("engine_failure",
                                    f"SARIMAX fit failed: {exc}") from exc
    conv = bool(res.mle_retvals.get("converged", False))
    if not conv:
        raise FitExecutionError(
            "nonconvergence",
            "SARIMAX optimization failed to converge (mle_retvals); "
            "no fit claimed")
    params = _finite_floats(dict(res.params))
    if not np.all(np.isfinite(np.asarray(res.bse, dtype=float))):
        raise FitExecutionError("nonfinite_estimate",
                                "non-finite standard errors")
    ses = {k: float(v) for k, v in zip(params, np.asarray(res.bse, dtype=float))}
    resid = np.asarray(res.resid, dtype=float).ravel()
    fitted = np.asarray(res.fittedvalues, dtype=float).ravel()
    if resid.shape != (n,) or fitted.shape != (n,):
        raise FitExecutionError("engine_failure",
                                "SARIMAX residual/sample length mismatch")
    # standardized one-step forecast errors: resid / sqrt(F_t), F_t>=sigma2,
    # F tail == sigma2. Recover F from the engine's standardized errors.
    try:
        sfe = np.asarray(res.standardized_forecasts_error, dtype=float).ravel()
        if sfe.shape == resid.shape and np.all(np.isfinite(sfe)) \
                and np.all(sfe != 0):
            std_resid = sfe
        else:
            std_resid = resid / math.sqrt(max(params.get("sigma2", 1.0), 1e-300))
    except Exception:
        std_resid = resid / math.sqrt(max(params.get("sigma2", 1.0), 1e-300))
    llf = float(res.llf)
    if not math.isfinite(llf):
        raise FitExecutionError("nonfinite_estimate", "non-finite loglikelihood")
    k = len(params)
    mets: dict[str, Any] = {
        "loglikelihood": llf,
        "loglikelihood_convention": "sarimax_exact_gaussian_filter",
        "aic": -2 * llf + 2 * k,
        "bic": -2 * llf + k * math.log(n),
        "hqic": -2 * llf + 2 * k * math.log(math.log(n)) if n > 2 else float("nan"),
        "n_params": k,
        "sigma2": float(params["sigma2"]),
        "order": [cfg["p"], cfg["d"], cfg["q"]],
        "trend": cfg["trend"],
        "applied_settings": {kk: cfg[kk] for kk in
                             ("p", "d", "q", "P", "D", "Q", "s", "trend")},
        "stationarity_enforced": cfg["enforce_stationarity"],
        "invertibility_enforced": cfg["enforce_invertibility"],
        "dependent": yname,
    }
    if variant == "sarima":
        mets["seasonal_order"] = [cfg["P"], cfg["D"], cfg["Q"], cfg["s"]]
    convd: dict[str, Any] = {
        "converged": True,
        "iterations": int(res.mle_retvals.get("iterations", 0) or 0),
        "optimizer": "statsmodels SARIMAX MLE (BFGS)",
    }
    # design carries fitted values (one-step) for residual binding checks
    return FitResult(
        variant_id=variant, engine=f"statsmodels SARIMAX {__import__('statsmodels').__version__}",
        sample_id=sample_id, row_ids=row_ids,
        coefficients=params, standard_errors=ses, metrics=mets,
        convergence=convd, residuals=resid,
        standardized_residuals=np.asarray(std_resid, dtype=float),
        design=fitted.reshape(-1, 1), design_names=("fitted",),
        native=res,
    )


# --------------------------------------------------------------------------
# Volatility (arch)
# --------------------------------------------------------------------------

def _resolve_vol(variant: str, settings: dict) -> dict[str, Any]:
    allowed = {"p", "o", "q", "power", "mean", "mean_lags", "dist",
               "dependent", "maxiter"}
    _check_keys(settings, allowed, variant)
    out: dict[str, Any] = {}
    for k in ("p", "o", "q"):
        if k in settings:
            out[k] = _require_typed_int(settings, k, variant)
    p = out.get("p", 0); o = out.get("o", 0); q = out.get("q", 0)
    power_req = {"arch": 2.0, "garch": 2.0, "tarch": 1.0,
                 "gjr_garch": 2.0}.get(variant)
    if "power" in settings:
        pw = settings["power"]
        if isinstance(pw, bool) or not isinstance(pw, (int, float)):
            raise _refuse("invalid_setting", "power must be numeric")
        if power_req is not None and float(pw) != power_req:
            raise _refuse("invalid_setting",
                          f"{variant} pins power={power_req}; got {pw} "
                          f"(no alias substitution)")
        out["power"] = float(pw)
    elif power_req is not None:
        out["power"] = power_req
    else:
        out["power"] = None  # egarch: no power
    if variant == "arch":
        if p < 1 or o != 0 or q != 0:
            raise _refuse("invalid_orders",
                          "ARCH requires p>=1, o=q=0 (squared-shock, no "
                          "lagged variance)")
    elif variant == "garch":
        if p < 1 or q < 1 or o != 0:
            raise _refuse("invalid_orders",
                          "GARCH requires p>=1, q>=1, o=0 (symmetric, power 2)")
    elif variant == "tarch":
        if o < 1:
            raise _refuse("invalid_orders",
                          "TARCH requires explicit asymmetric order o>0 "
                          "at power 1 (absolute shocks); symmetric fit refused")
        if p < 0 or q < 0:
            raise _refuse("invalid_orders", "TARCH orders must be nonnegative")
    elif variant == "gjr_garch":
        if o < 1:
            raise _refuse("invalid_orders",
                          "GJR-GARCH requires explicit asymmetric order o>0 "
                          "at power 2 (squared-shock indicator)")
        if p < 0 or q < 0:
            raise _refuse("invalid_orders", "GJR-GARCH orders must be nonnegative")
    elif variant == "egarch":
        if p < 0 or o < 0 or q < 0 or (p == 0 and o == 0 and q == 0):
            raise _refuse("invalid_orders",
                          "EGARCH requires at least one of p/o/q positive "
                          "(log-variance recursion)")
    mean = settings.get("mean")
    if mean not in _MEANS_VOL:
        raise _refuse("invalid_setting",
                      f"mean must be one of {_MEANS_VOL}, got {mean!r}")
    dist = settings.get("dist")
    if dist not in _DISTS_VOL:
        raise _refuse("invalid_setting",
                      f"dist must be one of {_DISTS_VOL}, got {dist!r}")
    ml = settings.get("mean_lags", 0)
    if not _is_int(ml) or ml < 0:
        raise _refuse("invalid_setting", "mean_lags must be a nonnegative integer")
    if mean == "ar":
        if ml < 1:
            raise _refuse("invalid_setting",
                          "AR mean requires mean_lags>=1")
    elif ml != 0:
        raise _refuse("invalid_setting",
                      "mean_lags applies only to an AR mean")
    dep = settings.get("dependent")
    if dep is not None and not isinstance(dep, str):
        raise _refuse("invalid_setting", "dependent must be a column name")
    mi = settings.get("maxiter", 1000)
    if not _is_int(mi) or mi <= 0:
        raise _refuse("invalid_setting", "maxiter must be a positive integer")
    out.update({"p": p, "o": o, "q": q, "mean": mean, "mean_lags": ml,
                "dist": dist, "dependent": dep, "maxiter": mi})
    return out


def _fit_vol(variant: str, prepared: Any, settings: dict) -> FitResult:
    cfg = _resolve_vol(variant, settings)
    frame, row_ids, sample_id, X, _ = _extract(prepared, "single")
    yser, yname = _single_series(frame, X, cfg["dependent"])
    n = len(yser)
    burn = cfg["mean_lags"] if cfg["mean"] == "ar" else 0
    n_eff = n - burn
    npar = (1 if cfg["mean"] in ("constant", "ar") else 0) \
        + (cfg["mean_lags"] if cfg["mean"] == "ar" else 0) \
        + 1 + cfg["p"] + cfg["o"] + cfg["q"] \
        + (1 if cfg["dist"] == "t" else 0)
    if n_eff < max(40, 6 * npar + burn + 10):
        raise _refuse("insufficient_observations",
                      "volatility fit needs materially more observations "
                      "than parameters")
    yvals = yser.to_numpy(dtype=float)
    if np.all(yvals == yvals[0]) or float(np.var(yvals)) == 0.0:
        raise _refuse("insufficient_observations",
                      "constant series cannot identify a volatility model")
    try:
        from arch import arch_model
        import arch as _arch
    except Exception as exc:
        raise AdapterUnavailable("engine_unavailable",
                                 f"arch unavailable: {exc}") from exc
    if variant == "arch":
        vol_kw: dict[str, Any] = {"vol": "arch", "p": cfg["p"]}
    elif variant == "egarch":
        vol_kw = {"vol": "egarch", "p": cfg["p"], "o": cfg["o"], "q": cfg["q"]}
    else:
        vol_kw = {"vol": "garch", "p": cfg["p"], "o": cfg["o"], "q": cfg["q"],
                  "power": cfg["power"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = arch_model(yser, mean=cfg["mean"],
                               lags=cfg["mean_lags"] if cfg["mean"] == "ar" else 0,
                               dist=cfg["dist"], **vol_kw)
            res = model.fit(disp="off", show_warning=False,
                            options={"maxiter": cfg["maxiter"]})
        except Exception as exc:
            raise FitExecutionError("engine_failure",
                                    f"arch fit failed: {exc}") from exc
    flag = int(getattr(res, "convergence_flag", 1))
    if flag != 0:
        raise FitExecutionError(
            "nonconvergence",
            f"arch optimization failed to converge (flag={flag}); no fit claimed")
    params = _finite_floats(dict(res.params))
    try:
        se_arr = np.asarray(res.std_err, dtype=float).ravel()
    except Exception:
        se_arr = np.full(len(params), np.nan)
    ses: dict[str, float] = {}
    for k, v in zip(params, se_arr):
        fv = float(v)
        ses[k] = fv if math.isfinite(fv) and fv >= 0 else float("nan")
    if any(not math.isfinite(v) for v in ses.values()):
        # engine SEs occasionally undefined at boundary; keep params but mark
        ses = {k: (v if math.isfinite(v) else None) for k, v in ses.items()}
        ses = {k: float(v) for k, v in ses.items()}
    resid_full = np.asarray(res.resid, dtype=float).ravel()
    vol_full = np.asarray(res.conditional_volatility, dtype=float).ravel()
    std_full = np.asarray(res.std_resid, dtype=float).ravel()
    keep = ~np.isnan(std_full)
    if int(keep.sum()) != int(res.nobs) or not np.all(np.isfinite(vol_full[keep])):
        raise FitExecutionError("engine_failure",
                                "arch residual/volatility length mismatch")
    resid = resid_full[keep]
    std_resid = std_full[keep]
    vol = vol_full[keep]
    fitted_ids = row_ids[burn:] if burn else row_ids
    if len(fitted_ids) != resid.shape[0]:
        raise FitExecutionError("engine_failure",
                                "arch fitted sample mismatch")
    if np.any(vol <= 0):
        raise FitExecutionError("engine_failure",
                                "non-positive conditional volatility")
    llf = float(res.loglikelihood)
    if not math.isfinite(llf):
        raise FitExecutionError("nonfinite_estimate", "non-finite loglikelihood")
    k = len(params)
    n_eff2 = int(res.nobs)
    mets: dict[str, Any] = {
        "loglikelihood": llf,
        "loglikelihood_convention": f"arch_{cfg['dist']}_standardized",
        "aic": -2 * llf + 2 * k,
        "bic": -2 * llf + k * math.log(n_eff2),
        "hqic": -2 * llf + 2 * k * math.log(math.log(n_eff2)) if n_eff2 > 2 else float("nan"),
        "n_params": k,
        "p": cfg["p"], "o": cfg["o"], "q": cfg["q"],
        "power": cfg["power"] if cfg["power"] is not None else "log-variance (egarch)",
        "mean": cfg["mean"], "mean_lags": cfg["mean_lags"],
        "dist": cfg["dist"],
        "applied_settings": {kk: cfg[kk] for kk in ("p", "o", "q", "mean",
                                                     "mean_lags", "dist")},
        "dependent": yname,
    }
    convd = {"converged": True, "flag": 0,
             "message": str(getattr(res.optimization_result, "message", ""))[:120]}
    return FitResult(
        variant_id=variant, engine=f"arch {_arch.__version__}",
        sample_id=sample_id, row_ids=fitted_ids,
        coefficients=params, standard_errors=ses, metrics=mets,
        convergence=convd, residuals=resid,
        standardized_residuals=std_resid,
        design=vol.reshape(-1, 1), design_names=("conditional_volatility",),
        native=res,
    )


# --------------------------------------------------------------------------
# Multivariate: VAR / VARX / SVAR / VECM (statsmodels)
# --------------------------------------------------------------------------

def _resolve_multi(variant: str, settings: dict) -> dict[str, Any]:
    if variant == "var":
        allowed = {"lags", "trend", "endogenous"}
    elif variant == "varx":
        allowed = {"lags", "trend", "endogenous", "exog", "exog_lags",
                   "exog_contemporaneous"}
    elif variant == "svar":
        allowed = {"lags", "trend", "endogenous", "svar_type", "A", "B"}
    else:
        allowed = {"k_ar_diff", "coint_rank", "deterministic", "endogenous",
                   "exog", "exog_coint"}
    _check_keys(settings, allowed, variant)
    out: dict[str, Any] = {}
    endo = settings.get("endogenous")
    if endo is not None:
        if not isinstance(endo, (list, tuple)) or not endo \
                or not all(isinstance(c, str) for c in endo):
            raise _refuse("invalid_setting",
                          "endogenous must be a nonempty list of column names")
        out["endogenous"] = list(endo)
    else:
        out["endogenous"] = None
    if variant == "vecm":
        kad = settings.get("k_ar_diff")
        if not _is_int(kad):
            raise _refuse("invalid_setting",
                          "k_ar_diff must be an integer (lagged differences)")
        if kad < 1:
            raise _refuse("invalid_setting",
                          "k_ar_diff must be >= 1 for a VECM in differences")
        rank = settings.get("coint_rank")
        if not _is_int(rank):
            raise _refuse("invalid_setting", "coint_rank must be an integer")
        det = settings.get("deterministic")
        if det not in _DET_VECM:
            raise _refuse("invalid_setting",
                          f"deterministic must be one of {_DET_VECM}, got {det!r}")
        out.update({"k_ar_diff": int(kad), "coint_rank": int(rank),
                    "deterministic": det})
        for key in ("exog", "exog_coint"):
            v = settings.get(key)
            if v is not None and (not isinstance(v, (list, tuple))
                                  or not all(isinstance(c, str) for c in v)):
                raise _refuse("invalid_setting", f"{key} must be column names")
            out[key] = list(v) if v is not None else None
        out["trend"] = None
        out["lags"] = int(kad) + 1
        return out
    # VAR-family trend/lags
    trend = settings.get("trend")
    if trend not in _TRENDS_VAR:
        raise _refuse("invalid_setting",
                      f"trend for {variant} must be one of {_TRENDS_VAR}, "
                      f"got {trend!r}")
    lags = settings.get("lags")
    if not _is_int(lags):
        raise _refuse("invalid_setting", "lags must be an integer")
    if lags < 1:
        raise _refuse("invalid_setting", "lags must be >= 1")
    out.update({"lags": int(lags), "trend": trend})
    if variant == "varx":
        exog = settings.get("exog")
        if exog is None:
            raise _refuse("missing_exog",
                          "VARX requires an explicit exog declaration")
        if not isinstance(exog, (list, tuple)) or not exog \
                or not all(isinstance(c, str) for c in exog):
            raise _refuse("invalid_setting", "exog must be nonempty column names")
        el = settings.get("exog_lags", 0)
        if not _is_int(el):
            raise _refuse("invalid_setting", "exog_lags must be an integer")
        if el < 0:
            raise _refuse("invalid_setting", "exog_lags must be >= 0")
        ec = settings.get("exog_contemporaneous", False)
        if not isinstance(ec, bool):
            raise _refuse("invalid_setting",
                          "exog_contemporaneous must be boolean")
        out.update({"exog": list(exog), "exog_lags": int(el),
                    "exog_contemporaneous": ec})
    if variant == "svar":
        st = settings.get("svar_type")
        if st not in ("A", "B", "AB"):
            raise _refuse("missing_restrictions",
                          "SVAR requires an explicit svar_type in {A,B,AB}; "
                          "no implicit ordering is assumed")
        out["svar_type"] = st
        for key in ("A", "B"):
            v = settings.get(key)
            if v is not None and (not isinstance(v, (list, tuple))):
                raise _refuse("invalid_setting", f"{key} must be a matrix")
            out[key] = v
    return out


def _multi_frame(frame: Any, X: np.ndarray, cfg: dict,
                 variant: str) -> tuple[list[str], list[str]]:
    cols = [str(c) for c in frame.columns]
    endo = cfg.get("endogenous")
    exog_declared = list(cfg.get("exog") or [])
    if endo is None:
        # Default system: all columns except declared exog columns.
        cols_exog = set(exog_declared)
        endo = [c for c in cols if c not in cols_exog]
        # VARX/endogenous-as-exogenous guard: exog tokens that remove a
        # would-be system member leave <2 endogenous series -> refused
        # by the size check below; explicit-system overlap refused in the
        # else branch.
        if variant == "varx" and exog_declared and len(endo) < 2:
            raise _refuse("invalid_prepared",
                          "VARX exog overlaps the endogenous system "
                          "(endogenous-as-exogenous refused)")
    else:
        for c in endo:
            if c not in cols:
                raise _refuse("invalid_prepared",
                              f"endogenous column {c!r} absent")
        for c in exog_declared:
            if c in endo:
                raise _refuse("invalid_prepared",
                              f"column {c!r} declared both endogenous and "
                              f"strictly exogenous; refused")
    if len(endo) < 2:
        raise _refuse("invalid_prepared",
                      "multivariate variants require at least two "
                      "endogenous series")
    if len(set(endo)) != len(endo):
        raise _refuse("invalid_prepared", "duplicate endogenous columns")
    exog = cfg.get("exog") or []
    for c in exog:
        if c not in cols:
            raise _refuse("invalid_prepared", f"exog column {c!r} absent")
        if c in endo:
            raise _refuse("invalid_prepared",
                          f"column {c!r} declared both endogenous and "
                          f"strictly exogenous; refused")
    return list(endo), list(exog)


def _var_ols_check(Y: np.ndarray, Xd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equation-wise OLS via lstsq; returns (beta, resid)."""
    beta, *_ = np.linalg.lstsq(Xd, Y, rcond=None)
    return beta, Y - Xd @ beta


def _fit_var_family(variant: str, prepared: Any, settings: dict) -> FitResult:
    cfg = _resolve_multi(variant, settings)
    frame, row_ids, sample_id, Xall, _ = _extract(prepared, "multi")
    # Restrict frame to the declared system + exog in declaration order
    endo_cols, exog_cols = _multi_frame(frame, Xall, cfg, variant)
    import pandas as pd
    Ydf = frame[endo_cols]
    n, k = Ydf.shape
    lags = cfg["lags"]
    trend = cfg["trend"]
    n_trend = {"n": 0, "c": 1, "ct": 2}[trend]
    # VARX design timing: exog at lag L (0 = contemporaneous). VAR engine
    # accepts only contemporaneous columns, so lagged columns are built
    # explicitly inside the contiguous calendar (offset-trick slicing).
    exog_lag = cfg.get("exog_lags", 0) if variant == "varx" else 0
    start = lags
    if variant == "varx" and not cfg.get("exog_contemporaneous"):
        # Declared lagged exog: exog_{t-L} for fitted row t needs L preceding
        # periods, but the VAR engine's own lag burn-in already covers the
        # first `lags` rows. The explicit design needs max(lags, L) rows
        # dropped only when L exceeds the VAR burn-in; otherwise the first
        # fitted row is t=max(lags, L) counted from 0.
        start = max(lags, exog_lag)
        # lagged-exog(1) with VAR(1) therefore first fits t=1 (row r1): the
        # exog lag consumes the same burn-in row the VAR lag already needs.
    n_eff = n - start
    q_per_eq = n_trend + lags * k + (len(exog_cols) if variant == "varx" else 0)
    if n_eff < max(30, 4 * q_per_eq + 10):
        raise _refuse("insufficient_observations",
                      "multivariate fit needs materially more observations "
                      "than regressors")
    if n_eff <= q_per_eq:
        raise _refuse("insufficient_observations",
                      "effective sample does not exceed regressor count")
    # rank pre-check on the explicit OLS design (refuse collinear systems
    # before handing them to the engine)
    Y = Ydf.to_numpy(dtype=float)
    cols_design: list[np.ndarray] = []
    names_design: list[str] = []
    if trend in ("c", "ct"):
        cols_design.append(np.ones(n_eff)); names_design.append("const")
    if trend == "ct":
        # Engine-relative trend numbering (1..n on the sliced engine sample);
        # differs from absolute numbering only by a constant absorbed by const.
        cols_design.append(np.arange(lags + 1, lags + 1 + n_eff, dtype=float))
        names_design.append("trend")
    exog_names_design: list[str] = []
    if variant == "varx":
        Xx = frame[exog_cols].to_numpy(dtype=float) if exog_cols else np.zeros((n, 0))
        for j, cname in enumerate(exog_cols):
            lagged = Xx[start - exog_lag: n - exog_lag, j] \
                if exog_lag else Xx[start:, j]
            cols_design.append(lagged)
            nm = cname if exog_lag == 0 else f"{cname}.L{exog_lag}"
            names_design.append(nm); exog_names_design.append(nm)
    for L in range(1, lags + 1):
        for j, cname in enumerate(endo_cols):
            cols_design.append(Y[start - L: n - L, j])
            names_design.append(f"L{L}.{cname}")
    Xd = np.column_stack(cols_design) if cols_design else np.zeros((n_eff, 0))
    if Xd.shape[1] > 0:
        rank = int(np.linalg.matrix_rank(Xd))
        if rank < Xd.shape[1]:
            raise _refuse("rank_deficient",
                          "regressor design is rank deficient (collinear "
                          "system); no pseudo-inverse estimand substituted")
    # SVAR restriction validation (before any engine call)
    svar_mats: dict[str, Any] = {}
    if variant == "svar":
        svar_mats = _validate_svar(cfg, k)
    try:
        from statsmodels.tsa.vector_ar.var_model import VAR
        import statsmodels as _sm
    except Exception as exc:
        raise AdapterUnavailable("engine_unavailable",
                                 f"statsmodels unavailable: {exc}") from exc
    fitted_ids = row_ids[start:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if variant == "varx":
                Xx_full = frame[exog_cols].to_numpy(dtype=float)
                # statsmodels accepts only contemporaneous exog; keep its lag
                # history contiguous. Explicitly shifted exog is the design
                # above and must be fitted separately below.
                off = 0
                Xeng = Xx_full
                Yeng = Y
                lags_eng = lags
                Xeng_df = pd.DataFrame(Xeng, index=Ydf.index[off:] if off else Ydf.index,
                                       columns=exog_names_design)
                if variant == "varx" and exog_lag:
                    res = VAR(Ydf).fit(lags, trend=trend)
                else:
                    res = VAR(Ydf, exog=Xeng_df).fit(lags_eng, trend=trend)
            elif variant == "svar":
                from statsmodels.tsa.vector_ar.svar_model import SVAR
                res = SVAR(Ydf, cfg["svar_type"],
                           A=svar_mats.get("A"), B=svar_mats.get("B")).fit(
                               maxlags=lags, trend=trend, verbose=False)
            else:
                res = VAR(Ydf).fit(lags, trend=trend)
        except FitRefusal:
            raise
        except Exception as exc:
            raise FitExecutionError("engine_failure",
                                    f"{variant} fit failed: {exc}") from exc
    # Independent equation-wise OLS is the fit used for shifted-exog VARX.
    # For other families it is an independent check on engine results.
    beta, resid = _var_ols_check(Y[start:], Xd)
    if variant != "varx" or not exog_lag:
        engine_resid = np.asarray(res.resid, dtype=float)
        if engine_resid.shape != (n_eff, k) or not np.all(np.isfinite(engine_resid)):
            raise FitExecutionError("engine_failure",
                                    "engine residual/sample mismatch or non-finite")
        if not np.allclose(engine_resid, resid, atol=1e-8, rtol=1e-8):
            raise FitExecutionError(
                "engine_failure",
                "engine residuals disagree with independent equation-wise OLS; "
                "no fit claimed")
    params_arr = beta
    engine_bse = None
    df_resid = n_eff - Xd.shape[1]
    if variant != "varx" or not exog_lag:
        params_arr = np.asarray(res.params)
        engine_bse = np.asarray(res.bse)
    if engine_bse is None:
        engine_bse = np.full(params_arr.shape, np.nan)
        if df_resid > 0:
            for j in range(params_arr.shape[1]):
                reg, res_j = _var_ols_check(Y[start:, j], Xd)
                var_j = float(np.sum(res_j ** 2) / df_resid)
                engine_bse[:, j] = np.sqrt(var_j * np.diag(np.linalg.inv(Xd.T @ Xd)))
    S_mle = resid.T @ resid / n_eff
    sign, logdet = np.linalg.slogdet(S_mle)
    if sign <= 0 or not math.isfinite(logdet):
        raise _refuse("rank_deficient",
                      "residual covariance is singular (collinear system)")
    llf = -n_eff / 2 * (k * math.log(2 * math.pi) + logdet + k)
    if not math.isfinite(llf):
        raise FitExecutionError("engine_failure", "loglikelihood is not finite")
    sigma_u = resid.T @ resid / df_resid if df_resid > 0 else S_mle
    free_params = lags * k * k + (Xd.shape[1] - lags * k) * k
    ld = logdet
    mets: dict[str, Any] = {
        "loglikelihood": llf,
        "loglikelihood_convention": "var_gaussian_mle_covariance",
        "aic": ld + 2.0 / n_eff * free_params,
        "bic": ld + math.log(n_eff) / n_eff * free_params,
        "hqic": ld + 2.0 * math.log(math.log(n_eff)) / n_eff * free_params
        if n_eff > 2 else float("nan"),
        "n_params": int(Xd.shape[1] * k),
        "free_params": int(free_params),
        "lags": lags, "trend": trend,
        "endogenous": list(endo_cols),
        "sigma_u_mle_det": float(np.linalg.det(S_mle)),
        "applied_settings": {"lags": lags, "trend": trend,
                             "endogenous": list(endo_cols)},
        "loglikelihood_per_obs_convention": "lutkepohl_var_loglike",
    }
    coeffs: dict[str, float] = {}
    ses: dict[str, float] = {}
    try:
        bse_arr = np.asarray(engine_bse, dtype=float)
    except Exception:
        bse_arr = np.full(params_arr.shape, np.nan)
    # params rows follow design order [trend/exog, lags...]; our Xd order is
    # [trend, exog, lags] which matches statsmodels endog_lagged order.
    for j, eq in enumerate(endo_cols):
        for i, nm in enumerate(names_design):
            coeffs[f"{eq}.{nm}"] = float(params_arr[i, j])
            ses[f"{eq}.{nm}"] = float(bse_arr[i, j]) if np.isfinite(bse_arr[i, j]) else None
    coeffs = _finite_floats(coeffs)
    # stability roots (reported, not a refusal: unstable VAR is a finding)
    stability = "unknown"
    maxmod = None
    try:
        roots = np.asarray(res.roots, dtype=complex).ravel()
        if roots.size and np.all(np.isfinite(roots)):
            maxmod = float(np.max(np.abs(roots)))
            stability = "stable" if maxmod > 1.0 else "unstable"
            mets["max_root_modulus"] = maxmod
    except Exception:
        pass
    mets["stability"] = stability
    extra_native = res
    if variant == "svar":
        mets.update(svar_mats["metrics"])  # structural_A/B, type, normalization
        # structural free-parameter SEs (when available) override nothing:
        # reduced-form bse stays bound to reduced-form coefficients; A/B
        # estimates are recorded in metrics with their own block if present.
        for mk in ("svar_A_se", "svar_B_se"):
            pass
        # validate structural binding on the df-adjusted sigma_u:
        # B B' == A Sigma_u A' holds for B/AB types. For A-type (B=I) the
        # engine imposes only the off-diagonal zero restrictions on
        # A Sigma A' (diagonal free), so check the restricted zeros.
        Am = np.asarray(res.A, dtype=float)
        Bm = np.asarray(res.B, dtype=float)
        stype = cfg.get("svar_type")
        if stype == "A":
            Dmat = Am @ sigma_u @ Am.T
            Amask = np.asarray(res.A_mask, dtype=bool)
            # restricted zeros: A fixed-zero (non-diag) positions must give
            # zero off-diagonal in Dmat; diagonal of Dmat is free.
            for i in range(k):
                for j in range(k):
                    if i != j and not Amask[i, j]:
                        if abs(Dmat[i, j]) > 1e-6:
                            raise FitExecutionError(
                                "engine_failure",
                                "SVAR A-type restriction binding failed")
        elif not np.allclose(Am @ sigma_u @ Am.T, Bm @ Bm.T, atol=1e-5, rtol=1e-4):
            raise FitExecutionError(
                "engine_failure",
                "SVAR structural covariance binding (A Sigma A' == B B') "
                "failed")
        # A-type: diagonalization check A Sigma A' off-diagonal ~ 0 for
        # restricted pattern actually estimated (free elements off-diag).
        D = Am @ sigma_u @ Am.T
        mets["structural_covariance_residual_max_offdiag"] = float(
            np.max(np.abs(D - np.diag(np.diag(D)))) if k > 1 else 0.0)
    convd = {"converged": True, "method": "equation-wise OLS (exact)",
             "optimizer": "none (closed form)"}
    return FitResult(
        variant_id=variant,
        engine=f"statsmodels VAR {__import__('statsmodels').__version__}",
        sample_id=sample_id, row_ids=fitted_ids,
        coefficients=coeffs, standard_errors=ses, metrics=mets,
        convergence=convd, residuals=resid, design=Xd,
        design_names=tuple(names_design), covariance=sigma_u,
        native=extra_native,
    )


def _validate_svar(cfg: dict, k: int) -> dict[str, Any]:
    st = cfg["svar_type"]
    A_in = cfg.get("A"); B_in = cfg.get("B")
    if st == "A" and A_in is None:
        raise _refuse("missing_restrictions",
                      "svar_type 'A' requires an explicit A restriction matrix")
    if st == "B" and B_in is None:
        raise _refuse("missing_restrictions",
                      "svar_type 'B' requires an explicit B restriction matrix")
    if st == "AB" and (A_in is None or B_in is None):
        raise _refuse("missing_restrictions",
                      "svar_type 'AB' requires both A and B matrices")

    def parse(mat: Any, default_eye: bool, name: str) -> tuple[np.ndarray, int, np.ndarray]:
        if mat is None:
            if default_eye:
                return np.eye(k, dtype=object), 0, np.eye(k)
            raise _refuse("missing_restrictions", f"{name} matrix required")
        arr = np.asarray(mat, dtype=object)
        if arr.shape != (k, k):
            raise _refuse("invalid_setting",
                          f"{name} must be {k}x{k}, got shape {arr.shape}")
        full = np.zeros((k, k)); nfree = 0
        for i in range(k):
            for j in range(k):
                v = arr[i, j]
                if isinstance(v, str) and v == "E":
                    nfree += 1
                elif isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise _refuse("invalid_setting",
                                  f"{name}[{i},{j}] must be numeric or 'E', "
                                  f"got {v!r}")
                else:
                    if not math.isfinite(float(v)):
                        raise _refuse("invalid_setting",
                                      f"{name}[{i},{j}] non-finite")
                    full[i, j] = float(v)
        return arr, nfree, full

    need = k * (k - 1) // 2
    if st == "A":
        Aarr, na, _ = parse(A_in, False, "A")
        if na < need:
            raise _refuse("svar_unidentified",
                          f"A-type SVAR needs at least {need} free "
                          f"contemporaneous parameters (order condition); "
                          f"got {na}")
        Barr = np.eye(k, dtype=object); nb = 0; Bfull = np.eye(k)
    elif st == "B":
        Barr, nb, Bfull = parse(B_in, False, "B")
        if nb < need:
            raise _refuse("svar_unidentified",
                          f"B-type SVAR needs at least {need} free "
                          f"parameters (order condition); got {nb}")
        Aarr = np.eye(k, dtype=object); na = 0
    else:  # AB
        Aarr, na, _ = parse(A_in, False, "A")
        Barr, nb, _ = parse(B_in, False, "B")
        if na + nb < need:
            raise _refuse("svar_unidentified",
                          f"AB-type SVAR needs at least {need} free A+B "
                          f"parameters (order condition); got {na}+{nb}")
        if na == 0 and nb == 0:
            raise _refuse("svar_unidentified", "SVAR has no free parameters")
    if st == "A" and B_in is not None:
        _, nb2, _ = parse(B_in, False, "B")
        if nb2 > 0:
            raise _refuse("invalid_setting",
                          "svar_type 'A' fixes B=I; free B elements refused")
    if st == "B" and A_in is not None:
        _, na2, _ = parse(A_in, False, "A")
        if na2 > 0:
            raise _refuse("invalid_setting",
                          "svar_type 'B' fixes A=I; free A elements refused")
    return {
        "A": Aarr if A_in is not None else None,
        "B": Barr if B_in is not None else None,
        "metrics": {"svar_type": st,
                    "free_A": int(na) if st in ("A", "AB") else 0,
                    "free_B": int(nb) if st in ("B", "AB") else 0,
                    "required_free_min": int(need)},
    }


def _fit_vecm(prepared: Any, settings: dict) -> FitResult:
    cfg = _resolve_multi("vecm", settings)
    frame, row_ids, sample_id, Xall, _ = _extract(prepared, "multi")
    endo_cols, exog_cols = _multi_frame(frame, Xall, cfg, "vecm")
    k = len(endo_cols)
    rank = cfg["coint_rank"]
    if not (0 < rank < k):
        raise _refuse("invalid_coint_rank",
                      f"VECM requires interior rank 0<r<{k}; got r={rank} "
                      f"(rank 0/full rank does not qualify as this variant)")
    kad = cfg["k_ar_diff"]
    start = kad + 1
    n = len(frame)
    n_eff = n - start
    # free params: alpha kr + beta (kr - r(r+1)/2) + gamma k^2*kad + det + sigma
    det_free = {"n": 0, "co": k, "ci": rank, "lo": k, "li": rank}[cfg["deterministic"]]
    beta_free = k * rank - rank * (rank + 1) // 2
    n_exog = len(exog_cols)
    free = k * rank + beta_free + k * k * kad + det_free \
        + n_exog * k + k * (k + 1) // 2
    if n_eff < max(40, 4 * free + 10):
        raise _refuse("insufficient_observations",
                      "VECM needs materially more observations than free "
                      "parameters")
    import pandas as pd
    Ydf = frame[endo_cols]
    exog_arr = None
    if exog_cols:
        exog_arr = frame[exog_cols].to_numpy(dtype=float)
    try:
        from statsmodels.tsa.vector_ar.vecm import VECM
        import statsmodels as _sm
    except Exception as exc:
        raise AdapterUnavailable("engine_unavailable",
                                 f"statsmodels unavailable: {exc}") from exc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = VECM(Ydf, exog=exog_arr, k_ar_diff=kad, coint_rank=rank,
                       deterministic=cfg["deterministic"]).fit()
        except Exception as exc:
            raise FitExecutionError("engine_failure",
                                    f"VECM fit failed: {exc}") from exc
    resid = np.asarray(res.resid, dtype=float)
    if resid.shape != (n_eff, k) or not np.all(np.isfinite(resid)):
        raise FitExecutionError("engine_failure",
                                "VECM residual/sample mismatch")
    # statsmodels VECMResults.fittedvalues is not DeltaY-fitted (verified
    # empirically for every deterministic placement): bind the sample via
    # the manual reconstruction alpha*beta'Y_{t-1} + gamma*DeltaY lags +
    # deterministics + exog_t, which satisfies DeltaY == fitted + resid
    # exactly. Deterministic placements:
    #  - 'co'/'lo': det_coef (k x d) unrestricted, constant/trend per eq.
    #  - 'ci'/'li': det_coef_coint (r x 1) inside the cointegration space:
    #    alpha @ (beta'Y_{t-1} + det_coint) for 'ci'; trend in coint space
    #    for 'li' enters as alpha*(beta'Y_{t-1} + det_coint * t_trend).
    Y = Ydf.to_numpy(dtype=float)
    dY = np.diff(Y, axis=0)[start - 1:]  # DeltaY_t for t>=start
    alpha_m = np.asarray(res.alpha, dtype=float)
    beta_m = np.asarray(res.beta, dtype=float)
    gamma_m = np.asarray(res.gamma, dtype=float) if res.gamma is not None \
        else np.zeros((k, k * kad))
    det_m = np.asarray(res.det_coef, dtype=float) if res.det_coef is not None \
        and np.asarray(res.det_coef).size else np.zeros((k, 0))
    det_coint = np.asarray(res.det_coef_coint, dtype=float) \
        if getattr(res, "det_coef_coint", None) is not None \
        and np.asarray(res.det_coef_coint).size else None
    exog_m = np.asarray(res.exog_coefs, dtype=float) if getattr(res, "exog_coefs", None) is not None \
        and np.asarray(res.exog_coefs).size else None
    det_kind = cfg["deterministic"]
    fitted = np.zeros((n_eff, k))
    for ri, t in enumerate(range(start, n)):
        ect = beta_m.T @ Y[t - 1]
        if det_kind == "ci" and det_coint is not None:
            ect = ect + det_coint.ravel()
        elif det_kind == "li" and det_coint is not None:
            ect = ect + det_coint.ravel() * t
        v = alpha_m @ ect
        for j in range(kad):
            v = v + gamma_m[:, j * k:(j + 1) * k] @ (Y[t - 1 - j] - Y[t - 2 - j])
        if det_kind == "co" and det_m.shape[1]:
            v = v + det_m[:, 0]
        elif det_kind == "lo" and det_m.shape[1]:
            v = v + det_m[:, 0] * (t + 1)
        if exog_m is not None and exog_arr is not None:
            v = v + exog_m @ exog_arr[t]
        fitted[ri] = v
    if dY.shape == resid.shape:
        if not np.allclose(dY, fitted + resid, atol=1e-8):
            raise FitExecutionError(
                "engine_failure",
                "VECM fitted+residual identity failed; sample binding broken")
    sigma_u = resid.T @ resid / n_eff
    cov_check = np.asarray(res.sigma_u, dtype=float)
    if not np.allclose(sigma_u, cov_check, atol=1e-10, rtol=1e-8):
        raise FitExecutionError("engine_failure",
                                "VECM sigma_u binding check failed")
    llf = float(res.llf)
    if not math.isfinite(llf):
        raise FitExecutionError("nonfinite_estimate", "non-finite llf")
    alpha = np.asarray(res.alpha, dtype=float).ravel()
    beta = np.asarray(res.beta, dtype=float).ravel()
    gamma = np.asarray(res.gamma, dtype=float) if res.gamma is not None \
        else np.zeros((k, 0))
    coeffs: dict[str, float] = {}
    ses: dict[str, float] = {}
    for j, nm in enumerate(endo_cols):
        coeffs[f"alpha.{nm}"] = float(alpha[j])
        coeffs[f"beta.{nm}"] = float(beta[j])
    try:
        se_alpha = np.asarray(res.stderr_alpha, dtype=float).ravel()
        se_beta = np.asarray(res.stderr_beta, dtype=float).ravel()
    except Exception:
        se_alpha = np.zeros(k); se_beta = np.zeros(k)
    for j, nm in enumerate(endo_cols):
        ses[f"alpha.{nm}"] = float(se_alpha[j]) if j < len(se_alpha) and np.isfinite(se_alpha[j]) else None
        ses[f"beta.{nm}"] = float(se_beta[j]) if j < len(se_beta) and np.isfinite(se_beta[j]) else None
    # gamma: (k, k*kad) columns are lag blocks; names gamma.L{lag}.{eq}.{var}
    if gamma.size:
        g2 = gamma.reshape(k, kad, k) if gamma.shape[1] == kad * k else None
        if g2 is not None:
            for eq_i, eq in enumerate(endo_cols):
                for lag_i in range(kad):
                    for v_i, vn in enumerate(endo_cols):
                        coeffs[f"gamma.L{lag_i+1}.{eq}.{vn}"] = float(g2[eq_i, lag_i, v_i])
    if res.det_coef is not None and np.asarray(res.det_coef).size:
        dc = np.asarray(res.det_coef, dtype=float)
        for j, nm in enumerate(endo_cols):
            for t_i in range(dc.shape[1]):
                coeffs[f"det{t_i}.{nm}"] = float(dc[j, t_i])
    if exog_cols and res.exog_coefs is not None:
        ec = np.asarray(res.exog_coefs, dtype=float)
        for j, nm in enumerate(endo_cols):
            for t_i, xn in enumerate(exog_cols):
                coeffs[f"exog.{nm}.{xn}"] = float(ec[j, t_i])
    coeffs = _finite_floats(coeffs)
    for kk in coeffs:
        ses.setdefault(kk, None)
    mets: dict[str, Any] = {
        "loglikelihood": llf,
        "loglikelihood_convention": "vecm_johansen_concentrated",
        "aic": -2 * llf + 2 * free,
        "bic": -2 * llf + free * math.log(n_eff),
        "hqic": -2 * llf + 2 * free * math.log(math.log(n_eff)) if n_eff > 2 else float("nan"),
        "n_params": int(free),
        "coint_rank": rank, "k_ar_diff": kad,
        "deterministic": cfg["deterministic"],
        "levels_lags": kad + 1,
        "endogenous": list(endo_cols),
        "exog": list(exog_cols),
        "applied_settings": {"k_ar_diff": kad, "coint_rank": rank,
                             "deterministic": cfg["deterministic"],
                             "endogenous": list(endo_cols),
                             "exog": list(exog_cols)},
    }
    convd = {"converged": True, "method": "Johansen ML via statsmodels VECM",
             "optimizer": "closed-form concentrated ML"}
    return FitResult(
        variant_id="vecm",
        engine=f"statsmodels VECM {__import__('statsmodels').__version__}",
        sample_id=sample_id, row_ids=row_ids[start:],
        coefficients=coeffs, standard_errors=ses, metrics=mets,
        convergence=convd, residuals=resid, design=fitted,
        design_names=tuple(endo_cols), covariance=sigma_u, native=res,
    )


# --------------------------------------------------------------------------
# Public seam
# --------------------------------------------------------------------------

def fit_series(variant_id: str, prepared: Any,
               settings: dict | None = None) -> FitResult:
    """Fit one owned time-series/volatility variant.

    ``settings`` defaults to the variant declaration defaults; when supplied
    it is the entire resolved setting map (invalid domains refused).
    Raises FitRefusal / AdapterUnavailable / FitExecutionError.
    """
    if not isinstance(variant_id, str) or variant_id not in _OWNED:
        raise _refuse("variant_not_in_family",
                      f"variant {variant_id!r} is not owned by the series "
                      f"family (structural_vecm belongs to the R leaf)")
    if variant_id == "structural_vecm":  # unreachable; kept for clarity
        raise _refuse("variant_not_in_family",
                      "structural_vecm belongs to the R leaf")
    if settings is None:
        settings = dict(_DEFAULTS[variant_id])
    if not isinstance(settings, dict):
        raise _refuse("invalid_setting", "settings must be a dict or None")
    settings = dict(settings)
    # SVAR structural matrices are attached to metrics after the fit.
    if variant_id in _UNI:
        return _fit_univariate(variant_id, prepared, settings)
    if variant_id in _VOL:
        return _fit_vol(variant_id, prepared, settings)
    if variant_id == "vecm":
        return _fit_vecm(prepared, settings)
    fit = _fit_var_family(variant_id, prepared, settings)
    if variant_id == "svar":
        # _fit_var_family validated restrictions pre-fit; attach estimated
        # structural matrices now (binding to this exact fit).
        res = fit.native
        mets = dict(fit.metrics)
        try:
            Am = np.asarray(res.A, dtype=float)
            Bm = np.asarray(res.B, dtype=float)
        except Exception as exc:
            raise FitExecutionError(
                "engine_failure",
                f"SVAR structural matrices unavailable: {exc}") from exc
        mets["structural_A"] = [[float(v) for v in row] for row in Am]
        mets["structural_B"] = [[float(v) for v in row] for row in Bm]
        # free-element coefficients with stable names
        A_mask = np.asarray(res.A_mask) if hasattr(res, "A_mask") else None
        B_mask = np.asarray(res.B_mask) if hasattr(res, "B_mask") else None
        coeffs = dict(fit.coefficients)
        if A_mask is not None:
            for i in range(Am.shape[0]):
                for j in range(Am.shape[1]):
                    if bool(A_mask[i, j]):
                        coeffs[f"A[{i},{j}]"] = float(Am[i, j])
        if B_mask is not None:
            for i in range(Bm.shape[0]):
                for j in range(Bm.shape[1]):
                    if bool(B_mask[i, j]):
                        coeffs[f"B[{i},{j}]"] = float(Bm[i, j])
        coeffs = _finite_floats(coeffs)
        # shock normalization recorded verbatim: A y_t = ... + B eps_t with
        # eps_t standardized (diag cov I); engine scaling is B B' = ...
        mets["shock_normalization"] = (
            "A*u_t = B*eps_t, eps_t ~ (0,I); A-type B=I, B-type A=I; "
            "structural shocks standardized, ordering only via declared "
            "zero restrictions")
        fit.metrics = mets
        fit.coefficients = coeffs
        for kk in coeffs:
            fit.standard_errors.setdefault(kk, None)
    return fit
