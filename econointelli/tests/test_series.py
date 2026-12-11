"""Behavior tests for econo.estimators.series.fit_series (leaf 1.6).

Run with PYTHONPATH=econointelli via .local/econo-probe/Scripts/python.exe:
    .local/econo-probe/Scripts/python.exe -m pytest -q econointelli/tests/test_series.py

Tests drive only the public seam fit_series(variant_id, prepared, settings)
and the FitResult/FitRefusal contract. Independent oracles:
 - SARIMAX families: hand Gaussian loglik from returned params/residuals and
   statsmodels' own one-step residual identity (resid + fitted == y), plus
   coefficient recovery on simulated DGPs (not a re-run of the same settings).
 - arch family: hand Gaussian/T loglik from returned resid/volatility.
 - VAR/VARX: equation-wise OLS via numpy lstsq on explicitly lagged design.
 - SVAR: implied reduced form must reproduce the VAR fit and A*Sigma*A'.
 - VECM: hand Johansen-style loglik is NOT replicated; instead alpha/beta/
   gamma reconstruction identity and residual covariance identity.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.estimators.fit_contract import (  # noqa: E402
    AdapterUnavailable,
    FitExecutionError,
    FitRefusal,
)
from econo.estimators.series import fit_series  # noqa: E402


# --------------------------------------------------------------------------
# Prepared fixtures (structurally usable without the real parser)
# --------------------------------------------------------------------------

class Prepared:
    """Minimal seam double: frame, row_ids, effective_sample_id, periods."""

    def __init__(self, frame, row_ids=None, sample_id="es_input", periods=None):
        self.frame = frame
        self.row_ids = tuple(row_ids) if row_ids is not None else tuple(
            f"r{i}" for i in range(len(frame)))
        self.effective_sample_id = sample_id
        self.periods = periods
        self.entities = None
        self.declaration = {}


def monthly(n, start="2000-01"):
    return pd.period_range(start, periods=n, freq="M")


def uni(values, name="y", start="2000-01"):
    idx = monthly(len(values), start)
    frame = pd.DataFrame({name: np.asarray(values, dtype=float)}, index=idx)
    periods = np.arange(len(values), dtype=float)
    return Prepared(frame, periods=periods)


def multi(data: dict, start="2000-01"):
    n = len(next(iter(data.values())))
    idx = monthly(n, start)
    frame = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in data.items()},
                         index=idx)
    return Prepared(frame, periods=np.arange(n, dtype=float))


def assert_public(fit, variant):
    s = fit.summary()
    assert s["model_variant_id"] == variant
    assert s["effective_sample_id"] == fit.sample_id
    assert s["nobs"] == len(fit.row_ids)
    json.dumps(s)  # must be JSON-native
    for block in (s["coefficients"], s["standard_errors"]):
        for v in block.values():
            assert v is None or (isinstance(v, float) and math.isfinite(v))
    for v in s["metrics"].values():
        if isinstance(v, float):
            assert math.isfinite(v)
    assert fit.residuals is not None
    assert fit.residuals.shape[0] == fit.nobs
    assert np.all(np.isfinite(fit.residuals))


def gauss_llf(resid, sigma2):
    resid = np.asarray(resid, dtype=float).ravel()
    return float(-0.5 * resid.size * (math.log(2 * math.pi * sigma2))
                 - 0.5 * float(resid @ resid) / sigma2)


def ic(llf, k, n):
    return {"aic": -2 * llf + 2 * k, "bic": -2 * llf + k * math.log(n),
            "hqic": -2 * llf + 2 * k * math.log(math.log(n))}


# --------------------------------------------------------------------------
# Univariate Gaussian state-space: AR / MA / ARMA / ARIMA / SARIMA
# --------------------------------------------------------------------------

def test_ar_recovers_and_binds_residuals():
    rng = np.random.default_rng(7)
    n = 200
    y = np.zeros(n); e = rng.standard_normal(n)
    for t in range(2, n):
        y[t] = 0.8 * y[t - 1] - 0.2 * y[t - 2] + e[t]
    y[:2] = e[:2]
    fit = fit_series("ar", uni(y), {"p": 2, "trend": "c"})
    assert_public(fit, "ar")
    assert fit.engine.startswith("statsmodels")
    assert fit.convergence.get("converged") is True
    assert abs(fit.coefficients["ar.L1"] - 0.8) < 0.2
    assert abs(fit.coefficients["ar.L2"] + 0.2) < 0.2
    # exact residual/sample binding: resid + fitted == y, ordered row ids
    assert fit.row_ids == tuple(f"r{i}" for i in range(n))
    fitted = fit.design  # design carries fitted values aligned to rows
    assert fitted is not None and fitted.shape == (n, 1)
    assert np.allclose(fit.residuals.ravel() + fitted.ravel(), y, atol=1e-8)
    # exact variance convention: sigma2 coefficient + filter-F loglik identity
    # (early F_t > sigma2 under diffuse initialization, so the constant-sigma2
    # hand form differs by the initial-state term; use F_t recovered from
    # standardized forecast errors: F_t = (resid_t/sfe_t)^2).
    F = (fit.residuals.ravel() / fit.standardized_residuals.ravel()) ** 2
    llf = float(-0.5 * np.sum(np.log(2 * np.pi * F)
                              + fit.standardized_residuals.ravel() ** 2))
    k = len(fit.coefficients)
    assert fit.metrics["loglikelihood"] == pytest.approx(llf, rel=1e-9, abs=1e-6)
    for key, val in ic(llf, k, fit.nobs).items():
        assert fit.metrics[key] == pytest.approx(val, rel=1e-9, abs=1e-6)
    assert fit.metrics["n_params"] == k
    assert fit.metrics["sigma2"] == pytest.approx(fit.coefficients["sigma2"])
    # standardized residuals are the exact one-step forecast errors
    assert fit.standardized_residuals is not None
    assert fit.standardized_residuals.shape == fit.residuals.shape
    assert np.all(np.isfinite(fit.standardized_residuals))


def test_ma_invertible_and_design_columns():
    rng = np.random.default_rng(11)
    n = 250
    e = rng.standard_normal(n)
    y = e.copy()
    y[1:] += 0.6 * e[:-1]
    y[2:] += -0.3 * e[:-2]
    fit = fit_series("ma", uni(y), {"q": 2, "trend": "n"})
    assert_public(fit, "ma")
    assert "intercept" not in fit.coefficients
    assert abs(fit.coefficients["ma.L1"] - 0.6) < 0.2
    assert abs(fit.coefficients["ma.L2"] + 0.3) < 0.2
    assert tuple(fit.design_names) == ("fitted",)


def test_arma_requires_both_orders():
    y = np.random.default_rng(3).standard_normal(120)
    with pytest.raises(FitRefusal) as ei:
        fit_series("arma", uni(y), {"p": 1, "q": 0, "trend": "c"})
    assert ei.value.code == "invalid_orders"
    with pytest.raises(FitRefusal):
        fit_series("arma", uni(y), {"p": 0, "q": 1, "trend": "c"})


def test_arima_requires_integration_and_applies_once():
    rng = np.random.default_rng(5)
    n = 200
    walk = np.cumsum(rng.standard_normal(n) * 0.5)
    with pytest.raises(FitRefusal) as ei:
        fit_series("arima", uni(walk), {"p": 1, "d": 0, "q": 1, "trend": "n"})
    assert ei.value.code == "invalid_orders"
    fit = fit_series("arima", uni(walk), {"p": 1, "d": 1, "q": 1, "trend": "c"})
    assert_public(fit, "arima")
    assert fit.metrics["order"] in ((1, 1, 1), [1, 1, 1])
    # trend 'c' with d=1 must be rejected by engine convention mapping:
    # adapter documents that constant after differencing is a drift term.
    assert "drift" in fit.coefficients or "intercept" in fit.coefficients


def test_sarima_seasonal_binding():
    rng = np.random.default_rng(9)
    n = 48
    base = np.tile(np.array([0.0, 1.0, 0.0, -1.0]), 12)
    noise = rng.standard_normal(n) * 0.3
    y = base + noise
    fit = fit_series("sarima", uni(y), {
        "p": 1, "d": 0, "q": 0, "P": 0, "D": 1, "Q": 1, "s": 4, "trend": "n"})
    assert_public(fit, "sarima")
    assert fit.metrics["seasonal_order"] in ((0, 1, 1, 4), [0, 1, 1, 4])
    assert "ma.S.L4" in fit.coefficients


def test_sarima_requires_active_seasonal_and_period():
    y = np.random.default_rng(1).standard_normal(60)
    with pytest.raises(FitRefusal) as ei:
        fit_series("sarima", uni(y), {"p": 1, "d": 0, "q": 0, "P": 0, "D": 0,
                                       "Q": 0, "s": 4, "trend": "c"})
    assert ei.value.code == "invalid_orders"
    with pytest.raises(FitRefusal):
        fit_series("sarima", uni(y), {"p": 1, "d": 0, "q": 0, "P": 1, "D": 0,
                                       "Q": 0, "s": 1, "trend": "c"})
    # seasonal terms under a non-seasonal variant must also refuse
    with pytest.raises(FitRefusal):
        fit_series("arima", uni(y), {"p": 1, "d": 1, "q": 1, "P": 1, "D": 0,
                                      "Q": 0, "s": 4, "trend": "n"})


def test_ar_rejects_seasonal_terms_and_ma_terms():
    y = np.random.default_rng(2).standard_normal(80)
    with pytest.raises(FitRefusal):
        fit_series("ar", uni(y), {"p": 1, "q": 1, "trend": "c"})
    with pytest.raises(FitRefusal):
        fit_series("ar", uni(y), {"p": 1, "s": 4, "trend": "c"})
    with pytest.raises(FitRefusal):
        fit_series("ma", uni(y), {"q": 1, "p": 1, "trend": "c"})


def test_state_space_rejects_string_coercion_and_unknown_settings():
    y = np.random.default_rng(2).standard_normal(80)
    with pytest.raises(FitRefusal):
        fit_series("ar", uni(y), {"p": "2", "trend": "c"})
    with pytest.raises(FitRefusal):
        fit_series("ar", uni(y), {"p": 1.5, "trend": "c"})
    with pytest.raises(FitRefusal) as ei:
        fit_series("ar", uni(y), {"p": 1, "trend": "banana"})
    assert ei.value.code == "invalid_setting"
    with pytest.raises(FitRefusal):
        fit_series("ar", uni(y), {"p": 1, "trend": "c", "bogus": 1})


def test_state_space_trend_with_differencing_rejected():
    rng = np.random.default_rng(4)
    walk = np.cumsum(rng.standard_normal(120))
    # With total differencing >= 2 the SARIMAX 'c' (constant after differencing)
    # is eliminated by another difference; the adapter refuses the ambiguous
    # mapping instead of silently dropping the deterministic term.
    with pytest.raises(FitRefusal) as ei:
        fit_series("sarima", uni(walk), {"p": 1, "d": 1, "q": 0, "P": 0,
                                          "D": 1, "Q": 1, "s": 4, "trend": "c"})
    assert ei.value.code == "trend_incompatible_with_differencing"
    # d=1, D=0, trend 'c' is the SARIMAX drift convention and is allowed.
    fit = fit_series("arima", uni(walk), {"p": 1, "d": 1, "q": 1, "trend": "c"})
    assert_public(fit, "arima")


def test_univariate_rejects_multi_or_missing_columns():
    p = multi({"y": np.random.randn(60), "z": np.random.randn(60)})
    with pytest.raises(FitRefusal):
        fit_series("ar", p, {"p": 1, "trend": "c"})
    # explicit dependent selection is the declared way to use a wider frame
    fit = fit_series("ar", p, {"p": 1, "trend": "c", "dependent": "y"})
    assert_public(fit, "ar")
    p2 = uni(np.random.randn(60))
    p2.frame = p2.frame.rename(columns={"y": "other"})
    with pytest.raises(FitRefusal):
        fit_series("ar", p2, {"p": 1, "trend": "c", "dependent": "y"})


def test_unknown_variant_and_structural_vecm_not_in_series_family():
    y = uni(np.random.default_rng(0).standard_normal(60))
    with pytest.raises(FitRefusal):
        fit_series("bogus", y, {})
    # Structural VECM belongs to R leaf: refuse, never substitute VECM/SVAR
    p = multi({"a": np.cumsum(np.random.randn(60)), "b": np.cumsum(np.random.randn(60))})
    with pytest.raises(FitRefusal) as ei:
        fit_series("structural_vecm", p, {"k_ar_diff": 1, "coint_rank": 1,
                                           "deterministic": "co"})
    assert ei.value.code == "variant_not_in_family"


# --------------------------------------------------------------------------
# Calendar contiguity / domain / sample adequacy
# --------------------------------------------------------------------------

def test_noncontiguous_calendar_rejected():
    rng = np.random.default_rng(6)
    y = rng.standard_normal(60)
    p = uni(y)
    periods = np.arange(60, dtype=float)
    periods[30:] += 1  # gap: period 30 missing
    p.periods = periods
    with pytest.raises(FitRefusal) as ei:
        fit_series("ar", p, {"p": 1, "trend": "c"})
    assert ei.value.code == "noncontiguous_calendar"


def test_duplicate_and_unsorted_periods_rejected():
    y = np.random.default_rng(6).standard_normal(60)
    p = uni(y); p.periods = np.arange(60, dtype=float); p.periods[10] = p.periods[9]
    with pytest.raises(FitRefusal):
        fit_series("ar", p, {"p": 1, "trend": "c"})
    p2 = uni(y); p2.periods = -np.arange(60, dtype=float)
    with pytest.raises(FitRefusal):
        fit_series("ar", p2, {"p": 1, "trend": "c"})


def test_missing_periods_information_refused_not_imputed():
    y = np.random.default_rng(6).standard_normal(60).astype(object)
    y[15] = np.nan; y[16] = np.nan
    p = uni(np.array(y, dtype=float))
    with pytest.raises(FitRefusal) as ei:
        fit_series("ar", p, {"p": 1, "trend": "c"})
    assert ei.value.code == "noncontiguous_calendar"


def test_insufficient_observations_refused():
    y = np.random.default_rng(6).standard_normal(8)
    with pytest.raises(FitRefusal) as ei:
        fit_series("ar", uni(y), {"p": 3, "trend": "ct"})
    assert ei.value.code == "insufficient_observations"


def test_nonfinite_and_constant_series_refused():
    y = np.random.default_rng(6).standard_normal(60); y[3] = np.inf
    with pytest.raises(FitRefusal):
        fit_series("ar", uni(y), {"p": 1, "trend": "c"})
    with pytest.raises(FitRefusal):
        fit_series("garch", uni(np.ones(80)), {"p": 1, "q": 1, "mean": "constant",
                                                "dist": "normal"})


def test_settings_none_uses_defaults():
    y = np.random.default_rng(6).standard_normal(100)
    fit = fit_series("ar", uni(y), None)
    assert_public(fit, "ar")
    assert fit.metrics["applied_settings"]["p"] == 1


# --------------------------------------------------------------------------
# Volatility: ARCH / GARCH / TARCH / EGARCH / GJR via arch
# --------------------------------------------------------------------------

def garch_dgp(n=400, seed=13):
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n)
    y = np.zeros(n); s2 = 0.5
    for t in range(n):
        y[t] = np.sqrt(s2) * eps[t]
        if t > 0:
            s2 = 0.05 + 0.15 * y[t - 1] ** 2 + 0.8 * s2
    return y


def arch_manual_llf(fit):
    vol = fit.design.ravel() if fit.design is not None else None
    assert vol is not None
    z = fit.standardized_residuals.ravel()
    assert np.all(vol > 0)
    return float(-0.5 * np.sum(np.log(2 * math.pi) + 2 * np.log(vol) + z ** 2))


def test_garch_recovers_and_binds():
    y = garch_dgp()
    fit = fit_series("garch", uni(y), {"p": 1, "q": 1, "mean": "constant",
                                       "dist": "normal"})
    assert_public(fit, "garch")
    assert fit.engine.startswith("arch")
    assert fit.coefficients["alpha[1]"] == pytest.approx(0.15, abs=0.1)
    assert fit.coefficients["beta[1]"] == pytest.approx(0.8, abs=0.15)
    assert tuple(fit.design_names) == ("conditional_volatility",)
    llf = arch_manual_llf(fit)
    assert fit.metrics["loglikelihood"] == pytest.approx(llf, rel=1e-9, abs=1e-6)
    k = len(fit.coefficients)
    for key, val in ic(llf, k, fit.nobs).items():
        assert fit.metrics[key] == pytest.approx(val, rel=1e-9, abs=1e-6)
    assert fit.metrics["power"] == 2.0
    assert fit.metrics["o"] == 0
    # standardized residuals: exactly resid/vol
    vol = fit.design.ravel()
    assert np.allclose(fit.standardized_residuals.ravel(),
                       fit.residuals.ravel() / vol, atol=1e-10)
    assert fit.convergence.get("converged") is True


def test_arch_pure_and_requires_shock_lag():
    y = garch_dgp()
    fit = fit_series("arch", uni(y), {"p": 2, "q": 0, "o": 0, "mean": "constant",
                                       "dist": "normal"})
    assert_public(fit, "arch")
    assert "beta[1]" not in fit.coefficients
    assert fit.metrics["power"] == 2.0
    with pytest.raises(FitRefusal) as ei:
        fit_series("arch", uni(y), {"p": 0, "mean": "constant", "dist": "normal"})
    assert ei.value.code == "invalid_orders"
    with pytest.raises(FitRefusal):
        fit_series("arch", uni(y), {"p": 1, "q": 1, "mean": "constant",
                                     "dist": "normal"})


def test_tarch_power_one_with_asymmetry_required():
    y = garch_dgp()
    fit = fit_series("tarch", uni(y), {"p": 1, "o": 1, "q": 1,
                                        "mean": "constant", "dist": "normal"})
    assert_public(fit, "tarch")
    assert fit.metrics["power"] == 1.0
    assert fit.metrics["o"] == 1
    assert "gamma[1]" in fit.coefficients
    llf = arch_manual_llf(fit)
    assert fit.metrics["loglikelihood"] == pytest.approx(llf, rel=1e-9, abs=1e-6)
    # symmetric fit must not pass as TARCH
    with pytest.raises(FitRefusal):
        fit_series("tarch", uni(y), {"p": 1, "o": 0, "q": 1,
                                      "mean": "constant", "dist": "normal"})
    # power override must be refused (exact power pinned by variant)
    with pytest.raises(FitRefusal):
        fit_series("tarch", uni(y), {"p": 1, "o": 1, "q": 1, "power": 2.0,
                                      "mean": "constant", "dist": "normal"})


def test_gjr_power_two_with_asymmetry_required():
    y = garch_dgp()
    fit = fit_series("gjr_garch", uni(y), {"p": 1, "o": 1, "q": 1,
                                            "mean": "constant", "dist": "normal"})
    assert_public(fit, "gjr_garch")
    assert fit.metrics["power"] == 2.0
    assert "gamma[1]" in fit.coefficients
    with pytest.raises(FitRefusal):
        fit_series("gjr_garch", uni(y), {"p": 1, "o": 0, "q": 1,
                                          "mean": "constant", "dist": "normal"})
    with pytest.raises(FitRefusal):
        fit_series("gjr_garch", uni(y), {"p": 1, "o": 1, "q": 1, "power": 1.0,
                                          "mean": "constant", "dist": "normal"})


def test_garch_requires_both_orders_and_symmetric():
    y = garch_dgp()
    with pytest.raises(FitRefusal):
        fit_series("garch", uni(y), {"p": 1, "q": 0, "mean": "constant",
                                      "dist": "normal"})
    with pytest.raises(FitRefusal):
        fit_series("garch", uni(y), {"p": 1, "q": 1, "o": 1, "mean": "constant",
                                      "dist": "normal"})


def test_egarch_log_variance_and_orders():
    y = garch_dgp()
    fit = fit_series("egarch", uni(y), {"p": 1, "o": 1, "q": 1,
                                         "mean": "constant", "dist": "normal"})
    assert_public(fit, "egarch")
    assert fit.metrics["p"] == 1 and fit.metrics["o"] == 1 and fit.metrics["q"] == 1
    assert "gamma[1]" in fit.coefficients
    llf = arch_manual_llf(fit)
    assert fit.metrics["loglikelihood"] == pytest.approx(llf, rel=1e-9, abs=1e-6)
    with pytest.raises(FitRefusal):
        fit_series("egarch", uni(y), {"p": 0, "o": 0, "q": 0,
                                       "mean": "constant", "dist": "normal"})


def test_volatility_mean_and_dist_domains():
    y = garch_dgp()
    fit_t = fit_series("garch", uni(y, name="ret"), {"p": 1, "q": 1,
                                                      "mean": "zero", "dist": "t"})
    assert_public(fit_t, "garch")
    assert "nu" in fit_t.coefficients
    assert fit_t.coefficients["nu"] > 2.0
    fit_ar = fit_series("garch", uni(y), {"p": 1, "q": 1, "mean": "ar",
                                           "mean_lags": 1, "dist": "normal"})
    assert_public(fit_ar, "garch")
    # AR mean consumes leading rows: fitted rows exclude them exactly
    assert fit_ar.nobs == len(y) - 1
    assert fit_ar.row_ids[0] == "r1"
    with pytest.raises(FitRefusal):
        fit_series("garch", uni(y), {"p": 1, "q": 1, "mean": "har",
                                      "dist": "normal"})
    with pytest.raises(FitRefusal):
        fit_series("garch", uni(y), {"p": 1, "q": 1, "mean": "constant",
                                      "dist": "skewt"})
    with pytest.raises(FitRefusal):
        fit_series("garch", uni(y), {"p": 1, "q": 1, "mean": "constant",
                                      "dist": "normal", "x": 1})


def test_volatility_rejects_nonfinite_and_too_short():
    y = garch_dgp(n=30)
    with pytest.raises(FitRefusal):
        fit_series("garch", uni(y), {"p": 2, "q": 2, "mean": "constant",
                                      "dist": "normal"})


# --------------------------------------------------------------------------
# Multivariate: VAR / VARX / SVAR / VECM via statsmodels
# --------------------------------------------------------------------------

def var_dgp(n=200, seed=21):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, 2))
    y = np.zeros((n, 2))
    for t in range(2, n):
        y[t, 0] = 0.5 * y[t - 1, 0] + 0.1 * y[t - 1, 1] + 0.2 * y[t - 2, 0] + e[t, 0]
        y[t, 1] = 0.6 * y[t - 1, 1] + 0.1 * y[t - 2, 1] + 0.5 * e[t, 0] \
            + math.sqrt(0.75) * e[t, 1]
    return y


def ols_design(Y, X):
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return beta, Y - X @ beta


def test_var_matches_equationwise_ols():
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    fit = fit_series("var", p, {"lags": 2, "trend": "c"})
    assert_public(fit, "var")
    assert fit.engine.startswith("statsmodels")
    # fitted rows: VAR(2) drops first 2 periods
    assert fit.nobs == len(y) - 2
    assert fit.row_ids[0] == "r2"
    # independent OLS: [const, L1.y1, L1.y2, L2.y1, L2.y2]
    X = np.column_stack([np.ones(len(y) - 2),
                         np.concatenate([y[1:-1, 0:1], y[1:-1, 1:2]], axis=1),
                         np.concatenate([y[:-2, 0:1], y[:-2, 1:2]], axis=1)])
    beta, resid = ols_design(y[2:], X)
    assert np.allclose(fit.residuals, resid, atol=1e-10)
    # coefficient binding: names encode equation
    assert fit.coefficients["y1.const"] == pytest.approx(beta[0, 0], abs=1e-10)
    assert fit.coefficients["y1.L1.y1"] == pytest.approx(beta[1, 0], abs=1e-10)
    assert fit.coefficients["y2.L1.y2"] == pytest.approx(beta[2, 1], abs=1e-10)
    # design is the exact regressor matrix (const + lagged endog)
    assert np.allclose(fit.design, X, atol=1e-12)
    # loglik: VAR convention -n/2*(k log2pi + logdet Sigma_mle + k)
    n_, k_ = resid.shape
    S_mle = resid.T @ resid / n_
    llf = -n_ / 2 * (k_ * math.log(2 * math.pi) + np.linalg.slogdet(S_mle)[1] + k_)
    assert fit.metrics["loglikelihood"] == pytest.approx(llf, rel=1e-9, abs=1e-6)
    # covariance stored is the df-adjusted sigma_u (resid.T@resid/df_resid)
    df_resid = n_ - X.shape[1]
    assert np.allclose(np.asarray(fit.covariance, dtype=float),
                       resid.T @ resid / df_resid, atol=1e-10)
    assert fit.metrics["sigma_u_mle_det"] == pytest.approx(
        float(np.linalg.det(S_mle)), rel=1e-9)
    # ICs: Lutkepohl per-obs convention recorded verbatim
    ld = np.linalg.slogdet(S_mle)[1]
    free = 2 * 2 ** 2 + 2 * 1
    assert fit.metrics["aic"] == pytest.approx(ld + 2.0 / n_ * free, rel=1e-9)
    assert fit.metrics["bic"] == pytest.approx(
        ld + math.log(n_) / n_ * free, rel=1e-9)


def test_var_rejects_single_column_and_bad_trend():
    y = var_dgp()
    with pytest.raises(FitRefusal):
        fit_series("var", uni(y[:, 0]), {"lags": 1, "trend": "c"})
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    with pytest.raises(FitRefusal) as ei:
        fit_series("var", p, {"lags": 1, "trend": "t"})
    assert ei.value.code == "invalid_setting"
    with pytest.raises(FitRefusal) as ei2:
        fit_series("var", p, {"lags": 0, "trend": "c"})
    assert ei2.value.code == "invalid_setting"
    with pytest.raises(FitRefusal):
        fit_series("var", p, {"lags": "2", "trend": "c"})


def test_var_rank_deficient_system_refused():
    rng = np.random.default_rng(1)
    a = np.cumsum(rng.standard_normal(120))
    p = multi({"y1": a, "y2": 2 * a})  # perfectly collinear system
    with pytest.raises(FitRefusal):
        fit_series("var", p, {"lags": 1, "trend": "c"})


def test_varx_lagged_exog_timing_exact():
    rng = np.random.default_rng(31)
    n = 200
    x = np.cumsum(rng.standard_normal(n) * 0.3)
    y = var_dgp(n=n, seed=31)
    # rebuild with x effect lagged by 1 (declared exog_lags=1)
    yy = y.copy()
    yy[2:, 0] += 0.4 * x[1:-1]
    p = multi({"y1": yy[:, 0], "y2": yy[:, 1], "x": x})
    fit = fit_series("varx", p, {"lags": 1, "trend": "c", "exog": ["x"],
                                  "exog_lags": 1})
    assert_public(fit, "varx")
    # VARX(1) with exog lag 1: first fitted row is t=1 (y_{t-1} and x_{t-1}
    # share the single burn-in row); lagged exog never crosses the calendar.
    assert fit.row_ids[0] == "r1"
    assert fit.nobs == n - 1
    # independent OLS with design [const, x_{t-1}, y1,y2 lags]
    Y = yy[1:]
    X = np.column_stack([np.ones(n - 1), x[:-1], yy[:-1]])
    beta, resid = ols_design(Y, X)
    assert np.allclose(fit.residuals, resid, atol=1e-10)
    assert fit.coefficients["y1.x.L1"] == pytest.approx(beta[1, 0], abs=1e-10)
    assert np.allclose(fit.design, X, atol=1e-12)


def test_varx_requires_exog_declaration_and_rejects_endogenous_as_exog():
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1], "x": np.random.randn(len(y))})
    with pytest.raises(FitRefusal) as ei:
        fit_series("varx", p, {"lags": 1, "trend": "c"})
    assert ei.value.code == "missing_exog"
    # endogenous-as-exogenous with an explicit system declaration
    with pytest.raises(FitRefusal):
        fit_series("varx", p, {"lags": 1, "trend": "c", "exog": ["y1"],
                                "exog_lags": 0, "endogenous": ["y1", "y2"]})
    # exog naming an absent column
    with pytest.raises(FitRefusal):
        fit_series("varx", p, {"lags": 1, "trend": "c", "exog": ["nope"],
                                "exog_lags": 0})
    with pytest.raises(FitRefusal):
        fit_series("var", p, {"lags": 1, "trend": "c", "exog": ["x"]})
    # valid strictly-exogenous VARX on the same frame (x outside system)
    fit = fit_series("varx", p, {"lags": 1, "trend": "c", "exog": ["x"],
                                  "exog_lags": 0, "endogenous": ["y1", "y2"]})
    assert_public(fit, "varx")
    assert "y1.x" in fit.coefficients


def test_svar_implied_reduced_form_matches_var():
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    A = [[1, "E"], [0, 1]]
    svar = fit_series("svar", p, {"lags": 2, "trend": "c", "svar_type": "A",
                                   "A": A})
    assert_public(svar, "svar")
    var = fit_series("var", p, {"lags": 2, "trend": "c"})
    assert svar.row_ids == var.row_ids
    assert np.allclose(svar.residuals, var.residuals, atol=1e-8)
    assert svar.metrics["loglikelihood"] == pytest.approx(
        var.metrics["loglikelihood"], rel=1e-9, abs=1e-6)
    # structural restriction binding: A free element recorded, Sigma diagonalized
    assert svar.metrics["structural_A"] == [[1.0, svar.coefficients["A[0,1]"]],
                                             [0.0, 1.0]]
    S = np.asarray(svar.covariance, dtype=float)
    Am = np.asarray(svar.metrics["structural_A"], dtype=float)
    # A-type (B=I): A Sigma A' off-diagonal restrictions bind to zero
    # (structural shocks uncorrelated); diagonal is free (B=I normalization).
    D = Am @ S @ Am.T
    assert abs(D[0, 1]) < 1e-8


def test_svar_requires_restrictions_and_identification():
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    with pytest.raises(FitRefusal) as ei:
        fit_series("svar", p, {"lags": 1, "trend": "c", "svar_type": "A"})
    assert ei.value.code == "missing_restrictions"
    # no free parameters at all -> unidentified
    with pytest.raises(FitRefusal) as ei2:
        fit_series("svar", p, {"lags": 1, "trend": "c", "svar_type": "AB",
                                "A": [[1, 0], [0, 1]], "B": [[1, 0], [0, 1]]})
    assert ei2.value.code == "svar_unidentified"
    # bad token
    with pytest.raises(FitRefusal):
        fit_series("svar", p, {"lags": 1, "trend": "c", "svar_type": "A",
                                "A": [[1, "X"], [0, 1]]})
    # implied ordering without declaration must not be invented
    with pytest.raises(FitRefusal):
        fit_series("svar", p, {"lags": 1, "trend": "c"})


def test_svar_b_type_and_normalization_recorded():
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    B = [["E", 0], ["E", "E"]]
    fit = fit_series("svar", p, {"lags": 1, "trend": "c", "svar_type": "B",
                                  "B": B})
    assert_public(fit, "svar")
    assert fit.metrics["svar_type"] == "B"
    assert "shock_normalization" in fit.metrics
    # B-type implied Sigma: B B' == adjusted sigma_u
    Bm = np.asarray(fit.metrics["structural_B"], dtype=float)
    S = np.asarray(fit.covariance, dtype=float)
    assert np.allclose(Bm @ Bm.T, S, atol=1e-6)


def test_svar_ab_type_implied_covariance():
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    fit = fit_series("svar", p, {"lags": 1, "trend": "c", "svar_type": "AB",
                                  "A": [[1, "E"], [0, 1]],
                                  "B": [["E", 0], [0, "E"]]})
    assert_public(fit, "svar")
    Am = np.asarray(fit.metrics["structural_A"], dtype=float)
    Bm = np.asarray(fit.metrics["structural_B"], dtype=float)
    S = np.asarray(fit.covariance, dtype=float)
    # engine identity on df-adjusted sigma_u: A Sigma A' == B B'
    # (optimizer tolerance ~1e-6; use a binding tolerance, not exactness)
    assert np.allclose(Am @ S @ Am.T, Bm @ Bm.T, atol=1e-4, rtol=1e-3)


def vecm_dgp(n=250, seed=41):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, 2))
    y = np.zeros((n, 2))
    for t in range(2, n):
        y[t, 0] = y[t - 1, 0] + (-0.3) * (y[t - 1, 0] - 0.7 * y[t - 1, 1]) + e[t, 0]
        y[t, 1] = y[t - 1, 1] + 0.1 * (y[t - 1, 0] - 0.7 * y[t - 1, 1]) + e[t, 1]
    return y


def test_vecm_interior_rank_and_reconstruction():
    y = vecm_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    fit = fit_series("vecm", p, {"k_ar_diff": 1, "coint_rank": 1,
                                  "deterministic": "co"})
    assert_public(fit, "vecm")
    assert fit.metrics["coint_rank"] == 1
    assert fit.metrics["k_ar_diff"] == 1
    # fitted rows: levels order p = k_ar_diff+1 = 2 -> first row r2
    assert fit.row_ids[0] == "r2"
    assert fit.nobs == len(y) - 2
    assert fit.design is not None and fit.design.shape[0] == fit.nobs
    # reconstruction: DeltaY rows == fitted + resid (design = fitted values)
    dY = np.diff(y, axis=0)[1:]  # align: fitted rows t>=2 -> DeltaY_t
    assert dY.shape == fit.residuals.shape
    assert np.allclose(dY, fit.design + fit.residuals, atol=1e-8)
    # independent manual reconstruction from alpha/beta/gamma/det coefficients
    alpha = np.array([fit.coefficients["alpha.y1"], fit.coefficients["alpha.y2"]])
    beta = np.array([fit.coefficients["beta.y1"], fit.coefficients["beta.y2"]])
    gamma = np.array([[fit.coefficients["gamma.L1.y1.y1"],
                       fit.coefficients["gamma.L1.y1.y2"]],
                      [fit.coefficients["gamma.L1.y2.y1"],
                       fit.coefficients["gamma.L1.y2.y2"]]])
    det = np.array([fit.coefficients["det0.y1"], fit.coefficients["det0.y2"]])
    pred = np.array([alpha * (beta @ y[t - 1]) + gamma @ (y[t - 1] - y[t - 2])
                     + det for t in range(2, len(y))])
    assert np.allclose(pred, fit.design, atol=1e-8)
    # beta normalization: first element 1
    beta = [fit.coefficients["beta.y1"], fit.coefficients["beta.y2"]]
    assert beta[0] == pytest.approx(1.0)
    # alpha recorded; covariance is residual MLE (ddof=0)
    S = np.asarray(fit.covariance, dtype=float)
    assert np.allclose(S, fit.residuals.T @ fit.residuals / fit.nobs, atol=1e-10)
    assert np.isfinite(fit.metrics["loglikelihood"])


def test_vecm_rejects_rank_zero_full_and_bad_deterministics():
    y = vecm_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    for rank in (0, 2):
        with pytest.raises(FitRefusal) as ei:
            fit_series("vecm", p, {"k_ar_diff": 1, "coint_rank": rank,
                                    "deterministic": "co"})
        assert ei.value.code == "invalid_coint_rank"
    with pytest.raises(FitRefusal):
        fit_series("vecm", p, {"k_ar_diff": 1, "coint_rank": 1,
                                "deterministic": "banana"})
    with pytest.raises(FitRefusal):
        fit_series("vecm", p, {"k_ar_diff": 0, "coint_rank": 1,
                                "deterministic": "co"})


def test_vecm_all_deterministic_placements_fit():
    y = vecm_dgp()
    for det in ("n", "co", "ci", "lo", "li"):
        p = multi({"y1": y[:, 0], "y2": y[:, 1]})
        fit = fit_series("vecm", p, {"k_ar_diff": 1, "coint_rank": 1,
                                     "deterministic": det})
        assert_public(fit, "vecm")
        dY = np.diff(y, axis=0)[1:]
        assert np.allclose(dY, fit.design + fit.residuals, atol=1e-8)


def test_multivariate_calendar_and_domain_refusals():
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    p.periods = np.arange(len(y), dtype=float)
    p.periods[50:] += 1
    with pytest.raises(FitRefusal) as ei:
        fit_series("var", p, {"lags": 1, "trend": "c"})
    assert ei.value.code == "noncontiguous_calendar"
    p2 = multi({"y1": y[:, 0], "y2": y[:, 1]})
    p2.frame.iloc[10, 0] = np.nan
    with pytest.raises(FitRefusal):
        fit_series("var", p2, {"lags": 1, "trend": "c"})


def test_multivariate_settings_must_be_typed():
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    with pytest.raises(FitRefusal):
        fit_series("var", p, {"lags": 1, "trend": "c", "bogus": 1})
    with pytest.raises(FitRefusal):
        fit_series("var", p, {"lags": 1.0, "trend": "c"})


def test_engine_unavailable_is_distinct_from_refusal():
    # Adverse-control seam check: missing optional engine import surfaces
    # AdapterUnavailable, never FitRefusal. Simulated by requesting a variant
    # whose family module is present but with a poisoned sys.modules entry.
    import econo.estimators.series as series_mod
    saved = sys.modules.get("arch")
    sys.modules["arch"] = None  # forces ImportError on `import arch`
    try:
        y = garch_dgp(n=120)
        with pytest.raises(AdapterUnavailable):
            series_mod.fit_series("garch", uni(y), {"p": 1, "q": 1,
                                                     "mean": "constant",
                                                     "dist": "normal"})
    finally:
        if saved is None:
            sys.modules.pop("arch", None)
        else:
            sys.modules["arch"] = saved


def test_non_series_variant_ids_refused_cleanly():
    p = uni(np.random.default_rng(0).standard_normal(60))
    for vid in ("ols", "fixed_effects", "panel_var", "arellano_bond",
                "panel_ardl_pmg", "tobit"):
        with pytest.raises(FitRefusal) as ei:
            fit_series(vid, p, {})
        assert ei.value.code == "variant_not_in_family"
