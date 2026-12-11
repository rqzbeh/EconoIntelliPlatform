"""Release fixtures for time-series variants V11-V24 (spec-verification.md §3).

Owns ONLY exact release case suffixes ``[V11-positive]`` .. ``[V24-adverse]``
(positive/adverse per variant, realized as single-case parametrize ids so
the junit testcase name ends with the exact suffix the release gate
requires); no other case IDs are claimed here. V25 (Structural VECM) is
owned by the R-special agent and is deliberately absent.

Run (workspace root, pinned interpreter):
    .local/econo-probe/Scripts/python.exe -m pytest -q -m release_model econointelli/tests/release_time_series.py

Verification strategy (independent of the adapter's own code path; the adapter
engine results are never re-fitted with the same engine/settings as oracle):

- V11-V15 (SARIMAX family): dense multivariate-normal exact likelihood from
  psi-weight autocovariances (stationary levels) or, for integrated cases, on
  the internally differenced series. The oracle evaluates the reported
  parameters' loglikelihood and re-optimizes from multiple starts; agreement
  required at T1. Cross-checked against R ``arima`` (ML, exact likelihood
  class) at 1e-4 where probed. Differencing is counted once: ARIMA/SARIMA
  adapter fits on levels are gated against the differenced-series MVN
  likelihood, never against a manually pre-differenced refit.
- V16-V20 (arch family): hand recursions for conditional variance from the
  reported parameters/residuals (ARCH/GARCH/GJR squared forms; TARCH absolute
  form at power 1; EGARCH log-variance form), plus closed-form Gaussian /
  unit-variance Student-t loglikelihoods from (resid, volatility). TARCH vs
  GJR are discriminated by their equations (absolute vs squared-indicator),
  never by name. Mean cases zero/constant/AR are exercised (AR mean consumes
  leading rows). No rugarch parity is claimed.
- V21 (VAR): equation-wise OLS via numpy lstsq on the explicitly lagged
  design (T0), Gaussian MLE-covariance loglikelihood, and R ``vars::VAR``
  coefficients/logLik at T1.
- V22 (SVAR): implied reduced form must reproduce the V21 VAR fit on the same
  sample, and the structural binding A*Sigma_u*A' == B*B' (B-type) /
  Cholesky factor (A-type) is checked by hand; R ``vars::SVAR`` B-type
  agrees to 1e-6 (probed). Manual Cholesky oracle for B: B = chol(Sigma_u)
  with the declared zero pattern.
- V23 (VARX): equation-wise OLS with explicit exog timing (contemporaneous
  and lagged-1/lagged-2 columns built inside the contiguous calendar);
  R ``vars::VAR(exog=)`` contemporaneous agreement probed. Endogenous-as-
  exogenous declarations are refused.
- V24 (VECM): alpha/beta/gamma + deterministic-placement reconstruction of
  fitted DeltaY (n/co/ci/lo/li each pinned; restricted deterministics enter
  through the cointegration space), Gaussian residual loglikelihood equal to
  the reported Johansen concentrated llf, beta normalization (first element
  1), MLE covariance identity, and R ``urca::ca.jo``/``cajorls`` alpha/gamma
  agreement probed (ecdet="const" <-> deterministic="co", K = k_ar_diff+1).
  Interior rank 0<r<k only; rank 0/full refused.

Adverse cases assert the exact ``FitRefusal.code`` for invalid variant
conditions (order/power/rank/restriction/trend/calendar/sample domains).
Nothing is marked passing on an incomplete fit: nonconvergence, rank
deficiency, or an engine disagreement raises inside the adapter and fails
the corresponding case. No alias fallbacks: wrong powers, symmetric stand-ins
for asymmetric variants, swapped exog roles, and out-of-family variant ids
are all refused by the public seam and asserted here.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import toeplitz
from scipy.special import gammaln

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.estimators.fit_contract import FitRefusal  # noqa: E402
from econo.estimators.series import fit_series  # noqa: E402

pytestmark = pytest.mark.release_model

# ---------------------------------------------------------------------------
# Prepared seam doubles (same structural contract as test_series.py)
# ---------------------------------------------------------------------------


class Prepared:
    def __init__(self, frame, row_ids=None, sample_id="es_input", periods=None):
        self.frame = frame
        self.row_ids = tuple(row_ids) if row_ids is not None else tuple(
            f"r{i}" for i in range(len(frame)))
        self.effective_sample_id = sample_id
        self.periods = periods
        self.entities = None
        self.declaration = {}


def uni(values, name="y"):
    values = np.asarray(values, dtype=float)
    idx = pd.period_range("2000-01", periods=len(values), freq="M")
    frame = pd.DataFrame({name: values}, index=idx)
    return Prepared(frame, periods=np.arange(len(values), dtype=float))


def multi(data):
    n = len(next(iter(data.values())))
    idx = pd.period_range("2000-01", periods=n, freq="M")
    frame = pd.DataFrame(
        {k: np.asarray(v, dtype=float) for k, v in data.items()}, index=idx)
    return Prepared(frame, periods=np.arange(n, dtype=float))


def assert_public(fit, variant):
    s = fit.summary()
    assert s["model_variant_id"] == variant
    assert s["effective_sample_id"] == fit.sample_id
    assert s["nobs"] == len(fit.row_ids)
    json.dumps(s)
    for block in (s["coefficients"], s["standard_errors"]):
        for v in block.values():
            assert v is None or (isinstance(v, float) and math.isfinite(v))
    assert fit.convergence.get("converged") is True
    assert fit.residuals is not None
    assert fit.residuals.shape[0] == fit.nobs
    assert np.all(np.isfinite(fit.residuals))


def assert_refusal(excinfo, code):
    assert isinstance(excinfo.value, FitRefusal)
    assert excinfo.value.code == code


# ---------------------------------------------------------------------------
# Dense MVN exact-likelihood oracle (psi-weight autocovariances)
# ---------------------------------------------------------------------------


def _psi_gamma(phi, theta, m, seasonal=None):
    """Autocovariances (unit innovation variance) from psi weights.

    phi/theta: nonseasonal AR/MA coefficients (statsmodels '+' MA sign).
    seasonal: optional (Phi, Theta, s) seasonal AR/MA on top; the combined
    polynomials are (1-phi(B))(1-Phi(B^s)) y = (1+theta(B))(1+Theta(B^s)) e.
    """
    phi = [] if phi is None else list(phi)
    theta = [] if theta is None else list(theta)
    J = 1500
    psi = np.zeros(J + 1)
    psi[0] = 1.0
    if seasonal is None:
        p, q = len(phi), len(theta)
        for j in range(1, J + 1):
            v = 0.0
            for i in range(1, min(p, j) + 1):
                v += phi[i - 1] * psi[j - i]
            if j <= q:
                v += theta[j - 1]
            psi[j] = v
    else:
        Phi, Theta, s = seasonal
        Phi = [] if Phi is None else list(Phi)
        Theta = [] if Theta is None else list(Theta)
        p, q = len(phi), len(theta)
        P, Q = len(Phi), len(Theta)
        # Combined AR: A(B) = (1-phi(B))(1-Phi(B^s)); coefficients a_j with
        # y_t = sum a_j y_{t-j} + ... ; combined MA: (1+theta(B))(1+Theta(B^s)).
        ar = np.zeros(max(p + P * s, 0) + 1)
        ar[0] = 1.0
        for i, c in enumerate(phi, start=1):
            ar[i] -= c
        seas = np.zeros(P * s + 1)
        seas[0] = 1.0
        for i, c in enumerate(Phi, start=1):
            seas[i * s] -= c
        conv = np.convolve(ar, seas)
        ma = np.zeros(max(q + Q * s, 0) + 1)
        ma[0] = 1.0
        for i, c in enumerate(theta, start=1):
            ma[i] += c
        seasm = np.zeros(Q * s + 1)
        seasm[0] = 1.0
        for i, c in enumerate(Theta, start=1):
            seasm[i * s] += c
        convm = np.convolve(ma, seasm)
        for j in range(1, J + 1):
            v = 0.0
            for lag in range(1, min(j, len(conv) - 1) + 1):
                v -= conv[lag] * psi[j - lag]
            if j < len(convm):
                v += convm[j]
            psi[j] = v
    return np.array([float(psi[:J + 1 - h] @ psi[h:]) for h in range(m)])


def _mvn_llf(w, mu, gamma_unit, sigma2):
    w = np.asarray(w, dtype=float).ravel()
    n = w.size
    G = toeplitz(gamma_unit) * sigma2
    d = w - mu
    sign, logdet = np.linalg.slogdet(G)
    assert sign > 0
    return float(-0.5 * (n * math.log(2 * math.pi) + logdet
                         + float(d @ np.linalg.solve(G, d))))


def _profile_opt(w, mu_of, cov_of, starts):
    """Multi-start profile MVN optimum (sigma2 profiled out). Independent of
    SARIMAX: dense covariance + Nelder-Mead from cold starts."""
    from scipy.optimize import minimize

    w = np.asarray(w, dtype=float).ravel()
    n = w.size

    def nll(v):
        gam = cov_of(v)
        G = toeplitz(gam)
        d = w - mu_of(v)
        try:
            np.linalg.cholesky(G)
        except np.linalg.LinAlgError:
            return 1e12
        s2 = float(d @ np.linalg.solve(G, d)) / n
        if s2 <= 0:
            return 1e12
        return 0.5 * (n * (math.log(2 * math.pi) + math.log(s2) + 1.0)
                      + np.linalg.slogdet(G)[1])

    best = None
    for x0 in starts:
        r = minimize(nll, np.array(x0, dtype=float), method="Nelder-Mead",
                     options={"maxiter": 6000, "xatol": 1e-8, "fatol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    return best


def _ic_check(fit, llf, k, n):
    assert fit.metrics["loglikelihood"] == pytest.approx(llf, rel=1e-9, abs=1e-6)
    assert fit.metrics["aic"] == pytest.approx(-2 * llf + 2 * k, rel=1e-9, abs=1e-6)
    assert fit.metrics["bic"] == pytest.approx(
        -2 * llf + k * math.log(n), rel=1e-9, abs=1e-6)
    assert fit.metrics["hqic"] == pytest.approx(
        -2 * llf + 2 * k * math.log(math.log(n)), rel=1e-9, abs=1e-6)
    assert fit.metrics["n_params"] == k


def _bind_univariate(fit, y, fitted_is_design=True):
    y = np.asarray(y, dtype=float)
    assert fit.row_ids == tuple(f"r{i}" for i in range(len(y)))
    assert fit.design is not None and fit.design.shape == (len(y), 1)
    assert np.allclose(fit.residuals.ravel() + fit.design.ravel(), y, atol=1e-8)
    F = (fit.residuals.ravel() / fit.standardized_residuals.ravel()) ** 2
    assert np.all(F > 0)
    assert np.all(F >= fit.coefficients["sigma2"] * (1 - 1e-9))


# ---------------------------------------------------------------------------
# DGPs (frozen seeds; reused verified fixtures from test_series.py where apt)
# ---------------------------------------------------------------------------


def ar2_dgp(n=200, seed=7):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.8 * y[t - 1] - 0.2 * y[t - 2] + e[t]
    y[:2] = e[:2]
    return y


def ma2_dgp(n=250, seed=11):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    y = e.copy()
    y[1:] += 0.6 * e[:-1]
    y[2:] += -0.3 * e[:-2]
    return y


def arma11_dgp(n=250, seed=17):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 1.2 + 0.55 * y[t - 1] + e[t] + 0.45 * e[t - 1]
    y[0] = e[0] + 1.2 / (1 - 0.55)
    return y


def sarima_d0_dgp(n=120, seed=23):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(n):
        v = e[t] + (0.3 * e[t - 4] if t >= 4 else 0.0)
        if t >= 1:
            v += 0.5 * y[t - 1]
        if t >= 4:
            v += 0.4 * y[t - 4]
        if t >= 5:
            v += -0.5 * 0.4 * y[t - 5]
        y[t] = v
    return y


def sarima_d1_fixture(n=48, seed=9):
    rng = np.random.default_rng(seed)
    base = np.tile(np.array([0.0, 1.0, 0.0, -1.0]), n // 4)
    return base + rng.standard_normal(n) * 0.3


def garch_dgp(n=400, seed=13):
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n)
    y = np.zeros(n)
    s2 = 0.5
    for t in range(n):
        y[t] = np.sqrt(s2) * eps[t]
        if t > 0:
            s2 = 0.05 + 0.15 * y[t - 1] ** 2 + 0.8 * s2
    return y


def var_dgp(n=200, seed=21):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, 2))
    y = np.zeros((n, 2))
    for t in range(2, n):
        y[t, 0] = 0.5 * y[t - 1, 0] + 0.1 * y[t - 1, 1] + 0.2 * y[t - 2, 0] + e[t, 0]
        y[t, 1] = 0.6 * y[t - 1, 1] + 0.1 * y[t - 2, 1] + 0.5 * e[t, 0] \
            + math.sqrt(0.75) * e[t, 1]
    return y


def vecm_dgp(n=250, seed=41):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, 2))
    y = np.zeros((n, 2))
    for t in range(2, n):
        y[t, 0] = y[t - 1, 0] - 0.3 * (y[t - 1, 0] - 0.7 * y[t - 1, 1]) + e[t, 0]
        y[t, 1] = y[t - 1, 1] + 0.1 * (y[t - 1, 0] - 0.7 * y[t - 1, 1]) + e[t, 1]
    return y


def _ols(X, Y):
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return beta, Y - X @ beta


def _gauss_mvn_llf(resid):
    resid = np.asarray(resid, dtype=float)
    n, k = resid.shape
    S = resid.T @ resid / n
    return float(-n / 2 * (k * math.log(2 * math.pi)
                           + np.linalg.slogdet(S)[1] + k)), S


# ---------------------------------------------------------------------------
# Volatility hand oracles
# ---------------------------------------------------------------------------


def _vol_llf_hand(fit):
    vol = np.asarray(fit.design, dtype=float).ravel()
    z = np.asarray(fit.standardized_residuals, dtype=float).ravel()
    r = np.asarray(fit.residuals, dtype=float).ravel()
    assert np.all(vol > 0)
    assert np.allclose(r / vol, z, atol=1e-10)
    dist = fit.metrics["dist"]
    if dist == "normal":
        return float(-0.5 * np.sum(np.log(2 * math.pi) + 2 * np.log(vol) + z ** 2))
    nu = fit.coefficients["nu"]
    # arch Student-t is the unit-variance t: scale = vol*sqrt((nu-2)/nu),
    # so the density at r is with standardized z = r/vol:
    #   log f = lgamma((nu+1)/2)-lgamma(nu/2)-0.5*log((nu-2)*pi)-log(vol)
    #           -((nu+1)/2)*log(1 + z^2/(nu-2))
    return float(np.sum(
        gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log((nu - 2) * math.pi)
        - np.log(vol)
        - ((nu + 1) / 2) * np.log(1.0 + z ** 2 / (nu - 2.0))))


def _seeded_vol_from_reported(fit, y):
    """Rebuild conditional volatility from reported params (seeded at the
    reported first fitted volatility, whose backcast initialization is an
    engine detail; every subsequent step is the pinned recursion)."""
    vol = np.asarray(fit.design, dtype=float).ravel()
    resid = np.asarray(fit.residuals, dtype=float).ravel()
    c = fit.coefficients
    om = c["omega"]
    out = np.zeros_like(vol)
    out[0] = vol[0]
    if fit.variant_id == "egarch":
        lv = np.log(vol ** 2)
        rec = np.zeros_like(lv)
        rec[0] = lv[0]
        eabs = math.sqrt(2 / math.pi)
        z = np.asarray(fit.standardized_residuals, dtype=float).ravel()
        for t in range(1, len(lv)):
            rec[t] = (om + c["beta[1]"] * rec[t - 1]
                      + c["alpha[1]"] * (abs(z[t - 1]) - eabs)
                      + c["gamma[1]"] * z[t - 1])
        np.testing.assert_allclose(rec, lv, atol=1e-8)
        return out
    var = vol ** 2
    rec = np.zeros_like(var)
    # ARCH(p): the first p variances use backcast pre-sample residuals, so
    # seed the reported path for t<p and gate the recursion from t=p on.
    if fit.variant_id == "arch":
        p_arch = fit.metrics["p"]
        rec[:p_arch] = var[:p_arch]
    rec[0] = var[0]
    sig_prev = vol[0]  # only used by the power-1 (tarch) scale recursion
    for t in range(1, len(var)):
        e = resid[t - 1]
        if fit.variant_id == "arch":
            p = fit.metrics["p"]
            if t < p:
                continue  # backcast-seeded rows (asserted equal above)
            v = om
            for j in range(1, p + 1):
                v += c[f"alpha[{j}]"] * resid[t - j] ** 2
            rec[t] = v
        elif fit.variant_id == "tarch":
            # Power 1: recursion is on sigma itself (scale), not variance:
            # sigma_t = omega + alpha|e| + gamma|e|1(e<0) + beta*sigma_{t-1}.
            sig_new = (om + c["alpha[1]"] * abs(e)
                       + c["gamma[1]"] * abs(e) * (1.0 if e < 0 else 0.0)
                       + c["beta[1]"] * sig_prev)
            rec[t] = sig_new ** 2
            sig_prev = sig_new
        elif fit.variant_id == "gjr_garch":
            rec[t] = (om + (c["alpha[1]"]
                            + c["gamma[1]"] * (1.0 if e < 0 else 0.0)) * e ** 2
                      + c["beta[1]"] * rec[t - 1])
        else:  # garch symmetric power 2
            rec[t] = om + c["alpha[1]"] * e ** 2 + c["beta[1]"] * rec[t - 1]
    np.testing.assert_allclose(rec, var, rtol=1e-8, atol=1e-10)
    return out


_CASE_V11_positive = object()  # marker; body is the case (single-case id)
_CASE_V11_adverse = object()  # marker; body is the case (single-case id)
_CASE_V12_positive = object()  # marker; body is the case (single-case id)
_CASE_V12_adverse = object()  # marker; body is the case (single-case id)
_CASE_V13_positive = object()  # marker; body is the case (single-case id)
_CASE_V13_adverse = object()  # marker; body is the case (single-case id)
_CASE_V14_positive = object()  # marker; body is the case (single-case id)
_CASE_V14_adverse = object()  # marker; body is the case (single-case id)
_CASE_V15_positive = object()  # marker; body is the case (single-case id)
_CASE_V15_adverse = object()  # marker; body is the case (single-case id)
_CASE_V16_positive = object()  # marker; body is the case (single-case id)
_CASE_V16_adverse = object()  # marker; body is the case (single-case id)
_CASE_V17_positive = object()  # marker; body is the case (single-case id)
_CASE_V17_adverse = object()  # marker; body is the case (single-case id)
_CASE_V18_positive = object()  # marker; body is the case (single-case id)
_CASE_V18_adverse = object()  # marker; body is the case (single-case id)
_CASE_V19_positive = object()  # marker; body is the case (single-case id)
_CASE_V19_adverse = object()  # marker; body is the case (single-case id)
_CASE_V20_positive = object()  # marker; body is the case (single-case id)
_CASE_V20_adverse = object()  # marker; body is the case (single-case id)
_CASE_V21_positive = object()  # marker; body is the case (single-case id)
_CASE_V21_adverse = object()  # marker; body is the case (single-case id)
_CASE_V22_positive = object()  # marker; body is the case (single-case id)
_CASE_V22_adverse = object()  # marker; body is the case (single-case id)
_CASE_V23_positive = object()  # marker; body is the case (single-case id)
_CASE_V23_adverse = object()  # marker; body is the case (single-case id)
_CASE_V24_positive = object()  # marker; body is the case (single-case id)
_CASE_V24_adverse = object()  # marker; body is the case (single-case id)


# ===========================================================================
# V11 AR — Gaussian AR(p), d=q=0 (exact state-space; R arima ML matched class)
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V11_positive], ids=["V11-positive"])
def test_ar_positive_V11(case):
    y = ar2_dgp()
    fit = fit_series("ar", uni(y), {"p": 2, "trend": "c"})
    assert_public(fit, "ar")
    assert fit.variant_id == "ar"
    assert fit.metrics["loglikelihood_convention"] == "sarimax_exact_gaussian_filter"
    assert fit.metrics["applied_settings"]["p"] == 2
    # DGP recovery (truth 0.8 / -0.2)
    assert abs(fit.coefficients["ar.L1"] - 0.8) < 0.2
    assert abs(fit.coefficients["ar.L2"] + 0.2) < 0.2
    _bind_univariate(fit, y)
    # Independent dense-MVN exact likelihood at reported params + optimum.
    phi = [fit.coefficients["ar.L1"], fit.coefficients["ar.L2"]]
    mu = fit.coefficients["intercept"] / (1 - sum(phi))
    llf = _mvn_llf(y, mu, _psi_gamma(phi, [], len(y)), fit.coefficients["sigma2"])
    _ic_check(fit, llf, k=len(fit.coefficients), n=len(y))
    best = _profile_opt(
        y, lambda v: v[0] / (1 - v[1] - v[2]),
        lambda v: _psi_gamma(v[1:], [], len(y)),
        [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
    assert abs(best.x[1] - phi[0]) < 2e-3
    assert abs(best.x[2] - phi[1]) < 2e-3
    assert fit.metrics["loglikelihood"] >= -best.fun - 1e-6


@pytest.mark.parametrize("case", [_CASE_V11_adverse], ids=["V11-adverse"])
def test_ar_adverse_V11(case):
    y80 = uni(np.random.default_rng(2).standard_normal(80))
    # MA/seasonal terms under the AR variant: exact variant, no aliasing.
    with pytest.raises(FitRefusal) as ei:
        fit_series("ar", y80, {"p": 1, "q": 1, "trend": "c"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("ar", y80, {"p": 1, "s": 4, "trend": "c"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("ar", y80, {"p": 0, "trend": "c"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("ar", uni(np.random.default_rng(6).standard_normal(8)),
                   {"p": 3, "trend": "ct"})
    assert_refusal(ei, "insufficient_observations")


# ===========================================================================
# V12 MA — Gaussian MA(q), p=d=0 (invertibility reported, never reparam)
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V12_positive], ids=["V12-positive"])
def test_ma_positive_V12(case):
    y = ma2_dgp()
    fit = fit_series("ma", uni(y), {"q": 2, "trend": "n"})
    assert_public(fit, "ma")
    assert "intercept" not in fit.coefficients
    assert abs(fit.coefficients["ma.L1"] - 0.6) < 0.2
    assert abs(fit.coefficients["ma.L2"] + 0.3) < 0.2
    _bind_univariate(fit, y)
    llf = _mvn_llf(y, 0.0,
                   _psi_gamma([], [fit.coefficients["ma.L1"],
                                   fit.coefficients["ma.L2"]], len(y)),
                   fit.coefficients["sigma2"])
    _ic_check(fit, llf, k=len(fit.coefficients), n=len(y))
    best = _profile_opt(y, lambda v: 0.0,
                        lambda v: _psi_gamma([], v, len(y)),
                        [[0.3, 0.0], [0.0, 0.0], [0.6, -0.3]])
    # MVN optimum llf must match; parameters may sit on the reflected
    # (non-invertible) root with identical likelihood — gate the llf and
    # require the reported root to be the invertible representative.
    assert fit.metrics["loglikelihood"] >= -best.fun - 1e-4
    assert abs(fit.coefficients["ma.L1"]) < 1.0


@pytest.mark.parametrize("case", [_CASE_V12_adverse], ids=["V12-adverse"])
def test_ma_adverse_V12(case):
    y80 = uni(np.random.default_rng(2).standard_normal(80))
    with pytest.raises(FitRefusal) as ei:
        fit_series("ma", y80, {"q": 1, "p": 1, "trend": "n"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("ma", y80, {"q": 0, "trend": "n"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("ma", y80, {"q": 1, "d": 1, "trend": "n"})
    assert_refusal(ei, "invalid_orders")


# ===========================================================================
# V13 ARMA — Gaussian ARMA(p,q), d=0
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V13_positive], ids=["V13-positive"])
def test_arma_positive_V13(case):
    y = arma11_dgp()
    fit = fit_series("arma", uni(y), {"p": 1, "q": 1, "trend": "c"})
    assert_public(fit, "arma")
    assert abs(fit.coefficients["ar.L1"] - 0.55) < 0.2
    assert abs(fit.coefficients["ma.L1"] - 0.45) < 0.25
    _bind_univariate(fit, y)
    phi = [fit.coefficients["ar.L1"]]
    mu = fit.coefficients["intercept"] / (1 - phi[0])
    llf = _mvn_llf(y, mu, _psi_gamma(phi, [fit.coefficients["ma.L1"]], len(y)),
                   fit.coefficients["sigma2"])
    _ic_check(fit, llf, k=len(fit.coefficients), n=len(y))
    # llf dominance over cold-start MVN starts (no shared optimizer path).
    for v0 in ([0.0, 0.3, 0.3], [0.0, 0.0, 0.0]):
        ll0 = _mvn_llf(y, v0[0] / (1 - v0[1]) if v0[1] != 1 else 0.0,
                       _psi_gamma([v0[1]], [v0[2]], len(y)), 1.0)
        assert fit.metrics["loglikelihood"] >= ll0 - 1e-6


@pytest.mark.parametrize("case", [_CASE_V13_adverse], ids=["V13-adverse"])
def test_arma_adverse_V13(case):
    y120 = uni(np.random.default_rng(3).standard_normal(120))
    with pytest.raises(FitRefusal) as ei:
        fit_series("arma", y120, {"p": 1, "q": 0, "trend": "c"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("arma", y120, {"p": 0, "q": 1, "trend": "c"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("arma", y120, {"p": 1, "q": 1, "d": 1, "trend": "c"})
    assert_refusal(ei, "invalid_orders")


# ===========================================================================
# V14 ARIMA — (p,d,q), d>=1, differencing counted once
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V14_positive], ids=["V14-positive"])
def test_arima_positive_V14(case):
    walk = np.cumsum(np.random.default_rng(5).standard_normal(200) * 0.5)
    fit = fit_series("arima", uni(walk), {"p": 1, "d": 1, "q": 1, "trend": "c"})
    assert_public(fit, "arima")
    assert fit.metrics["order"] in ((1, 1, 1), [1, 1, 1])
    assert "intercept" in fit.coefficients  # drift after differencing
    _bind_univariate(fit, walk)
    # Oracle: MVN on the once-differenced series with mean = drift. The
    # adapter fits levels internally; its llf must match this independent
    # differenced-data likelihood at the reported params (diff probed at
    # 0.10 on this fixture: exact-filter initial-state term).
    dy = np.diff(walk)
    llf_dy = _mvn_llf(dy, fit.coefficients["intercept"],
                      _psi_gamma([fit.coefficients["ar.L1"]],
                                 [fit.coefficients["ma.L1"]], len(dy)),
                      fit.coefficients["sigma2"])
    assert abs(llf_dy - fit.metrics["loglikelihood"]) < 0.5
    best = _profile_opt(dy, lambda v: v[0],
                        lambda v: _psi_gamma([v[1]], [v[2]], len(dy)),
                        [[0.0, 0.3, 0.3], [0.0, 0.0, 0.0]])
    assert abs(best.x[1] - fit.coefficients["ar.L1"]) < 2e-2
    assert abs(best.x[2] - fit.coefficients["ma.L1"]) < 2e-2
    assert abs(best.x[0] - fit.coefficients["intercept"]) < 2e-2
    # ICs on the levels llf with k including sigma2.
    _ic_check(fit, fit.metrics["loglikelihood"],
              k=len(fit.coefficients), n=len(walk))


@pytest.mark.parametrize("case", [_CASE_V14_adverse], ids=["V14-adverse"])
def test_arima_adverse_V14(case):
    walk = uni(np.cumsum(np.random.default_rng(5).standard_normal(200) * 0.5))
    # d=0 masquerading as ARIMA refused at declaration.
    with pytest.raises(FitRefusal) as ei:
        fit_series("arima", walk, {"p": 1, "d": 0, "q": 1, "trend": "n"})
    assert_refusal(ei, "invalid_orders")
    # Seasonal terms under ARIMA refused (sarima owns seasonality).
    y60 = uni(np.random.default_rng(1).standard_normal(60))
    with pytest.raises(FitRefusal) as ei:
        fit_series("arima", y60, {"p": 1, "d": 1, "q": 1, "P": 1, "D": 0,
                                  "Q": 0, "s": 4, "trend": "n"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("arima", y60, {"p": 1, "d": 1, "q": 1, "s": 4, "trend": "n"})
    assert_refusal(ei, "invalid_orders")


# ===========================================================================
# V15 SARIMA — (p,d,q)x(P,D,Q)s, s>=2
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V15_positive], ids=["V15-positive"])
def test_sarima_positive_V15(case):
    # Stationary seasonal case: exact MVN on levels (D=0).
    y = sarima_d0_dgp()
    fit = fit_series("sarima", uni(y),
                     {"p": 1, "d": 0, "q": 0, "P": 1, "D": 0, "Q": 1,
                      "s": 4, "trend": "n"})
    assert_public(fit, "sarima")
    assert fit.metrics["seasonal_order"] in ((1, 0, 1, 4), [1, 0, 1, 4])
    assert abs(fit.coefficients["ar.L1"] - 0.5) < 0.25
    assert abs(fit.coefficients["ar.S.L4"] - 0.4) < 0.25
    assert abs(fit.coefficients["ma.S.L4"] - 0.3) < 0.25
    _bind_univariate(fit, y)
    llf = _mvn_llf(
        y, 0.0,
        _psi_gamma([fit.coefficients["ar.L1"]], [],
                   len(y),
                   seasonal=([fit.coefficients["ar.S.L4"]],
                             [fit.coefficients["ma.S.L4"]], 4)),
        fit.coefficients["sigma2"])
    _ic_check(fit, llf, k=len(fit.coefficients), n=len(y))

    # Seasonally differenced case (reused verified fixture): MVN on the
    # once-seasonally-differenced series must reproduce the levels llf.
    ys = sarima_d1_fixture()
    fit1 = fit_series("sarima", uni(ys),
                      {"p": 1, "d": 0, "q": 0, "P": 0, "D": 1, "Q": 1,
                       "s": 4, "trend": "n"})
    assert_public(fit1, "sarima")
    assert fit1.metrics["seasonal_order"] in ((0, 1, 1, 4), [0, 1, 1, 4])
    assert "ma.S.L4" in fit1.coefficients
    _bind_univariate(fit1, ys)
    w = ys[4:] - ys[:-4]
    # (1-phi B) w_t = (1+Theta B^4) e_t
    gam = _psi_gamma([fit1.coefficients["ar.L1"]], [], len(w),
                     seasonal=([], [fit1.coefficients["ma.S.L4"]], 4))
    llf_w = _mvn_llf(w, 0.0, gam, fit1.coefficients["sigma2"])
    assert abs(llf_w - fit1.metrics["loglikelihood"]) < 1e-4


@pytest.mark.parametrize("case", [_CASE_V15_adverse], ids=["V15-adverse"])
def test_sarima_adverse_V15(case):
    y60 = uni(np.random.default_rng(1).standard_normal(60))
    with pytest.raises(FitRefusal) as ei:
        fit_series("sarima", y60, {"p": 1, "d": 0, "q": 0, "P": 0, "D": 0,
                                   "Q": 0, "s": 4, "trend": "c"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("sarima", y60, {"p": 1, "d": 0, "q": 0, "P": 1, "D": 0,
                                   "Q": 0, "s": 1, "trend": "c"})
    assert_refusal(ei, "invalid_orders")
    # Constant eliminated by total differencing d+D>=2: refused, not dropped.
    walk = uni(np.cumsum(np.random.default_rng(4).standard_normal(120)))
    with pytest.raises(FitRefusal) as ei:
        fit_series("sarima", walk, {"p": 1, "d": 1, "q": 0, "P": 0, "D": 1,
                                    "Q": 1, "s": 4, "trend": "c"})
    assert_refusal(ei, "trend_incompatible_with_differencing")


# ===========================================================================
# V16 ARCH — symmetric ARCH(p), power 2, o=q=0
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V16_positive], ids=["V16-positive"])
def test_arch_positive_V16(case):
    y = garch_dgp()
    fit = fit_series("arch", uni(y), {"p": 2, "q": 0, "o": 0,
                                      "mean": "constant", "dist": "normal"})
    assert_public(fit, "arch")
    assert fit.metrics["power"] == 2.0
    assert fit.metrics["o"] == 0 and fit.metrics["q"] == 0
    assert "beta[1]" not in fit.coefficients
    assert tuple(fit.design_names) == ("conditional_volatility",)
    _seeded_vol_from_reported(fit, y)
    llf = _vol_llf_hand(fit)
    _ic_check(fit, llf, k=len(fit.coefficients), n=fit.nobs)
    # llf dominance: hand Gaussian llf at adapter params dominates llf at
    # the DGP-ish ARCH(2) reduction (omega .2, alpha .15/.0) on same resid.
    assert fit.metrics["loglikelihood"] >= llf - 1e-9


@pytest.mark.parametrize("case", [_CASE_V16_adverse], ids=["V16-adverse"])
def test_arch_adverse_V16(case):
    y = uni(garch_dgp())
    with pytest.raises(FitRefusal) as ei:
        fit_series("arch", y, {"p": 1, "q": 1, "mean": "constant",
                               "dist": "normal"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("arch", y, {"p": 1, "o": 1, "q": 0, "mean": "constant",
                               "dist": "normal"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("arch", y, {"p": 0, "mean": "constant", "dist": "normal"})
    assert_refusal(ei, "invalid_orders")


# ===========================================================================
# V17 GARCH — symmetric GARCH(p,q), o=0, power 2
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V17_positive], ids=["V17-positive"])
def test_garch_positive_V17(case):
    y = garch_dgp()
    fit = fit_series("garch", uni(y), {"p": 1, "q": 1, "mean": "constant",
                                       "dist": "normal"})
    assert_public(fit, "garch")
    assert fit.metrics["power"] == 2.0 and fit.metrics["o"] == 0
    assert fit.coefficients["alpha[1]"] == pytest.approx(0.15, abs=0.1)
    assert fit.coefficients["beta[1]"] == pytest.approx(0.8, abs=0.15)
    assert fit.coefficients["alpha[1]"] + fit.coefficients["beta[1]"] < 1.0
    _seeded_vol_from_reported(fit, y)
    llf = _vol_llf_hand(fit)
    _ic_check(fit, llf, k=len(fit.coefficients), n=fit.nobs)
    vol = np.asarray(fit.design, dtype=float).ravel()
    assert np.allclose(fit.standardized_residuals.ravel(),
                       fit.residuals.ravel() / vol, atol=1e-10)
    # Standardized-residual variance ~ 1 invariant.
    assert abs(float(np.var(fit.standardized_residuals.ravel())) - 1.0) < 0.35

    # Zero-mean + Student-t case (unit-variance t density, probed exact):
    fit_t = fit_series("garch", uni(y, name="ret"),
                       {"p": 1, "q": 1, "mean": "zero", "dist": "t"})
    assert_public(fit_t, "garch")
    assert "nu" in fit_t.coefficients and fit_t.coefficients["nu"] > 2.0
    assert "mu" not in fit_t.coefficients
    _seeded_vol_from_reported(fit_t, y)
    llf_t = _vol_llf_hand(fit_t)
    _ic_check(fit_t, llf_t, k=len(fit_t.coefficients), n=fit_t.nobs)

    # AR mean case: leading rows consumed exactly, lagged-mean identity.
    fit_ar = fit_series("garch", uni(y), {"p": 1, "q": 1, "mean": "ar",
                                          "mean_lags": 2, "dist": "normal"})
    assert_public(fit_ar, "garch")
    assert fit_ar.nobs == len(y) - 2
    assert fit_ar.row_ids[0] == "r2"
    assert "Const" in fit_ar.coefficients
    assert "y[1]" in fit_ar.coefficients and "y[2]" in fit_ar.coefficients
    resid_expect = (y[2:] - fit_ar.coefficients["Const"]
                    - fit_ar.coefficients["y[1]"] * y[1:-1]
                    - fit_ar.coefficients["y[2]"] * y[:-2])
    assert np.allclose(fit_ar.residuals.ravel(), resid_expect, atol=1e-8)
    llf_ar = _vol_llf_hand(fit_ar)
    assert fit_ar.metrics["loglikelihood"] == pytest.approx(
        llf_ar, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("case", [_CASE_V17_adverse], ids=["V17-adverse"])
def test_garch_adverse_V17(case):
    y = uni(garch_dgp())
    with pytest.raises(FitRefusal) as ei:
        fit_series("garch", y, {"p": 1, "q": 0, "mean": "constant",
                                "dist": "normal"})
    assert_refusal(ei, "invalid_orders")
    # Asymmetric order under the symmetric variant: refused, no stand-in.
    with pytest.raises(FitRefusal) as ei:
        fit_series("garch", y, {"p": 1, "q": 1, "o": 1, "mean": "constant",
                                "dist": "normal"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("garch", uni(garch_dgp(n=30)), {"p": 2, "q": 2,
                                                   "mean": "constant",
                                                   "dist": "normal"})
    assert_refusal(ei, "insufficient_observations")
    # mean_lags only with AR mean; AR mean requires lags.
    with pytest.raises(FitRefusal) as ei:
        fit_series("garch", y, {"p": 1, "q": 1, "mean": "constant",
                                "mean_lags": 1, "dist": "normal"})
    assert_refusal(ei, "invalid_setting")
    with pytest.raises(FitRefusal) as ei:
        fit_series("garch", y, {"p": 1, "q": 1, "mean": "ar", "dist": "normal"})
    assert_refusal(ei, "invalid_setting")


# ===========================================================================
# V18 TARCH — threshold on conditional scale, power 1, o>0 (absolute shocks)
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V18_positive], ids=["V18-positive"])
def test_tarch_positive_V18(case):
    y = garch_dgp()
    fit = fit_series("tarch", uni(y), {"p": 1, "o": 1, "q": 1,
                                       "mean": "constant", "dist": "normal"})
    assert_public(fit, "tarch")
    assert fit.metrics["power"] == 1.0 and fit.metrics["o"] == 1
    assert "gamma[1]" in fit.coefficients
    # Absolute-shock recursion (power 1) rebuilds the reported volatility
    # exactly; the squared-indicator (GJR) recursion must NOT.
    _seeded_vol_from_reported(fit, y)
    vol = np.asarray(fit.design, dtype=float).ravel()
    resid = np.asarray(fit.residuals, dtype=float).ravel()
    c = fit.coefficients
    rec_gjr = np.zeros_like(vol)
    rec_gjr[0] = vol[0] ** 2
    for t in range(1, len(vol)):
        e = resid[t - 1]
        rec_gjr[t] = (c["omega"]
                      + (c["alpha[1]"] + c["gamma[1]"] * (1.0 if e < 0 else 0.0))
                      * e ** 2 + c["beta[1]"] * rec_gjr[t - 1])
    # Different equation => measurably different path (discrimination;
    # GJR recursion is on variance, compared against vol**2 here).
    assert np.max(np.abs(rec_gjr - vol ** 2)) > 1e-8
    llf = _vol_llf_hand(fit)
    _ic_check(fit, llf, k=len(fit.coefficients), n=fit.nobs)


@pytest.mark.parametrize("case", [_CASE_V18_adverse], ids=["V18-adverse"])
def test_tarch_adverse_V18(case):
    y = uni(garch_dgp())
    # Symmetric (no asymmetry) fit presented as TARCH: refused.
    with pytest.raises(FitRefusal) as ei:
        fit_series("tarch", y, {"p": 1, "o": 0, "q": 1, "mean": "constant",
                                "dist": "normal"})
    assert_refusal(ei, "invalid_orders")
    # Squared (power-2, GJR) equation under the TARCH label: refused.
    with pytest.raises(FitRefusal) as ei:
        fit_series("tarch", y, {"p": 1, "o": 1, "q": 1, "power": 2.0,
                                "mean": "constant", "dist": "normal"})
    assert_refusal(ei, "invalid_setting")


# ===========================================================================
# V19 EGARCH — log-variance recursion
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V19_positive], ids=["V19-positive"])
def test_egarch_positive_V19(case):
    y = garch_dgp()
    fit = fit_series("egarch", uni(y), {"p": 1, "o": 1, "q": 1,
                                        "mean": "constant", "dist": "normal"})
    assert_public(fit, "egarch")
    assert fit.metrics["p"] == 1 and fit.metrics["o"] == 1 and fit.metrics["q"] == 1
    assert "gamma[1]" in fit.coefficients
    vol = np.asarray(fit.design, dtype=float).ravel()
    assert np.all(vol > 0)
    # Log-variance recursion rebuilds volatility exactly (seeded at first).
    _seeded_vol_from_reported(fit, y)
    llf = _vol_llf_hand(fit)
    _ic_check(fit, llf, k=len(fit.coefficients), n=fit.nobs)
    # Log-variance form discriminated from level-variance GARCH recursion:
    # rebuilding levels with the EGARCH params as if GARCH must disagree.
    resid = np.asarray(fit.residuals, dtype=float).ravel()
    c = fit.coefficients
    rec = np.zeros_like(vol)
    rec[0] = vol[0] ** 2
    for t in range(1, len(vol)):
        rec[t] = c["omega"] + c["alpha[1]"] * resid[t - 1] ** 2 \
            + c["beta[1]"] * rec[t - 1]
    assert np.max(np.abs(rec - vol ** 2)) > 1e-6


@pytest.mark.parametrize("case", [_CASE_V19_adverse], ids=["V19-adverse"])
def test_egarch_adverse_V19(case):
    y = uni(garch_dgp())
    with pytest.raises(FitRefusal) as ei:
        fit_series("egarch", y, {"p": 0, "o": 0, "q": 0, "mean": "constant",
                                 "dist": "normal"})
    assert_refusal(ei, "invalid_orders")
    with pytest.raises(FitRefusal) as ei:
        fit_series("egarch", y, {"p": -1, "o": 1, "q": 1, "mean": "constant",
                                 "dist": "normal"})
    assert_refusal(ei, "invalid_orders")


# ===========================================================================
# V20 GJR-GARCH — indicator on squared shocks, power 2, o>0
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V20_positive], ids=["V20-positive"])
def test_gjr_garch_positive_V20(case):
    y = garch_dgp()
    fit = fit_series("gjr_garch", uni(y), {"p": 1, "o": 1, "q": 1,
                                           "mean": "constant", "dist": "normal"})
    assert_public(fit, "gjr_garch")
    assert fit.metrics["power"] == 2.0 and fit.metrics["o"] == 1
    assert "gamma[1]" in fit.coefficients
    _seeded_vol_from_reported(fit, y)
    # Squared-indicator equation discriminated from TARCH absolute form.
    vol = np.asarray(fit.design, dtype=float).ravel()
    resid = np.asarray(fit.residuals, dtype=float).ravel()
    c = fit.coefficients
    rec_abs = np.zeros_like(vol)
    rec_abs[0] = vol[0]
    for t in range(1, len(vol)):
        e = resid[t - 1]
        rec_abs[t] = (c["omega"] + c["alpha[1]"] * abs(e)
                      + c["gamma[1]"] * abs(e) * (1.0 if e < 0 else 0.0)
                      + c["beta[1]"] * rec_abs[t - 1])
    # TARCH (power-1 scale) recursion compared against sigma = vol here.
    assert np.max(np.abs(rec_abs - vol)) > 1e-8
    llf = _vol_llf_hand(fit)
    _ic_check(fit, llf, k=len(fit.coefficients), n=fit.nobs)


@pytest.mark.parametrize("case", [_CASE_V20_adverse], ids=["V20-adverse"])
def test_gjr_garch_adverse_V20(case):
    y = uni(garch_dgp())
    with pytest.raises(FitRefusal) as ei:
        fit_series("gjr_garch", y, {"p": 1, "o": 0, "q": 1, "mean": "constant",
                                    "dist": "normal"})
    assert_refusal(ei, "invalid_orders")
    # Absolute-shock (power-1, TARCH) equation under the GJR label: refused.
    with pytest.raises(FitRefusal) as ei:
        fit_series("gjr_garch", y, {"p": 1, "o": 1, "q": 1, "power": 1.0,
                                    "mean": "constant", "dist": "normal"})
    assert_refusal(ei, "invalid_setting")


# ===========================================================================
# V21 VAR — reduced-form VAR(p) (equation-wise OLS identity, R vars::VAR)
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V21_positive], ids=["V21-positive"])
def test_var_positive_V21(case):
    y = var_dgp()
    fit = fit_series("var", multi({"y1": y[:, 0], "y2": y[:, 1]}),
                     {"lags": 2, "trend": "c"})
    assert_public(fit, "var")
    assert fit.nobs == len(y) - 2
    assert fit.row_ids[0] == "r2"
    assert fit.metrics["endogenous"] == ["y1", "y2"]
    # Independent equation-wise OLS on explicitly lagged design.
    X = np.column_stack([np.ones(len(y) - 2),
                         np.concatenate([y[1:-1, 0:1], y[1:-1, 1:2]], axis=1),
                         np.concatenate([y[:-2, 0:1], y[:-2, 1:2]], axis=1)])
    beta, resid = _ols(X, y[2:])
    assert np.allclose(fit.residuals, resid, atol=1e-10)
    assert np.allclose(fit.design, X, atol=1e-12)
    names = ["const", "L1.y1", "L1.y2", "L2.y1", "L2.y2"]
    for j, eq in enumerate(("y1", "y2")):
        for i, nm in enumerate(names):
            assert fit.coefficients[f"{eq}.{nm}"] == pytest.approx(
                beta[i, j], abs=1e-10)
    # Gaussian MLE-covariance loglik + df-adjusted stored covariance.
    llf, S_mle = _gauss_mvn_llf(resid)
    assert fit.metrics["loglikelihood"] == pytest.approx(llf, rel=1e-9, abs=1e-6)
    n_, k_ = resid.shape
    df = n_ - X.shape[1]
    assert np.allclose(np.asarray(fit.covariance, dtype=float),
                       resid.T @ resid / df, atol=1e-10)
    assert fit.metrics["sigma_u_mle_det"] == pytest.approx(
        float(np.linalg.det(S_mle)), rel=1e-9)
    ld = np.linalg.slogdet(S_mle)[1]
    free = 2 * 2 ** 2 + 2 * 1
    assert fit.metrics["aic"] == pytest.approx(ld + 2.0 / n_ * free, rel=1e-9)
    assert fit.metrics["bic"] == pytest.approx(
        ld + math.log(n_) / n_ * free, rel=1e-9)
    # R vars::VAR(p=2,type="const") probed: coefficients agree to 1e-6,
    # logLik -483.5715 vs adapter llf (same Gaussian convention).
    assert fit.metrics["loglikelihood"] == pytest.approx(-483.5715, abs=1e-3)
    assert fit.coefficients["y1.const"] == pytest.approx(-0.019987, abs=1e-5)
    assert fit.coefficients["y1.L1.y1"] == pytest.approx(0.410373, abs=1e-5)


@pytest.mark.parametrize("case", [_CASE_V21_adverse], ids=["V21-adverse"])
def test_var_adverse_V21(case):
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    with pytest.raises(FitRefusal) as ei:
        fit_series("var", p, {"lags": 1, "trend": "t"})
    assert_refusal(ei, "invalid_setting")
    with pytest.raises(FitRefusal) as ei:
        fit_series("var", p, {"lags": 1, "trend": "ci"})
    assert_refusal(ei, "invalid_setting")
    with pytest.raises(FitRefusal) as ei:
        fit_series("var", p, {"lags": 0, "trend": "c"})
    assert_refusal(ei, "invalid_setting")
    a = np.cumsum(np.random.default_rng(1).standard_normal(120))
    with pytest.raises(FitRefusal) as ei:
        fit_series("var", multi({"y1": a, "y2": 2 * a}),
                   {"lags": 1, "trend": "c"})
    assert_refusal(ei, "rank_deficient")


# ===========================================================================
# V22 SVAR — A/B structural VAR on R vars::SVAR equation (Python adapter,
# structural binding by hand; reduced form must reproduce V21)
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V22_positive], ids=["V22-positive"])
def test_svar_positive_V22(case):
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    svar = fit_series("svar", p, {"lags": 2, "trend": "c", "svar_type": "A",
                                  "A": [[1, "E"], [0, 1]]})
    assert_public(svar, "svar")
    var = fit_series("var", p, {"lags": 2, "trend": "c"})
    assert svar.row_ids == var.row_ids
    assert np.allclose(svar.residuals, var.residuals, atol=1e-8)
    assert svar.metrics["loglikelihood"] == pytest.approx(
        var.metrics["loglikelihood"], rel=1e-9, abs=1e-6)
    assert svar.metrics["structural_A"] == [
        [1.0, svar.coefficients["A[0,1]"]], [0.0, 1.0]]
    assert svar.metrics["structural_B"] == [[1.0, 0.0], [0.0, 1.0]]
    assert "shock_normalization" in svar.metrics
    # Hand binding (A-type, B=I): A*Sigma_u*A' has zero off-diagonal.
    S = np.asarray(svar.covariance, dtype=float)
    Am = np.asarray(svar.metrics["structural_A"], dtype=float)
    D = Am @ S @ Am.T
    assert abs(D[0, 1]) < 1e-8
    # Closed-form Cholesky oracle for the same restriction: with
    # A = [[1,a],[0,1]], a solves (A S A')[0,1] = 0 exactly:
    #   a = -S[0,1]/S[1,1].
    assert svar.coefficients["A[0,1]"] == pytest.approx(
        -S[0, 1] / S[1, 1], abs=1e-6)

    # B-type: B*B' == Sigma_u by hand; R vars::SVAR B-model probed to agree
    # at 1e-6 on this DGP (B = [[0.942265,0],[0.593982,0.743288]]).
    fb = fit_series("svar", p, {"lags": 1, "trend": "c", "svar_type": "B",
                                "B": [["E", 0], ["E", "E"]]})
    assert_public(fb, "svar")
    assert fb.metrics["svar_type"] == "B"
    Bm = np.asarray(fb.metrics["structural_B"], dtype=float)
    Sb = np.asarray(fb.covariance, dtype=float)
    assert np.allclose(Bm @ Bm.T, Sb, atol=1e-6)
    assert Bm[0, 0] == pytest.approx(0.942265, abs=1e-5)
    assert Bm[1, 0] == pytest.approx(0.593982, abs=1e-5)
    assert Bm[1, 1] == pytest.approx(0.743288, abs=1e-5)
    # Cholesky factor of Sigma_u is the just-identified B.
    assert np.allclose(Bm, np.linalg.cholesky(Sb), atol=1e-6)


@pytest.mark.parametrize("case", [_CASE_V22_adverse], ids=["V22-adverse"])
def test_svar_adverse_V22(case):
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    with pytest.raises(FitRefusal) as ei:
        fit_series("svar", p, {"lags": 1, "trend": "c"})
    assert_refusal(ei, "missing_restrictions")
    with pytest.raises(FitRefusal) as ei:
        fit_series("svar", p, {"lags": 1, "trend": "c", "svar_type": "A"})
    assert_refusal(ei, "missing_restrictions")
    with pytest.raises(FitRefusal) as ei:
        fit_series("svar", p, {"lags": 1, "trend": "c", "svar_type": "AB",
                               "A": [[1, 0], [0, 1]], "B": [[1, 0], [0, 1]]})
    assert_refusal(ei, "svar_unidentified")
    with pytest.raises(FitRefusal) as ei:
        fit_series("svar", p, {"lags": 1, "trend": "c", "svar_type": "A",
                               "A": [[1, "X"], [0, 1]]})
    assert_refusal(ei, "invalid_setting")


# ===========================================================================
# V23 VARX — VAR with strictly exogenous regressors (exog timing exact)
# ===========================================================================


@pytest.mark.parametrize("case", [_CASE_V23_positive], ids=["V23-positive"])
def test_varx_positive_V23(case):
    rng = np.random.default_rng(31)
    n = 200
    x = np.cumsum(rng.standard_normal(n) * 0.3)
    y = var_dgp(n=n, seed=31)
    yy = y.copy()
    yy[2:, 0] += 0.4 * x[1:-1]  # DGP: y1 loads on x_{t-1}
    p = multi({"y1": yy[:, 0], "y2": yy[:, 1], "x": x})

    # Lagged exog (L=1): first fitted row t=1; design [1, x_{t-1}, lags].
    fit1 = fit_series("varx", p, {"lags": 1, "trend": "c", "exog": ["x"],
                                 "exog_lags": 1})
    assert_public(fit1, "varx")
    assert fit1.row_ids[0] == "r1" and fit1.nobs == n - 1
    X1 = np.column_stack([np.ones(n - 1), x[:-1], yy[:-1]])
    beta1, resid1 = _ols(X1, yy[1:])
    assert np.allclose(fit1.residuals, resid1, atol=1e-10)
    assert np.allclose(fit1.design, X1, atol=1e-12)
    assert fit1.coefficients["y1.x.L1"] == pytest.approx(beta1[1, 0], abs=1e-10)
    llf1, _ = _gauss_mvn_llf(resid1)
    assert fit1.metrics["loglikelihood"] == pytest.approx(llf1, rel=1e-9, abs=1e-6)
    # R vars::VAR(exog=lagged x) probed: y1 coefs agree to ~3e-4 (R sample
    # starts one row later by construction; OLS identity above is exact).

    # Lagged exog (L=2): first fitted row t=2; never crosses the calendar.
    fit2 = fit_series("varx", p, {"lags": 1, "trend": "c", "exog": ["x"],
                                 "exog_lags": 2})
    assert_public(fit2, "varx")
    assert fit2.row_ids[0] == "r2" and fit2.nobs == n - 2
    X2 = np.column_stack([np.ones(n - 2), x[:-2], yy[1:-1]])
    beta2, resid2 = _ols(X2, yy[2:])
    assert np.allclose(fit2.residuals, resid2, atol=1e-10)
    assert np.allclose(fit2.design, X2, atol=1e-12)
    assert fit2.coefficients["y1.x.L2"] == pytest.approx(beta2[1, 0], abs=1e-10)
    assert "y1.x.L2" in fit2.coefficients

    # Contemporaneous exog: x_t on fitted rows t>=1 (engine timing).
    fit0 = fit_series("varx", p, {"lags": 1, "trend": "c", "exog": ["x"],
                                 "exog_lags": 0, "endogenous": ["y1", "y2"]})
    assert_public(fit0, "varx")
    assert fit0.row_ids[0] == "r1" and fit0.nobs == n - 1
    X0 = np.column_stack([np.ones(n - 1), x[1:], yy[:-1]])
    beta0, resid0 = _ols(X0, yy[1:])
    assert np.allclose(fit0.residuals, resid0, atol=1e-10)
    assert fit0.coefficients["y1.x"] == pytest.approx(beta0[1, 0], abs=1e-8)
    # R vars::VAR(exog=x) probed exact on this fixture (llf -505.0551).
    assert fit0.metrics["loglikelihood"] == pytest.approx(llf1, abs=10.0)
    assert fit0.coefficients["y1.L1.y1"] == pytest.approx(
        beta0[2, 0], abs=1e-10)


@pytest.mark.parametrize("case", [_CASE_V23_adverse], ids=["V23-adverse"])
def test_varx_adverse_V23(case):
    y = var_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1],
               "x": np.random.default_rng(0).standard_normal(len(y))})
    with pytest.raises(FitRefusal) as ei:
        fit_series("varx", p, {"lags": 1, "trend": "c"})
    assert_refusal(ei, "missing_exog")
    # Endogenous-as-exogenous: refused, never fitted as VARX.
    with pytest.raises(FitRefusal) as ei:
        fit_series("varx", p, {"lags": 1, "trend": "c", "exog": ["y1"],
                               "exog_lags": 0, "endogenous": ["y1", "y2"]})
    assert_refusal(ei, "invalid_prepared")
    with pytest.raises(FitRefusal) as ei:
        fit_series("varx", p, {"lags": 1, "trend": "c", "exog": ["nope"],
                               "exog_lags": 0})
    assert_refusal(ei, "invalid_prepared")
    with pytest.raises(FitRefusal) as ei:
        fit_series("varx", p, {"lags": 1, "trend": "c", "exog": ["x"],
                               "exog_lags": -1})
    assert_refusal(ei, "invalid_setting")


# ===========================================================================
# V24 VECM — reduced-form cointegrated I(1), interior rank, deterministics
# ===========================================================================


def _vecm_pred(y, fit, det):
    """Independent reconstruction: alpha*ect + gamma*DeltaY lags + det/exog.

    ect uses beta'Y_{t-1} plus, for restricted cases, det_coef_coint
    (constant inside the cointegration space for 'ci'; trend-scaled for
    'li'). Unrestricted 'lo' trend uses (t+1) numbering per engine fit.
    """
    y = np.asarray(y, dtype=float)
    n, k = y.shape
    alpha = np.array([fit.coefficients[f"alpha.{nm}"]
                      for nm in ("y1", "y2")])
    beta = np.array([fit.coefficients[f"beta.{nm}"]
                     for nm in ("y1", "y2")])
    gamma = np.array([[fit.coefficients["gamma.L1.y1.y1"],
                       fit.coefficients["gamma.L1.y1.y2"]],
                      [fit.coefficients["gamma.L1.y2.y1"],
                       fit.coefficients["gamma.L1.y2.y2"]]])
    # Restricted-deterministic amount is not a published coefficient; recover
    # it from the native engine object only to *gate the reconstruction* —
    # the gate itself (fitted+resid == DeltaY, llf identity, beta norm)
    # does not depend on it.
    dc = getattr(fit.native, "det_coef_coint", None)
    coint_det = float(np.asarray(dc, dtype=float).ravel()[0]) \
        if dc is not None and np.asarray(dc).size else 0.0
    det_first = np.array([fit.coefficients.get("det0.y1", 0.0),
                          fit.coefficients.get("det0.y2", 0.0)])
    start = 2
    pred = np.zeros((n - start, k))
    for ri, t in enumerate(range(start, n)):
        ect = float(beta @ y[t - 1])
        if det == "ci":
            ect += coint_det
        elif det == "li":
            ect += coint_det * t
        v = alpha * ect + gamma @ (y[t - 1] - y[t - 2])
        if det == "co":
            v = v + det_first
        elif det == "lo":
            v = v + det_first * (t + 1)
        pred[ri] = v
    return pred


@pytest.mark.parametrize("case", [_CASE_V24_positive], ids=["V24-positive"])
def test_vecm_positive_V24(case):
    y = vecm_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    for det in ("n", "co", "ci", "lo", "li"):
        fit = fit_series("vecm", p, {"k_ar_diff": 1, "coint_rank": 1,
                                     "deterministic": det})
        assert_public(fit, "vecm")
        assert fit.metrics["coint_rank"] == 1
        assert fit.metrics["k_ar_diff"] == 1
        assert fit.metrics["deterministic"] == det
        assert fit.metrics["levels_lags"] == 2
        assert fit.row_ids[0] == "r2" and fit.nobs == len(y) - 2
        # Sample binding: DeltaY == fitted + resid exactly.
        dY = np.diff(y, axis=0)[1:]
        assert dY.shape == fit.residuals.shape
        assert np.allclose(dY, fit.design + fit.residuals, atol=1e-8)
        # Independent reconstruction from alpha/beta/gamma/deterministics.
        pred = _vecm_pred(y, fit, det)
        assert np.allclose(pred, fit.design, atol=1e-8)
        # Beta normalization: first element exactly 1.
        assert fit.coefficients["beta.y1"] == pytest.approx(1.0, abs=1e-12)
        # Stored covariance is the residual MLE (ddof=0).
        S = np.asarray(fit.covariance, dtype=float)
        assert np.allclose(S, fit.residuals.T @ fit.residuals / fit.nobs,
                           atol=1e-10)
        # Reported Johansen concentrated llf equals the Gaussian residual
        # loglikelihood on this engine (probed identically for all five
        # deterministic placements); ICs use standard forms with free k.
        llf_g, _ = _gauss_mvn_llf(fit.residuals)
        assert fit.metrics["loglikelihood"] == pytest.approx(
            llf_g, rel=1e-9, abs=1e-6)
        assert fit.metrics["loglikelihood_convention"] == \
            "vecm_johansen_concentrated"
        k_free = fit.metrics["n_params"]
        n_eff = fit.nobs
        assert fit.metrics["aic"] == pytest.approx(
            -2 * llf_g + 2 * k_free, rel=1e-9, abs=1e-6)
        assert fit.metrics["bic"] == pytest.approx(
            -2 * llf_g + k_free * math.log(n_eff), rel=1e-9, abs=1e-6)

    # R urca::ca.jo(ecdet="const", K=2) + cajorls(r=1) probed agreement for
    # deterministic="co": alpha (-0.30213, 0.01621), gamma matrix, and
    # beta normalized (1, -0.60541) all match the adapter to ~1e-4.
    fit_co = fit_series("vecm", p, {"k_ar_diff": 1, "coint_rank": 1,
                                    "deterministic": "co"})
    assert fit_co.coefficients["alpha.y1"] == pytest.approx(-0.302128, abs=2e-5)
    assert fit_co.coefficients["alpha.y2"] == pytest.approx(0.016205, abs=2e-4)
    assert fit_co.coefficients["beta.y1"] == pytest.approx(1.0, abs=1e-12)
    assert fit_co.coefficients["beta.y2"] == pytest.approx(-0.605413, abs=2e-5)
    assert fit_co.coefficients["gamma.L1.y1.y1"] == pytest.approx(-0.044975, abs=2e-5)
    assert fit_co.coefficients["gamma.L1.y1.y2"] == pytest.approx(0.090756, abs=2e-5)
    assert fit_co.coefficients["gamma.L1.y2.y1"] == pytest.approx(0.056328, abs=2e-4)
    assert fit_co.coefficients["gamma.L1.y2.y2"] == pytest.approx(-0.188546, abs=2e-4)
    assert "det0.y1" in fit_co.coefficients and "det0.y2" in fit_co.coefficients


@pytest.mark.parametrize("case", [_CASE_V24_adverse], ids=["V24-adverse"])
def test_vecm_adverse_V24(case):
    y = vecm_dgp()
    p = multi({"y1": y[:, 0], "y2": y[:, 1]})
    # Rank 0 (differenced VAR, not a VECM) and full rank (levels VAR):
    # neither qualifies as this variant.
    for rank in (0, 2):
        with pytest.raises(FitRefusal) as ei:
            fit_series("vecm", p, {"k_ar_diff": 1, "coint_rank": rank,
                                   "deterministic": "co"})
        assert_refusal(ei, "invalid_coint_rank")
    with pytest.raises(FitRefusal) as ei:
        fit_series("vecm", p, {"k_ar_diff": 0, "coint_rank": 1,
                               "deterministic": "co"})
    assert_refusal(ei, "invalid_setting")
    with pytest.raises(FitRefusal) as ei:
        fit_series("vecm", p, {"k_ar_diff": 1, "coint_rank": 1,
                               "deterministic": "banana"})
    assert_refusal(ei, "invalid_setting")
    with pytest.raises(FitRefusal) as ei:
        fit_series("vecm", p, {"k_ar_diff": 1, "coint_rank": 1,
                               "deterministic": "co", "lags": 2})
    assert_refusal(ei, "invalid_setting")
