"""Behavior tests for the Pesaran-Shin-Smith PMG estimator seam.

Seams under test (PLAN first-wave module seams, confirmed before coding):
- ``econo.estimators.pmg.fit_pmg(y, x, *, p, q, intercept=True, ...) -> dict``
- ``econo.estimators.pmg.PmgError`` (ValueError subclass with machine ``code``)

Runnable from the workspace root:
    .local/econo-probe/Scripts/python.exe -m pytest -q econointelli/tests/test_pmg.py

Model convention under test (stated here from the written definition, then
used to write an independent oracle; implementation internals are never
imported):

Levels ARDL(p, q), group i, estimation rows t = t0..T-1, t0 = max(p, q):
    y_it = a_i + sum_{j=1..p} rho_ij y_{i,t-j}
               + sum_{j=0..q} b_ij' x_{i,t-j} + e_it
Error-correction form estimated by PMG:
    dy_it = c_i + phi_i (y_{i,t-1} - theta' x_{i,t-1})
              + sum_{j=1..p-1} psi_ij dy_{i,t-j}
              + sum_{j=0..q-1} gamma_ij' dx_{i,t-j} + e_it        (q >= 1)
with phi_i = (sum_j rho_ij) - 1 (adjustment; negative = mean reverting),
theta = (sum_j b_ij) / (1 - sum_j rho_ij) shared across groups,
c_i = -phi_i * mu_i (mu_i = group long-run intercept a_i/(1 - sum_j rho_ij);
the constant term is omitted when intercept=False), and
e_it ~ N(0, sigma_i^2) independent across i and t. q=0 is the exact
contemporaneous form phi_i (y_{i,t-1} - theta' x_it) with no dx block (a
dx block there would silently estimate ARDL(p,1)). q in {0, 1, 2} is
supported; q>=3 must refuse, never approximate.

Verification strategy (spec-verification.md V31; tolerance tiers section 6):
- T1: agreement with an *unprofiled joint* Gaussian ML oracle below (all
  coefficients and log sigma_i explicit parameters, separate code path).
- T0: exact levels-OLS identities for N=1 (closed-form reparameterization).
- DGP recovery with known heterogeneous short-run/adjustment truths.
No EViews/xtpmg numbers are used or claimed; a converged fit here is not
proof of numerical parity with any reference PMG implementation (V31/B-01
in spec-verification.md stays open until matched corroboration exists).
Tolerances are frozen from optimizer conditioning (noise-free algebra for
T0; BFGS gradient tolerance ~1e-7 on an O(nobs) objective for T1), with
conditioning sanity via loglik dominance, not fitted to impl output.
"""

import math
import pathlib
import sys

import numpy as np
import pytest
from scipy.optimize import minimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.estimators.pmg import PmgError, fit_pmg  # noqa: E402

pytestmark = pytest.mark.release_model


# ---------------------------------------------------------------------------
# Fixtures: DGP, independent oracle, levels identity helpers
# ---------------------------------------------------------------------------

def simulate(seed=11, N=8, T=40, K=2, p=1, q=1, *, intercept=True,
             theta=(0.8, -0.4), phi=-0.45, sigma=0.3, noiseless=False):
    """Generate data from the ECM convention above with known truths."""
    rng = np.random.default_rng(seed)
    theta = np.asarray(theta, dtype=float)
    assert theta.shape == (K,)
    mu = np.linspace(-1.0, 1.0, N) if intercept else np.zeros(N)
    phi_i = phi + 0.06 * np.sin(np.arange(N) * 1.3)
    n_dy = max(p - 1, 0)
    n_dx = q  # q=0: contemporaneous-ect form, no dx block (see module docstring)
    psi = 0.15 * rng.standard_normal((N, n_dy)) if n_dy else np.zeros((N, 0))
    gamma = 0.35 * rng.standard_normal((N, n_dx, K)) if n_dx else np.zeros((N, 0, K))
    sigma_i = sigma * (0.8 + 0.1 * np.arange(N) % 0.7)
    ex = 0.4 * rng.standard_normal((N, T, K))
    x = np.cumsum(ex, axis=1)
    dx = ex.copy()  # dx[:, t] = x_t - x_{t-1} with x_{-1} := 0
    e = np.zeros((N, T)) if noiseless else sigma_i[:, None] * rng.standard_normal((N, T))
    y = np.empty((N, T))
    y[:, 0] = mu + x[:, 0] @ theta + 0.05 * rng.standard_normal(N)
    dy_hist = np.zeros((N, T))
    for t in range(1, T):
        x_ect = x[:, t, :] if q == 0 else x[:, t - 1, :]
        dy = phi_i * (y[:, t - 1] - mu - np.einsum("nk,k->n", x_ect, theta)) + e[:, t]
        for j in range(1, p):
            lag = dy_hist[:, t - j] if t - j >= 1 else 0.0
            dy = dy + psi[:, j - 1] * lag
        for j in range(n_dx):
            dy = dy + np.einsum("nk,nk->n", dx[:, t - j], gamma[:, j, :])
        dy_hist[:, t] = dy
        y[:, t] = y[:, t - 1] + dy
    truth = dict(theta=theta, mu=mu, phi=phi_i, psi=psi, gamma=gamma,
                 sigma2=sigma_i ** 2, p=p, q=q, intercept=intercept)
    return y, x, truth


def _static_blocks(y, x, p, q, intercept):
    """Per-group (w, rows, x_theta, S) for the ECM convention in the docstring.

    S columns: [const?] + dy lags (p-1) + dx blocks (q*K; none when q=0).
    The ect column ylag1 - x_theta @ theta and its coefficient phi are the
    caller's concern. x_theta is x_{t-1} for q>=1 and x_t for q=0 (the exact
    ARDL(p,0) contemporaneous form; see simulate/module docstring).
    """
    N, T = y.shape
    t0 = max(p, q)
    blocks = []
    for i in range(N):
        rows = np.arange(t0, T)
        w = y[i, rows] - y[i, rows - 1]
        x_theta = x[i, rows, :] if q == 0 else x[i, rows - 1, :]
        cols = []
        if intercept:
            cols.append(np.ones(len(rows)))
        for j in range(1, p):
            cols.append(y[i, rows - j] - y[i, rows - j - 1])
        for j in range(q):
            s = rows - j
            cols.append(x[i, s, :] - x[i, s - 1, :])
        S = np.column_stack(cols) if cols else np.zeros((len(rows), 0))
        blocks.append((w, rows, x_theta, S))
    return blocks


def oracle_joint_ml(y, x, p, q, intercept):
    """Unprofiled joint Gaussian ML: theta, per-group coefs and log sigma explicit."""
    N, T = y.shape
    K = x.shape[2]
    blocks = _static_blocks(y, x, p, q, intercept)
    n_static = blocks[0][3].shape[1]
    m_i = n_static + 1  # +1 for phi (coefficient on ect0)
    n_i = len(blocks[0][0])

    def unpack(v):
        theta = v[:K]
        coefs, logsig = [], []
        off = K
        for _ in range(N):
            coefs.append(v[off:off + m_i])
            logsig.append(v[off + m_i])
            off += m_i + 1
        return theta, coefs, np.asarray(logsig)

    def nll(v):
        theta, coefs, logsig = unpack(v)
        total = 0.0
        for i, (w, rows, x_theta, S) in enumerate(blocks):
            ect0 = y[i, rows - 1] - x_theta @ theta
            c = coefs[i]
            # column order: [static..., phi] -> reorder to [const?, phi, rest...]
            if intercept:
                const, phi, rest = c[0], c[1], c[2:]
            else:
                const, phi, rest = 0.0, c[0], c[1:]
            if n_static > int(intercept):
                resid = w - (const + phi * ect0 + S[:, int(intercept):] @ rest)
            else:
                resid = w - (const + phi * ect0)
            s2 = math.exp(2.0 * logsig[i])
            total += 0.5 * n_i * (math.log(2 * math.pi) + math.log(s2)) + 0.5 * float(resid @ resid) / s2
        return total

    def start(theta0):
        v = [np.asarray(theta0, float)]
        for _ in range(N):
            v.append(np.full(m_i, 0.0))
            v.append(np.array([math.log(0.3)]))
        return np.concatenate(v)

    best = None
    for theta0 in (np.zeros(K), np.full(K, 0.5), np.full(K, -0.5)):
        v0 = start(theta0)
        # set phi start to -0.5 for every group (index K + 1 + (m_i + 1) * i offset adjust)
        off = K
        for _ in range(N):
            v0[off + (1 if intercept else 0)] = -0.5
            off += m_i + 1
        res = minimize(nll, v0, method="BFGS", options={"maxiter": 3000})
        if best is None or res.fun < best.fun:
            best = res
    theta, coefs, logsig = unpack(best.x)
    phi = np.array([c[1] if intercept else c[0] for c in coefs])
    return dict(theta=theta, phi=phi, sigma2=np.exp(2 * logsig),
                loglik=-float(best.fun), coefs=coefs)


def levels_fit_single(y1, x1, p, q, intercept=True):
    """OLS levels ARDL for one group; closed-form long-run transform."""
    T = len(y1)
    K = x1.shape[1]
    t0 = max(p, q)
    rows = np.arange(t0, T)
    cols = []
    if intercept:
        cols.append(np.ones(len(rows)))
    for j in range(1, p + 1):
        cols.append(y1[rows - j])
    for j in range(q + 1):
        cols.append(x1[rows - j, :])
    Z = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(Z, y1[rows], rcond=None)
    off = 1 if intercept else 0
    a = coef[0] if intercept else 0.0
    rho = coef[off:off + p]
    b = coef[off + p:].reshape(q + 1, K)
    denom = 1.0 - rho.sum()
    theta = b.sum(axis=0) / denom
    phi = rho.sum() - 1.0
    mu = a / denom if intercept else 0.0
    return dict(theta=theta, phi=phi, a=a, rho=rho, b=b, mu=mu)


def err_code(excinfo):
    assert isinstance(excinfo.value, PmgError)
    assert isinstance(excinfo.value, ValueError)
    assert excinfo.value.code
    return excinfo.value.code


def assert_close(actual, desired, *, atol, rtol=0.0):
    np.testing.assert_allclose(actual, desired, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# Tracer: independent unprofiled joint-ML oracle agreement (T1)
# ---------------------------------------------------------------------------

ORACLE_CASES = [
    dict(p=1, q=1, intercept=True),
    dict(p=1, q=0, intercept=True),
    dict(p=2, q=0, intercept=False),
    dict(p=1, q=2, intercept=True),
]


@pytest.mark.parametrize("case", ORACLE_CASES)
def test_matches_independent_unprofiled_joint_ml(case):
    y, x, truth = simulate(seed=11, N=8, T=40, K=2, **case)
    res = fit_pmg(y, x, p=case["p"], q=case["q"], intercept=case["intercept"])
    ora = oracle_joint_ml(y, x, case["p"], case["q"], case["intercept"])

    assert res["converged"] is True
    # Same optimum from a distinct optimization space: T1 band. Objective is
    # O(nobs)=O(320); BFGS stops at gradient ~1e-7, so 1e-3 has ~2 orders
    # of headroom over optimizer slack while still catching a wrong model.
    assert_close(res["theta"], ora["theta"], atol=1e-3, rtol=1e-3)
    assert_close(res["adjustment"], ora["phi"], atol=1e-3, rtol=1e-3)
    assert_close(res["sigma2"], ora["sigma2"], atol=1e-3, rtol=1e-3)
    # Dominance: implementation must not be beaten by the oracle beyond slack.
    slack = 1e-6 * max(1.0, abs(ora["loglik"]))
    assert res["loglik"] >= ora["loglik"] - slack
    assert abs(res["loglik"] - ora["loglik"]) <= 1e-3 * max(1.0, abs(ora["loglik"]))


def test_result_shapes_and_long_run_intercept_transform():
    y, x, truth = simulate(seed=11, N=8, T=40, K=2, p=1, q=1, intercept=True)
    res = fit_pmg(y, x, p=1, q=1, intercept=True)
    assert res["theta"].shape == (2,)
    assert res["adjustment"].shape == (8,)
    assert res["sigma2"].shape == (8,)
    assert res["long_run_intercept"].shape == (8,)
    assert res["constant"].shape == (8,)
    # mu_i = -c_i / phi_i by construction of the ECM parameterization.
    assert_close(res["long_run_intercept"], -res["constant"] / res["adjustment"], atol=1e-10)
    assert np.all(res["sigma2"] > 0)
    assert np.all(np.isfinite(res["theta"]))


def test_no_intercept_reports_zero_intercepts_and_constant():
    y, x, truth = simulate(seed=3, N=6, T=35, K=2, p=1, q=1, intercept=False)
    res = fit_pmg(y, x, p=1, q=1, intercept=False)
    assert_close(res["long_run_intercept"], np.zeros(6), atol=0.0)
    assert_close(res["constant"], np.zeros(6), atol=0.0)


# ---------------------------------------------------------------------------
# T0: exact levels identities (N=1 closed form) incl. q=0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("p,q", [(1, 1), (1, 0), (2, 2), (2, 0), (1, 2)])
def test_single_group_matches_levels_ols_identity(p, q):
    y, x, truth = simulate(seed=7, N=1, T=60, K=2, p=p, q=q, intercept=True)
    res = fit_pmg(y, x, p=p, q=q, intercept=True)
    lev = levels_fit_single(y[0], x[0], p, q, intercept=True)
    # Same conditional Gaussian optimum by exact reparameterization; only
    # optimizer slack separates the computations. Band 1e-5: BFGS gradient
    # tolerance 1e-7 on an O(60) objective maps to ~1e-6 parameter slack
    # (observed 1.8e-6); still 5 orders below any model-error signal.
    assert_close(res["theta"], lev["theta"], atol=1e-5, rtol=1e-5)
    assert_close(res["adjustment"], [lev["phi"]], atol=1e-5, rtol=1e-5)
    assert_close(res["long_run_intercept"], [lev["mu"]], atol=1e-5, rtol=1e-5)
    assert_close(res["constant"], [lev["a"]], atol=1e-5, rtol=1e-5)


def test_q2_short_run_mapping_from_levels():
    p, q = 2, 2
    y, x, truth = simulate(seed=7, N=1, T=60, K=2, p=p, q=q, intercept=True)
    res = fit_pmg(y, x, p=p, q=q, intercept=True)
    lev = levels_fit_single(y[0], x[0], p, q, intercept=True)
    # ECM short-run: psi_1 = -rho_2; gamma_0 = b_0; gamma_1 = -b_2 (see module
    # docstring convention). Levels b rows: [b_0, b_1, b_2].
    assert_close(res["dy_lag_coefficients"][0], [-lev["rho"][1]], atol=1e-6, rtol=1e-6)
    assert_close(res["dx_coefficients"][0][:2], lev["b"][0], atol=1e-6, rtol=1e-6)
    assert_close(res["dx_coefficients"][0][2:], -lev["b"][2], atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# DGP recovery, heterogeneity, invariance
# ---------------------------------------------------------------------------

def test_recovers_known_common_long_run_and_heterogeneous_short_run():
    y, x, truth = simulate(seed=11, N=8, T=40, K=2, p=1, q=1, intercept=True)
    res = fit_pmg(y, x, p=1, q=1, intercept=True)
    # Known-truth recovery (deterministic seed; generous band vs sampling error).
    assert_close(res["theta"], truth["theta"], atol=0.25)
    assert_close(res["adjustment"], truth["phi"], atol=0.25)
    assert_close(res["long_run_intercept"], truth["mu"], atol=0.75)
    # Heterogeneity must not be averaged away (V31): spread is preserved.
    assert res["adjustment"].max() - res["adjustment"].min() > 0.05
    gamma0 = res["dx_coefficients"][:, :2]
    assert gamma0.max() - gamma0.min() > 0.2
    # One group legitimately lands ~0.36 away at T=40 with sigma~0.3 (sampling
    # error on 39 obs/group); 0.5 keeps the heterogeneity signal honest.
    assert_close(gamma0, truth["gamma"][:, 0, :], atol=0.5)


def test_group_permutation_invariance():
    y, x, truth = simulate(seed=11, N=8, T=40, K=2, p=1, q=1, intercept=True)
    res = fit_pmg(y, x, p=1, q=1, intercept=True)
    perm = np.array([3, 0, 7, 1, 5, 2, 6, 4])
    res_p = fit_pmg(y[perm], x[perm], p=1, q=1, intercept=True)
    # Group order changes summation order only; optimizer slack dominates
    # (~1e-7 from gtol=1e-7 on an O(300) objective). 1e-5 keeps this an
    # invariance gate, not an exact-bits gate.
    assert_close(res_p["theta"], res["theta"], atol=1e-5, rtol=1e-5)
    assert_close(res_p["adjustment"], res["adjustment"][perm], atol=1e-5, rtol=1e-5)
    assert_close(res_p["sigma2"], res["sigma2"][perm], atol=1e-5, rtol=1e-5)
    assert_close(res_p["loglik"], res["loglik"], atol=1e-5, rtol=1e-5)


def test_regressor_scaling_equivariance():
    y, x, truth = simulate(seed=11, N=8, T=40, K=2, p=1, q=1, intercept=True)
    res = fit_pmg(y, x, p=1, q=1, intercept=True)
    x2 = x.copy()
    x2[:, :, 0] *= 10.0
    res2 = fit_pmg(y, x2, p=1, q=1, intercept=True)
    assert_close(res2["theta"][0], res["theta"][0] / 10.0, atol=1e-8, rtol=1e-6)
    assert_close(res2["theta"][1], res["theta"][1], atol=1e-8, rtol=1e-6)
    assert_close(res2["loglik"], res["loglik"], atol=1e-6, rtol=1e-8)


def test_caller_arrays_not_mutated():
    y, x, _ = simulate(seed=11, N=4, T=40, K=2, p=1, q=1)
    y0, x0 = y.copy(), x.copy()
    fit_pmg(y, x, p=1, q=1)
    assert np.array_equal(y, y0) and np.array_equal(x, x0)


def test_string_numeric_content_refuses():
    # "nan"/"inf" strings convert to non-finite floats -> non_finite refusal,
    # never silently fitted.
    y, x, _ = simulate(seed=11, N=4, T=40, K=2, p=1, q=1)
    x_bad = x.astype(object)
    x_bad[0, 0, 0] = "nan"
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x_bad, p=1, q=1)
    assert err_code(ei) == "non_finite"


def test_deterministic_replay():
    y, x, truth = simulate(seed=11, N=8, T=40, K=2, p=1, q=1, intercept=True)
    r1 = fit_pmg(y, x, p=1, q=1, intercept=True)
    r2 = fit_pmg(y, x, p=1, q=1, intercept=True)
    assert np.array_equal(r1["theta"], r2["theta"])
    assert r1["loglik"] == r2["loglik"]


# ---------------------------------------------------------------------------
# Metadata: multi-start, feasibility checks, IC convention (D-23/P-13/P-07)
# ---------------------------------------------------------------------------

def test_metadata_records_multistart_checks_and_ic():
    y, x, truth = simulate(seed=11, N=8, T=40, K=2, p=1, q=1, intercept=True)
    res = fit_pmg(y, x, p=1, q=1, intercept=True)
    starts = res["starts"]
    assert len(starts) >= 3
    ok = [s for s in starts if s["status"] == "converged"]
    assert len(ok) >= 2
    thetas = np.array([s["theta"] for s in ok])
    # All converged starts agree on the optimum (perturbed-start gate).
    assert np.max(np.abs(thetas - thetas[0])) < 1e-3
    objs = [s["objective"] for s in ok]
    # starts record the profile objective (up to constants); loglik includes
    # the Gaussian constants. Reconcile: obj = -ll - 0.5*nobs*(log(2pi)+1).
    nobs = res["nobs"]
    expected_obj = -res["loglik"] - 0.5 * nobs * (math.log(2 * math.pi) + 1.0)
    assert min(objs) == pytest.approx(expected_obj, rel=1e-9, abs=1e-6)
    # Pooled theta-identification design is [x_theta, S] (5 cols for p=q=1,
    # intercept, K=2); group constants are NOT separate pooled columns.
    assert res["checks"]["pooled_theta_rank"] == res["checks"]["pooled_rank_required"] == 2 + 3
    # Per-group design rank with p=q=1, intercept: [const, ect0, dx(K=2)] = 4.
    assert res["checks"]["group_design_ranks"] == [4] * 8
    assert res["checks"]["phi_mean_reverting"] is True
    assert math.isfinite(res["gradient_norm"]) and res["gradient_norm"] < 1e-3
    # IC recomputation from first principles (P-07 hand-formula route).
    nobs = res["nobs"]
    m_i = 1 + 1 + 0 + 1 * 2  # const + phi + dy lags(0) + dx blocks(q=1)*K
    k = 2 + 8 * m_i + 8  # theta + per-group coefs + sigma2 per group
    ll = res["loglik"]
    assert res["aic"] == pytest.approx(-2 * ll + 2 * k, rel=1e-12)
    assert res["bic"] == pytest.approx(-2 * ll + k * math.log(nobs), rel=1e-12)
    assert res["hq"] == pytest.approx(-2 * ll + 2 * k * math.log(math.log(nobs)), rel=1e-12)
    assert res["nobs"] == 8 * (40 - 1)
    # No reference-parity claim may be baked into the result (V31/B-01).
    assert res["parity_claim"] is None


# ---------------------------------------------------------------------------
# Refusals: malformed, underidentified, boundary, unsuccessful (no substitutes)
# ---------------------------------------------------------------------------

def test_q_above_supported_range_refuses():
    y, x, _ = simulate(seed=11, N=4, T=40, K=2, p=1, q=1)
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x, p=1, q=3)
    assert err_code(ei) == "unsupported_q"


@pytest.mark.parametrize("p,q", [(0, 1), (1, -1), (-2, 0), (1.5, 1), (1, 0.5), (True, 1), (1, False)])
def test_invalid_lags_refuse(p, q):
    y, x, _ = simulate(seed=11, N=4, T=40, K=2, p=1, q=1)
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x, p=p, q=q)
    assert err_code(ei) == "invalid_lag"


def test_malformed_shapes_refuse():
    y, x, _ = simulate(seed=11, N=4, T=40, K=2, p=1, q=1)
    bad_inputs = [
        (y[0], x),                       # y 1-D
        (y, x[:, :, 0]),                 # x 2-D
        (y, x[:2]),                      # N mismatch
        (y, x[:, :30]),                  # T mismatch
        (np.empty((0, 40)), np.empty((0, 40, 2))),  # N=0
        (y, np.empty((4, 40, 0))),       # K=0
        (y.tolist(), x),                 # plain lists are accepted if rectangular? -> must refuse or accept
    ]
    # The list case: fit_pmg accepts array-like rectangular input by design;
    # verify it either fits identically or refuses with invalid_shape.
    res_list = fit_pmg(y.tolist(), x.tolist(), p=1, q=1)
    res_arr = fit_pmg(y, x, p=1, q=1)
    assert_close(res_list["theta"], res_arr["theta"], atol=1e-12)
    for by, bx in bad_inputs[:-1]:
        with pytest.raises(PmgError) as ei:
            fit_pmg(by, bx, p=1, q=1)
        assert err_code(ei) == "invalid_shape"


def test_ragged_and_non_numeric_refuse():
    y, x, _ = simulate(seed=11, N=4, T=40, K=2, p=1, q=1)
    ragged_y = [[1.0] * 40, [1.0] * 39, [1.0] * 40, [1.0] * 40]
    with pytest.raises(PmgError) as ei:
        fit_pmg(ragged_y, x, p=1, q=1)
    assert err_code(ei) == "invalid_shape"
    x_str = x.astype(object)
    x_str[0, 0, 0] = "not-a-number"
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x_str, p=1, q=1)
    assert err_code(ei) == "invalid_shape"


def test_non_finite_values_refuse():
    y, x, _ = simulate(seed=11, N=4, T=40, K=2, p=1, q=1)
    y_bad = y.copy(); y_bad[1, 5] = np.nan
    with pytest.raises(PmgError) as ei:
        fit_pmg(y_bad, x, p=1, q=1)
    assert err_code(ei) == "non_finite"
    x_bad = x.copy(); x_bad[0, 3, 1] = np.inf
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x_bad, p=1, q=1)
    assert err_code(ei) == "non_finite"


def test_insufficient_rows_refuse():
    # n_i = T - t0 = 4-1 = 3 < m_i = 4 (const+phi+dx(K=2)) coefficients.
    y, x, _ = simulate(seed=11, N=4, T=4, K=2, p=1, q=1)
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x, p=1, q=1)
    assert err_code(ei) == "insufficient_sample"


def test_collinear_regressors_refuse():
    y, x, _ = simulate(seed=11, N=6, T=40, K=2, p=1, q=1)
    x_bad = x.copy()
    x_bad[:, :, 1] = 2.0 * x_bad[:, :, 0]
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x_bad, p=1, q=1)
    assert err_code(ei) == "rank_deficient"


def test_group_with_no_regressor_variation_refuses():
    y, x, _ = simulate(seed=11, N=6, T=40, K=2, p=1, q=1)
    x_bad = x.copy()
    x_bad[0, :, :] = 1.7  # constant within group 0: dx = 0, short-run unidentified
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x_bad, p=1, q=1)
    assert err_code(ei) == "rank_deficient"


def test_noiseless_sigma_boundary_refuses():
    y, x, _ = simulate(seed=11, N=6, T=40, K=2, p=1, q=1, noiseless=True)
    # y[:, 0] still has the 0.05 burn-in noise (dropped rows for p=q=1 start
    # at t0=1), so estimation rows are exactly on the model -> sigma2 -> 0.
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x, p=1, q=1)
    assert err_code(ei) == "sigma_boundary"


def test_divergent_adjustment_refuses():
    # Short T keeps the explosive path numerically tame; the refusal comes
    # from the estimated phi>0 (away-from-equilibrium adjustment), not overflow.
    y, x, _ = simulate(seed=11, N=6, T=14, K=2, p=1, q=1, phi=0.3)
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x, p=1, q=1)
    assert err_code(ei) == "adjustment_divergent"


def test_optimizer_budget_exhaustion_refuses():
    y, x, _ = simulate(seed=11, N=8, T=40, K=2, p=1, q=1)
    with pytest.raises(PmgError) as ei:
        fit_pmg(y, x, p=1, q=1, maxiter=1)
    assert err_code(ei) == "nonconvergence"


def test_invalid_settings_refuse():
    y, x, _ = simulate(seed=11, N=4, T=40, K=2, p=1, q=1)
    for kwargs in (dict(tol=0.0), dict(tol=-1.0), dict(tol=float("nan")),
                   dict(maxiter=0), dict(maxiter=-3), dict(maxiter=1.5)):
        with pytest.raises(PmgError) as ei:
            fit_pmg(y, x, p=1, q=1, **kwargs)
        assert err_code(ei) == "invalid_setting"


def test_non_bool_intercept_refuses():
    y, x, _ = simulate(seed=11, N=4, T=40, K=2, p=1, q=1)
    with pytest.raises(TypeError):
        fit_pmg(y, x, p=1, q=1, intercept="yes")
