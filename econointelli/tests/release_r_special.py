"""Release-model cases for the four R-family variants (spec-verification
rows V07, V25, V29, V32).

Seam under test: ``econo.estimators.r_bridge.fit_r`` for ``tobit``
(V07, R ``AER::tobit``), ``structural_vecm`` (V25, R ``vars::SVEC`` +
``urca::ca.jo``), ``panel_var`` (V29, R ``panelvar::pvargmm`` difference
GMM), and ``panel_logit_dynamic_cre`` (V32, R ``lme4::glmer`` primitive
with Wooldridge CRE conditioning). This file is the release gate for
those rows; ``test_r_bridge.py`` covers bridge hygiene and first-pass
behavior. Every case here uses a distinct DGP/seed/shape from that file
and an oracle route that does not share the adapter's code path:

- V07 (T1): right-censored-only Tobit (seed 2024, sigma=1.3) checked
  against an independent scipy BFGS censored-normal MLE
  (``norm.logpdf``/``norm.logsf``), fitted from zero starts.
- V25 (T1): a known VECM(2) DGP with upper-triangular impact matrix B.
  The Python oracle is equation-wise OLS of the VECM using the *true*
  cointegrating vector: its residual covariance (divisor T) must match
  the fit's ``sigma_u``, the estimated SR matrix must recover B, and
  LR must be singular (rank m-r). No reduced-form VECM is passed off
  as the structural fit.
- V29 (T1): a Python reconstruction of the collapsed-instrument
  first-difference GMM system (48 block-diagonal moments, one-step
  Arellano-Bond H weighting and two-step unit-clustered weighting,
  solved jointly across equations). Matching ``panelvar`` on these
  moments from an independent implementation is the numeric gate.
- V32 (T1/T3): a Python Gauss-Hermite quadrature MLE for the exact CRE
  design (lagged outcome, regressor, entity mean, initial outcome,
  scalar Gaussian intercept), at 9 and 21 nodes. Node-doubling
  stability plus agreement with ``lme4`` AGQ9 is the gate; the CRE
  conditioning set itself is asserted elementwise against
  ``fit.design``.

Adverse cases assert controlled refusals (``FitRefusal`` with code):
contradictory Tobit bounds (N-05), duplicate calendar period /
unidentified SVEC restrictions (N-09, N-19), no usable consecutive
panel windows / forbidden system GMM (N-12), and an unbalanced CRE
window / quadrature tampering (N-14). No substitute fit is accepted.

Limits (honest scope): V25/V29 Python oracles re-derive the same
estimators' defining equations through a separate code path and
solver; agreement proves algebraic/implementation parity, not that
``SVEC``/``pvargmm`` are the only admissible engines. V32 quadrature
agreement is at the pinned AGQ9/non-adaptive-GH convention. Fixture
parity with commercial software (EViews) is neither claimed nor used.

Runnable: .local/econo-probe/Scripts/python.exe -m pytest -q \
    econointelli/tests/release_r_special.py
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.stats import norm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.estimators.fit_contract import FitRefusal  # noqa: E402
from econo.estimators.r_bridge import fit_r  # noqa: E402
from econo.inputs import Prepared  # noqa: E402

pytestmark = pytest.mark.release_model

from reference_runtime import find_rscript

ROOT = pathlib.Path(__file__).resolve().parents[2]
RSCRIPT = find_rscript(ROOT)


def _require_r() -> None:
    if RSCRIPT is None:
        pytest.skip("reference Rscript not present (set ECONO_RSCRIPT)")


def _prepared(frame: pd.DataFrame, declaration: dict, *, periods=None, entities=None):
    cols = tuple(frame.columns)
    values = tuple(tuple(row) for row in frame.itertuples(index=False, name=None))
    n = len(frame)
    return Prepared(
        frame=frame,
        row_ids=tuple(f"r{i}" for i in range(n)),
        effective_sample_id="es_release_r_special",
        declaration=declaration,
        lineage={"data_type": declaration.get("data_type", "cross_section")},
        periods=tuple(range(n)) if periods is None else periods,
        entities=entities,
        _values=values,
        _columns=cols,
        _numeric_columns=frozenset(cols),
    )


def _decl(data_type, variant, roles):
    return {
        "data_type": data_type,
        "model_variant_id": variant,
        "roles": roles,
        "settings": {"significance_level": 0.05, "deterministic_terms": ["constant"]},
        "preparation_policy": {
            "missing": "report_only",
            "outlier_screen": "flag_only",
            "transformations_authorized": [],
        },
    }


# ---------------------------------------------------------------------------
# V07 Tobit (right censoring) vs independent scipy censored-normal MLE
# ---------------------------------------------------------------------------

def _v07_frame():
    rng = np.random.default_rng(2024)
    n = 600
    X = np.column_stack([np.ones(n), rng.standard_normal(n), rng.standard_normal(n)])
    beta = np.array([-0.2, 1.5, -1.0])
    ystar = X @ beta + 1.3 * rng.standard_normal(n)
    y = np.minimum(ystar, 2.5)  # right censoring only
    frame = pd.DataFrame({"y": y, "x1": X[:, 1], "x2": X[:, 2]})
    return frame, X, y, beta


@pytest.mark.parametrize("_case", [0], ids=["V07-positive"])
def test_tobit_right_censored_matches_python_scipy_mle(_case):
    _require_r()
    frame, X, y, beta_true = _v07_frame()
    decl = _decl("cross_section", "tobit", {
        "dependent": "y", "regressors": ["x1", "x2"], "endogenous": [],
        "included_exogenous": [], "excluded_instruments": [],
        "entity_key": None, "time_key": None, "frequency": None,
        "censoring": {"upper": 2.5},
    })
    fit = fit_r("tobit", _prepared(frame, decl))
    assert fit.variant_id == "tobit" and "AER" in fit.engine and fit.nobs == 600
    keys = ["(Intercept)", "regressor_1", "regressor_2"]
    beta_r = np.array([fit.coefficients[k] for k in keys])
    sigma_r = math.exp(fit.coefficients["Log(scale)"])

    def nll(theta):
        mu = X @ theta[:3]
        s = math.exp(theta[3])
        ll = np.where(y >= 2.5, norm.logsf((2.5 - mu) / s), norm.logpdf(y, mu, s))
        return -float(ll.sum())

    res = minimize(nll, np.zeros(4), method="BFGS")
    assert res.success
    # T1: distinct optimizers (R survreg vs scipy BFGS) at the same optimum.
    assert np.max(np.abs(beta_r - res.x[:3])) < 1e-4
    assert abs(sigma_r - math.exp(res.x[3])) < 1e-4
    assert abs(fit.metrics["loglik"] - (-res.fun)) < 1e-3
    assert fit.metrics["n_right_censored"] == float(np.sum(y >= 2.5)) > 0
    assert fit.metrics["n_left_censored"] == 0.0
    # Independent likelihood dominance over the DGP truth, and DGP recovery.
    assert fit.metrics["loglik"] >= -nll(np.array([*beta_true, math.log(1.3)])) - 1e-6
    assert np.max(np.abs(beta_r - beta_true)) < 0.15
    assert abs(sigma_r - 1.3) < 0.15
    assert np.max(np.abs(fit.residuals - (y - X @ beta_r))) < 1e-6


@pytest.mark.parametrize("_case", [0], ids=["V07-adverse"])
def test_tobit_contradictory_bounds_refused(_case):
    _require_r()
    frame, _, _, _ = _v07_frame()
    decl = _decl("cross_section", "tobit", {
        "dependent": "y", "regressors": ["x1", "x2"], "endogenous": [],
        "included_exogenous": [], "excluded_instruments": [],
        "entity_key": None, "time_key": None, "frequency": None,
        "censoring": {"lower": 1.0, "upper": 0.0},
    })
    prep = _prepared(frame, decl)
    with pytest.raises(FitRefusal) as exc:
        fit_r("tobit", prep)
    assert exc.value.code == "invalid_censoring"
    # Equal bounds via settings are equally contradictory (lower < upper required).
    decl_ok = _decl("cross_section", "tobit", {
        "dependent": "y", "regressors": ["x1", "x2"], "endogenous": [],
        "included_exogenous": [], "excluded_instruments": [],
        "entity_key": None, "time_key": None, "frequency": None,
        "censoring": {"upper": 2.5},
    })
    with pytest.raises(FitRefusal) as exc2:
        fit_r("tobit", _prepared(frame, decl_ok), {"lower": 2.5, "upper": 2.5})
    assert exc2.value.code == "invalid_censoring"


# ---------------------------------------------------------------------------
# V25 Structural VECM vs Python VECM-OLS (true beta) Sigma + B recovery
# ---------------------------------------------------------------------------

def _v25_frame():
    rng = np.random.default_rng(777)
    n = 320
    beta_true = np.array([1.0, -0.7, 0.4])
    alpha_true = np.array([-0.35, 0.18, -0.10])
    gamma = np.array([[0.15, 0.0, 0.05], [0.0, 0.10, -0.05], [0.05, 0.0, 0.08]])
    B = np.array([[1.1, 0.5, 0.2], [0.0, 0.8, 0.3], [0.0, 0.0, 0.6]])
    U = rng.standard_normal((n + 80, 3)) @ B.T
    Y = np.zeros((n + 80, 3))
    Y[1] = [0.2, -0.1, 0.1]
    for t in range(2, n + 80):
        Y[t] = Y[t - 1] + alpha_true * (beta_true @ Y[t - 1]) + gamma @ (Y[t - 1] - Y[t - 2]) + U[t]
    Y = Y[80:]
    frame = pd.DataFrame({"a": Y[:, 0], "b": Y[:, 1], "c": Y[:, 2], "t": np.arange(len(Y))})
    return frame, Y, beta_true, B


def _v25_decl():
    return _decl("time_series", "structural_vecm", {
        "dependent": None, "regressors": [], "endogenous": ["a", "b", "c"],
        "included_exogenous": [], "excluded_instruments": [],
        "entity_key": None, "time_key": "t", "frequency": "quarterly",
    })


@pytest.mark.parametrize("_case", [0], ids=["V25-positive"])
def test_structural_vecm_recovers_impact_and_sigma(_case):
    _require_r()
    frame, Y, beta_true, B_true = _v25_frame()
    settings = {
        "lag_order": 2, "cointegration_rank": 1, "deterministic": "const",
        "sr_restrictions": [[1, 1, 1], [0, 1, 1], [0, 0, 1]], "seed": 42,
    }
    fit = fit_r("structural_vecm", _prepared(frame, _v25_decl(), periods=tuple(range(len(frame)))), settings)
    assert fit.variant_id == "structural_vecm" and fit.nobs == 318
    assert fit.row_ids == tuple(f"r{i}" for i in range(2, 320))
    sr = np.array([[fit.coefficients[f"sr_{i}{j}"] for j in range(1, 4)] for i in range(1, 4)])
    sigma = np.array(fit.metrics["sigma_u"], dtype=float)
    lr = np.array(fit.metrics["lr_impact"], dtype=float)
    # Structural recovery: SR estimates the DGP's upper-triangular impact B
    # (signs fixed by the declared zero pattern; restricted entries exact).
    assert sr[1, 0] == 0.0 and sr[2, 0] == 0.0 and sr[2, 1] == 0.0
    assert np.all(np.diag(sr) > 0)
    assert np.max(np.abs(sr - B_true)) < 0.15
    # Independent Python VECM-OLS with the true cointegrating vector: its
    # residual covariance (divisor T) must reproduce the fit's sigma_u.
    rows = np.arange(2, len(Y))
    ect = (Y[rows - 1] @ beta_true)[:, None]
    Xreg = np.column_stack([np.ones(len(rows)), ect, Y[rows - 1] - Y[rows - 2]])
    coef, *_ = np.linalg.lstsq(Xreg, Y[rows] - Y[rows - 1], rcond=None)
    resid_py = (Y[rows] - Y[rows - 1]) - Xreg @ coef
    sigma_py = resid_py.T @ resid_py / len(resid_py)
    assert np.max(np.abs(sigma - sigma_py)) < 0.02
    # System identities: Sigma = SR SR'; LR = Xi SR has rank m - r = 2.
    assert np.max(np.abs(sigma - sr @ sr.T)) < 1e-8
    assert np.linalg.svd(lr, compute_uv=False)[-1] < 1e-8
    # Reported residuals are the reduced-form VECM residuals on rows 2..319.
    assert fit.residuals.shape == (318, 3)
    assert np.max(np.abs(fit.residuals.T @ fit.residuals / 318 - sigma)) < 1e-6
    assert fit.metrics["cointegration_rank"] == 1.0
    assert fit.metrics["identification"] == "just_identified"
    assert fit.convergence.get("converged") is True


@pytest.mark.parametrize("_case", [0], ids=["V25-adverse"])
def test_structural_vecm_calendar_and_identification_refused(_case):
    _require_r()
    frame, _, _, _ = _v25_frame()
    settings = {
        "lag_order": 2, "cointegration_rank": 1, "deterministic": "const",
        "sr_restrictions": [[1, 1, 1], [0, 1, 1], [0, 0, 1]], "seed": 42,
    }
    # Duplicate calendar key (period repeats): lag construction is undefined.
    periods = list(range(len(frame)))
    periods[100] = periods[99]
    with pytest.raises(FitRefusal) as exc:
        fit_r("structural_vecm", _prepared(frame, _v25_decl(), periods=tuple(periods)), settings)
    assert exc.value.code == "nonconsecutive_periods"
    # All-free SR pattern: no identifying restrictions -> hard block (N-09).
    bad = dict(settings, sr_restrictions=[[1, 1, 1]] * 3)
    with pytest.raises(FitRefusal) as exc2:
        fit_r("structural_vecm", _prepared(frame, _v25_decl(), periods=tuple(range(len(frame)))), bad)
    assert exc2.value.code == "not_identified"


# ---------------------------------------------------------------------------
# V29 Panel VAR difference GMM vs Python joint collapsed GMM reconstruction
# ---------------------------------------------------------------------------

def _v29_frame():
    rng = np.random.default_rng(2025)
    N, T = 60, 14
    A = np.array([[0.5, 0.2], [0.1, 0.4]])
    mu = rng.standard_normal((N, 2)) * 1.5
    Y = np.zeros((N, T + 30, 2))
    for t in range(1, T + 30):
        Y[:, t] = mu + Y[:, t - 1] @ A.T + rng.standard_normal((N, 2))
    Y = Y[:, 30:]
    rows = [{"id": f"u{i}", "t": t, "y1": Y[i, t, 0], "y2": Y[i, t, 1]}
            for i in range(N) for t in range(T)]
    return pd.DataFrame(rows), Y, A


def _v29_decl():
    return _decl("panel", "panel_var", {
        "dependent": None, "regressors": [], "endogenous": ["y1", "y2"],
        "included_exogenous": [], "excluded_instruments": [],
        "entity_key": "id", "time_key": "t", "frequency": "monthly",
    })


def _v29_python_gmm(Y):
    """Joint (both equations) collapsed FD-GMM, one- and two-step.

    Moments per equation: levels y_{t-d}, d=2..T-1 (zero-filled when
    unavailable), collapsed over t; 24 per equation, 48 block-diagonal.
    One-step weighting: (Z'HZ)^-1 with H the Arellano-Bond tridiagonal
    (2 on diagonal, -1 on first off-diagonals) per unit-equation.
    Two-step weighting: (sum_i v_i v_i')^-1, v_i = Z_i'u_i from one-step
    residuals, summed over units with both equations stacked.
    """
    N, T, m = Y.shape
    ys, xds, zs = [], [], []
    for eq in range(m):
        for i in range(N):
            for t in range(2, T):
                ys.append(Y[i, t, eq] - Y[i, t - 1, eq])
                xd = np.zeros(2 * m)
                xd[eq * m:(eq + 1) * m] = Y[i, t - 1] - Y[i, t - 2]
                xds.append(xd)
                z = np.zeros(m * m * (T - 2))
                for di, d in enumerate(range(2, T)):
                    if t - d >= 0:
                        z[eq * 24 + di * 2: eq * 24 + di * 2 + 2] = Y[i, t - d]
                zs.append(z)
    y = np.array(ys); X = np.array(xds); Z = np.array(zs)
    nrows = len(y)
    H = np.zeros((nrows, nrows))
    block = T - 2
    for b in range(nrows // block):
        idx = np.arange(b * block, (b + 1) * block)
        Hb = 2.0 * np.eye(block) - np.eye(block, k=1) - np.eye(block, k=-1)
        H[np.ix_(idx, idx)] = Hb
    def solve(W):
        return np.linalg.solve(X.T @ Z @ W @ Z.T @ X, X.T @ Z @ W @ (Z.T @ y))
    b1 = solve(np.linalg.inv(Z.T @ H @ Z))
    u = y - X @ b1
    S = np.zeros((Z.shape[1], Z.shape[1]))
    for i in range(N):
        idx = np.concatenate([np.arange(eq * N * block + i * block,
                                         eq * N * block + (i + 1) * block) for eq in range(m)])
        v = Z[idx].T @ u[idx]
        S += np.outer(v, v)
    b2 = solve(np.linalg.inv(S))
    return {1: b1.reshape(m, m), 2: b2.reshape(m, m)}


@pytest.mark.parametrize("_case", [0], ids=["V29-positive"])
def test_panel_var_twostep_collapsed_matches_python_joint_gmm(_case):
    _require_r()
    frame, Y, A_true = _v29_frame()
    prep = _prepared(frame, _v29_decl(), periods=tuple(frame["t"].tolist()),
                     entities=tuple(frame["id"].tolist()))
    py = _v29_python_gmm(Y)
    for steps, key in (("onestep", 1), ("twostep", 2)):
        fit = fit_r("panel_var", prep, {"lag_order": 1, "steps": steps, "collapse": True})
        B = np.array([[fit.coefficients[f"lag1_endogenous_{i}_to_endogenous_{j}"]
                       for j in range(1, 3)] for i in range(1, 3)])
        # T1: independent Python GMM system at the same clipped moment set.
        assert np.max(np.abs(B - py[key])) < 1e-6
        assert np.max(np.abs(B - A_true)) < 0.15  # DGP recovery
        assert fit.metrics["n_instruments"] == 48.0
        assert fit.metrics["n_groups"] == 60.0
        assert fit.metrics["transformation"] == "fd"
        assert fit.metrics["system_gmm"] is False
        expected = tuple(f"r{i}" for i in range(len(frame)) if frame["t"].iloc[i] >= 2)
        assert fit.row_ids == expected and fit.nobs == len(expected)
        assert fit.residuals.shape == (fit.nobs, 2)
        assert np.all(np.isfinite(fit.residuals))
        # Residuals recomputed in Python from FD data and the fitted B.
        fd_rows = [(Y[i, t] - Y[i, t - 1]) - B @ (Y[i, t - 1] - Y[i, t - 2])
                   for i in range(60) for t in range(2, 14)]
        # fit rows follow source order (unit-major), as does fd_rows here.
        src_order = frame.loc[frame["t"] >= 2, ["id", "t"]].itertuples(index=False)
        resid_expect = np.array([(Y[int(r.id[1:]), r.t] - Y[int(r.id[1:]), r.t - 1])
                                 - B @ (Y[int(r.id[1:]), r.t - 1] - Y[int(r.id[1:]), r.t - 2])
                                 for r in src_order])
        assert np.max(np.abs(fit.residuals - resid_expect)) < 1e-6
        assert np.max(np.abs(np.array(fd_rows) - resid_expect)) < 1e-12


@pytest.mark.parametrize("_case", [0], ids=["V29-adverse"])
def test_panel_var_no_window_and_system_gmm_refused(_case):
    _require_r()
    frame, _, _ = _v29_frame()
    # Only even periods survive: no consecutive lag triple exists anywhere.
    sparse = frame.loc[frame["t"] % 2 == 0].reset_index(drop=True)
    prep = _prepared(sparse, _v29_decl(), periods=tuple(sparse["t"].tolist()),
                     entities=tuple(sparse["id"].tolist()))
    with pytest.raises(FitRefusal) as exc:
        fit_r("panel_var", prep, {"lag_order": 1, "steps": "twostep", "collapse": True})
    assert exc.value.code == "insufficient_obs"
    # System GMM is a different variant (spec V29 = difference GMM only).
    full = _prepared(frame, _v29_decl(), periods=tuple(frame["t"].tolist()),
                     entities=tuple(frame["id"].tolist()))
    with pytest.raises(FitRefusal) as exc2:
        fit_r("panel_var", full, {"lag_order": 1, "steps": "twostep",
                                  "collapse": True, "system_instruments": True})
    assert exc2.value.code == "unsupported_setting"


# ---------------------------------------------------------------------------
# V32 Dynamic CRE logit vs Python Gauss-Hermite quadrature MLE
# ---------------------------------------------------------------------------

def _v32_frame():
    rng = np.random.default_rng(31415)
    N, T = 150, 10
    rows = []
    for i in range(N):
        u = rng.normal(0, 0.8)
        x = rng.standard_normal(T)
        prev = int(rng.random() < 1.0 / (1.0 + math.exp(-(-0.4 + u))))
        for t in range(T):
            eta = -0.4 + 0.9 * prev + 0.7 * x[t] + u
            cur = int(rng.random() < 1.0 / (1.0 + math.exp(-eta)))
            rows.append({"id": f"u{i}", "t": t, "y": float(cur), "x1": float(x[t])})
            prev = cur
    return pd.DataFrame(rows)


def _v32_decl():
    return _decl("panel", "panel_logit_dynamic_cre", {
        "dependent": "y", "regressors": ["x1"], "endogenous": [],
        "included_exogenous": [], "excluded_instruments": [],
        "entity_key": "id", "time_key": "t", "frequency": "monthly",
    })


def _v32_cre_design(frame):
    """CRE regressors [1, y_{t-1}, x_t, xbar_i, y_i0] on fitted rows t>=1."""
    y = frame["y"].to_numpy(); x = frame["x1"].to_numpy()
    ids = frame["id"].to_numpy()
    units: dict[str, list[int]] = {}
    for i, e in enumerate(ids):
        units.setdefault(e, []).append(i)
    order = {e: j for j, e in enumerate(units)}
    rows, grp, yf = [], [], []
    for e, idxs in units.items():
        xbar = x[idxs].mean(); y0 = y[idxs[0]]
        for k, i in enumerate(idxs):
            if k == 0:
                continue
            rows.append([1.0, y[idxs[k - 1]], x[i], xbar, y0])
            grp.append(order[e]); yf.append(y[i])
    return np.array(rows), np.array(yf), np.array(grp), len(units)


@pytest.mark.parametrize("_case", [0], ids=["V32-positive"])
def test_panel_logit_cre_matches_python_quadrature_mle(_case):
    _require_r()
    frame = _v32_frame()
    prep = _prepared(frame, _v32_decl(), periods=tuple(frame["t"].tolist()),
                     entities=tuple(frame["id"].tolist()))
    fit = fit_r("panel_logit_dynamic_cre", prep)
    assert fit.variant_id == "panel_logit_dynamic_cre" and "lme4" in fit.engine
    assert fit.nobs == 1350 and fit.metrics["n_groups"] == 150.0
    assert fit.metrics["nAGQ"] == 9.0
    keys = ["(Intercept)", "lagged_dependent", "regressor_1",
            "entity_mean_regressor_1", "initial_dependent"]
    beta_r = np.array([fit.coefficients[k] for k in keys])
    sd_r = float(fit.metrics["random_intercept_sd"])

    Xf, yf, grp, G = _v32_cre_design(frame)
    # The CRE conditioning set itself: fit.design must be exactly this matrix
    # (column order per fit.design_names: intercept, ylag, x, xbar, y0).
    assert fit.design_names == ("(Intercept)", "ylag", "v_x1", "v_xbar1", "y0")
    assert np.max(np.abs(fit.design - Xf)) < 1e-12

    def gh_loglik(params, nodes):
        beta = params[:5]; sigma = math.exp(params[5])
        gx, gw = np.polynomial.hermite_e.hermegauss(nodes)
        wts = gw / math.sqrt(2 * math.pi)
        eta = (Xf @ beta)[:, None] + sigma * gx[None, :]
        ll_obs = yf[:, None] * eta - np.logaddexp(0.0, eta)
        ll_g = np.zeros((G, nodes))
        np.add.at(ll_g, grp, ll_obs)
        mx = ll_g.max(axis=1, keepdims=True)
        return float(np.sum(mx[:, 0] + np.log(np.sum(wts[None, :] * np.exp(ll_g - mx), axis=1))))

    betas = {}
    for nodes in (9, 21):
        res = minimize(lambda p: -gh_loglik(p, nodes),
                       np.array([0.0, 0.0, 0.0, 0.0, 0.0, math.log(0.5)]),
                       method="BFGS", options={"maxiter": 500})
        # BFGS may stop on precision loss at the optimum (status 2); the
        # cross-checks below (agreement with lme4 at 1e-3) are the evidence.
        assert np.all(np.isfinite(res.x)) and math.isfinite(res.fun)
        assert res.message.find("precision loss") >= 0 or res.success
        betas[nodes] = res.x
        # T1 vs lme4 AGQ9; T3 node-doubling stability (9 -> 21 nodes).
        assert np.max(np.abs(res.x[:5] - beta_r)) < 1e-3
        assert abs(math.exp(res.x[5]) - sd_r) < 1e-3
        assert abs(fit.metrics["loglik"] - (-res.fun)) < 1e-3
    assert np.max(np.abs(betas[9][:5] - betas[21][:5])) < 1e-3
    # DGP recovery: state dependence 0.9, covariate 0.7.
    assert abs(beta_r[1] - 0.9) < 0.25
    assert abs(beta_r[2] - 0.7) < 0.25
    assert 0.0 < float(fit.metrics["random_intercept_variance"]) < 4.0
    assert fit.convergence.get("converged") is True
    assert all(math.isfinite(v) for v in fit.standard_errors.values())


@pytest.mark.parametrize("_case", [0], ids=["V32-adverse"])
def test_panel_logit_cre_unbalanced_and_quadrature_tamper_refused(_case):
    _require_r()
    frame = _v32_frame()
    # Mid-unit gap: unit u0 loses t=5, breaking the regular balanced window
    # (lagged outcome and entity means would silently change meaning).
    gapped = frame.loc[~((frame["id"] == "u0") & (frame["t"] == 5))].reset_index(drop=True)
    prep = _prepared(gapped, _v32_decl(), periods=tuple(gapped["t"].tolist()),
                     entities=tuple(gapped["id"].tolist()))
    with pytest.raises(FitRefusal) as exc:
        fit_r("panel_logit_dynamic_cre", prep)
    assert exc.value.code == "unbalanced_panel"
    # Quadrature order is pinned at 9 by the variant declaration; a caller
    # may not silently re-declare the integral approximation.
    full = _prepared(frame, _v32_decl(), periods=tuple(frame["t"].tolist()),
                     entities=tuple(frame["id"].tolist()))
    with pytest.raises(FitRefusal) as exc2:
        fit_r("panel_logit_dynamic_cre", full, {"nAGQ": 5})
    assert exc2.value.code == "invalid_settings"
