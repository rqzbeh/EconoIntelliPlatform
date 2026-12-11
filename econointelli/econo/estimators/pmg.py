"""Pesaran-Shin-Smith pooled mean group (PMG) estimator, Gaussian ML.

Model (balanced window, caller calendar-aligned; nothing is dropped or
re-aligned here). Levels ARDL(p, q) for group i, estimation rows
``t = t0..T-1`` with ``t0 = max(p, q)``::

    y_it = a_i + sum_{j=1..p} rho_ij y_{i,t-j}
               + sum_{j=0..q} b_ij' x_{i,t-j} + e_it

Error-correction form estimated by PMG::

    dy_it = c_i + phi_i (y_{i,t-1} - theta' x_{i,t-1})
              + sum_{j=1..p-1} psi_ij dy_{i,t-j}
              + sum_{j=0..q-1} gamma_ij' dx_{i,t-j} + e_it        (q >= 1)

``q = 0`` is the distinct levels case ``y_it = ... + b_i0' x_it``. Its
exact ECM form has **no** dx block and the contemporaneous regressor
``phi_i (y_{i,t-1} - theta' x_it)``: putting a free ``gamma_i0' dx_it``
block there instead would silently estimate ARDL(p,1) (its theta would be
``(b_i0+b_i1)/(1-sum rho)``), so q=0 is implemented in the contemporaneous
form above, where ``theta = b_i0/(1 - sum_j rho_ij)`` and the levels map is
exact (verified by the T0 levels-OLS identity tests). ``dx_coefficients``
therefore has q*K columns (zero columns when q=0).

where ``phi_i = (sum_j rho_ij) - 1`` is the group adjustment coefficient,
``theta = (sum_j b_ij)/(1 - sum_j rho_ij)`` is the common long-run slope
vector pooled across groups, ``c_i = -phi_i * mu_i`` with group long-run
intercept ``mu_i = a_i/(1 - sum_j rho_ij)``, and
``e_it ~ N(0, sigma_i^2)`` independent across groups and time. The term
``c_i`` is present only when ``intercept=True``; with ``intercept=False``
``a_i = 0`` and ``mu_i = 0`` for every group.

Lag/sample convention: ``p >= 1`` is the number of lagged levels of y
(including the error-correction regressor y_{i,t-1}); the number of lagged
*differences* is ``p-1``. ``q`` is the highest lag of x in levels.
Supported ``q`` is {0, 1, 2}; ``q >= 3`` refuses (code ``unsupported_q``)
rather than approximating with fewer lag blocks. Estimation rows per group
``n_i = T - max(p, q)``; ineffective lags are never silently zero-padded.

Estimation: exact Gaussian conditional ML over theta. Conditional on theta,
each group's coefficients are linear given phi_i included in the regression
(the ect0 regressor column is ``y_{i,t-1} - theta' x_{i,t-1}``), and
sigma_i^2 profiles out in closed form as SSR_i/n_i. The profile objective
``sum_i n_i log(SSR_i(theta)/n_i)`` is minimized from three deterministic
starts (zeros, +0.5 ones, -0.5 ones) with L-BFGS-B; the best converged
objective wins, and all starts are recorded. This is the "profile Gaussian
likelihood" slice of the PLAN seam; no host dependency beyond numpy/scipy.

Failure discipline (never substitute another estimator — no separate
single-series ARDL fits, no mean-group fallback, no pseudo-inverse):
- ``invalid_shape`` / ``non_finite`` / ``invalid_lag`` / ``unsupported_q`` /
  ``invalid_setting``: malformed inputs or settings.
- ``insufficient_sample``: too few estimation rows for the declared model.
- ``rank_deficient``: per-group design rank failure, or pooled theta
  identification failure (the pooled regressor matrix
  ``[xlag1_i , short-run blocks_i]`` must have full column rank).
- ``sigma_boundary``: noiseless fit (some SSR ~ 0) — variance at the
  boundary, likelihood unbounded; no finite ML reported.
- ``adjustment_divergent``: estimated phi_i >= 0 for some group
  (away-from-equilibrium adjustment). This is a refusal, not a warning:
  phi_i = 0 additionally makes theta unidentified for that group.
- ``nonconvergence``: no start converged within the iteration budget.
- ``numerical_failure``: non-finite objective/gradient or linear-algebra
  failure during optimization.

Convergence to a local optimum is reported honestly: ``converged`` means
the winning start met the gradient tolerance; it does **not** prove a
global optimum, and it does **not** prove numerical parity with any
reference PMG implementation (EViews PMG, Stata ``xtpmg``). No vetted
turnkey reference exists in the searched open stack (the CRAN package
named ``pmg`` is an unrelated GUI; spec-verification.md V31/B-01), so
reference parity remains an open release gap. ``parity_claim`` is therefore
always ``None``. Information criteria use the recorded convention
``AIC = -2*ll + 2k``, ``BIC = -2*ll + k*log(nobs)``,
``HQ = -2*ll + 2k*log(log(nobs))`` with ``k`` counting theta, all per-group
coefficients and all sigma_i^2 (spec-verification.md P-07) over
``nobs = N*n_i``. Tolerances: optimizer gradient tolerance defaults to
``tol=1e-7`` (relative sd of the objective is O(nobs); see ``tol`` docs).

Result dict keys: ``model``, ``theta`` (K,), ``adjustment`` (phi, N,),
``constant`` (c, N,), ``long_run_intercept`` (mu, N,), ``dy_lag_coefficients``
(N, p-1), ``dx_coefficients`` (N, q*K; lag-major blocks),
``sigma2`` (N,), ``loglik``, ``nobs``, ``n_groups``, ``periods_per_group``,
``t0``, ``k_params``, ``aic``, ``bic``, ``hq``, ``converged``,
``gradient_norm``, ``optimizer``, ``starts`` (per-start records),
``checks`` (rank/adjustment/sigma feasibility), ``parity_claim`` (None).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import LinAlgError as _ScipyLinAlgError

__all__ = ["PmgError", "fit_pmg"]

_MAX_Q = 2
_SIGMA2_FLOOR = 1e-300
_PHI_TOL = 1e-12


class PmgError(ValueError):
    """Refusal of the PMG fit with a machine-readable ``code`` (data-free message)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _as_float_array(value, name: str) -> np.ndarray:
    """Convert to a fresh float64 array; refuse non-numeric/non-finite input.

    Conversion failures are ``invalid_shape``; non-finite values (including
    NaN bodies introduced by float conversion of strings like "nan") are
    ``non_finite``. A copy is returned so callers' arrays are never mutated.
    """
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PmgError("invalid_shape", f"{name} is not a numeric array") from exc
    if arr.dtype != np.float64:
        raise PmgError("invalid_shape", f"{name} is not a numeric array")
    if not np.all(np.isfinite(arr)):
        raise PmgError("non_finite", f"{name} contains non-finite values")
    return np.array(arr, dtype=float, copy=True)


def _validate_array_inputs(y_raw, x_raw, p_raw, q_raw, intercept_raw):
    if isinstance(intercept_raw, bool):
        intercept = intercept_raw
    else:
        raise TypeError("intercept must be a bool")

    for name, v in (("p", p_raw), ("q", q_raw)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise PmgError("invalid_lag", f"{name} must be an integer")
    p, q = int(p_raw), int(q_raw)
    if p < 1 or q < 0:
        raise PmgError("invalid_lag", "require p >= 1 and q >= 0")
    if q > _MAX_Q:
        raise PmgError("unsupported_q", f"q={q} is not supported (supported q: 0, 1, 2)")

    y = _as_float_array(y_raw, "y")
    x = _as_float_array(x_raw, "x")
    if y.ndim != 2 or x.ndim != 3:
        raise PmgError("invalid_shape", "require y with shape (N, T) and x with shape (N, T, K)")
    N, T = y.shape
    if N < 1 or T < 1 or x.shape[2] < 1:
        raise PmgError("invalid_shape", "require N >= 1, T >= 1, K >= 1")
    if x.shape[0] != N or x.shape[1] != T:
        raise PmgError("invalid_shape", "y and x must share the same (N, T) window")
    return y, x, p, q, intercept


def _theta_regressor(y_i, x_i, rows, q, theta):
    """Ect regressor for one group: y_{t-1} - theta' x_{t-1} (q>=1) or
    y_{t-1} - theta' x_t (q=0, the exact ARDL(p,0) contemporaneous form)."""
    if q == 0:
        return y_i[rows - 1] - x_i[rows, :] @ theta
    return y_i[rows - 1] - x_i[rows - 1, :] @ theta


def _static_blocks(y_i, x_i, p, q, intercept):
    """(w, rows, S) for one group; S = [const?] + dy lags + dx blocks (q>=1 only)."""
    T = len(y_i)
    t0 = max(p, q)
    rows = np.arange(t0, T)
    w = y_i[rows] - y_i[rows - 1]
    cols = []
    if intercept:
        cols.append(np.ones(len(rows)))
    for j in range(1, p):
        cols.append(y_i[rows - j] - y_i[rows - j - 1])
    for j in range(q):  # q dx lags (0..q-1); none when q=0
        s = rows - j
        cols.append(x_i[s, :] - x_i[s - 1, :])
    S = np.column_stack(cols) if cols else np.zeros((len(rows), 0))
    return w, rows, S


def _design_rank(Z: np.ndarray) -> int:
    try:
        return int(np.linalg.matrix_rank(Z))
    except np.linalg.LinAlgError as exc:
        raise PmgError("numerical_failure", "rank computation failed") from exc


def _validate_settings(tol_raw, maxiter_raw):
    """Return (tol, maxiter) as plain numbers or raise ``invalid_setting``."""
    if isinstance(tol_raw, bool) or not isinstance(tol_raw, (int, float, np.floating)):
        raise PmgError("invalid_setting", "tol must be a real number")
    tol_f = float(tol_raw)
    if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
        raise PmgError("invalid_setting", "tol must be finite and in (0, 1)")
    if isinstance(maxiter_raw, bool) or not isinstance(maxiter_raw, (int, np.integer)):
        raise PmgError("invalid_setting", "maxiter must be an integer")
    maxiter_i = int(maxiter_raw)
    if maxiter_i < 1:
        raise PmgError("invalid_setting", "maxiter must be >= 1")
    return tol_f, maxiter_i


def fit_pmg(y, x, *, p, q, intercept=True, tol=1e-7, maxiter=2000) -> dict:
    """Fit the Pesaran-Shin-Smith PMG model by Gaussian conditional ML.

    Parameters
    ----------
    y : array-like, shape (N, T)
        Dependent variable on the balanced (group, period) window; rows are
        groups, columns are consecutive periods, already calendar-aligned by
        the caller. No alignment, imputation or row dropping is done here.
    x : array-like, shape (N, T, K)
        Regressors on the same window; ``K >= 1`` columns.
    p : int >= 1
        Lag order of y in levels (see module docstring for the ECM mapping).
    q : int in {0, 1, 2}
        Highest lag of x in levels. ``q >= 3`` refuses (``unsupported_q``).
    intercept : bool, default True
        Group-specific constant in the ECM (equivalently group long-run
        intercept). False forces zero long-run intercepts.
    tol : float, default 1e-7
        Gradient tolerance for L-BFGS-B (``gtol``). The profile objective
        is O(nobs) in magnitude, so gtol=1e-7 is far tighter than sampling
        noise while remaining above double-precision objective noise
        (~1e-12 relative). Must be finite and in (0, 1).
    maxiter : int, default 2000
        L-BFGS-B iteration budget per start.

    Returns
    -------
    dict
        See the module docstring for keys and conventions.

    Raises
    ------
    PmgError
        With a machine ``code`` for every expected refusal (see module
        docstring). No substitute fit is returned on failure.
    TypeError
        If ``intercept`` is not a bool.
    """
    # --- settings/domain validation (order: intercept, lags, arrays) ----
    tol_f, maxiter_i = _validate_settings(tol, maxiter)

    y_arr, x_arr, p_i, q_i, intercept_b = _validate_array_inputs(y, x, p, q, intercept)
    N, T = y_arr.shape
    K = x_arr.shape[2]
    t0 = max(p_i, q_i)
    n_i = T - t0
    n_dy = p_i - 1
    n_dx = q_i  # dx lag blocks; 0 when q=0 (contemporaneous-ect form)
    m_static = (1 if intercept_b else 0) + n_dy + n_dx * K  # excl. phi column
    m_i = m_static + 1  # per-group coefficients incl. phi

    # --- sample adequacy -------------------------------------------------
    if n_i <= m_i:
        raise PmgError(
            "insufficient_sample",
            f"equations underdetermined: n_i={n_i} rows per group vs {m_i} coefficients",
        )

    # --- static blocks ----------------------------------------------------
    blocks = []
    for i in range(N):
        w, rows, S = _static_blocks(y_arr[i], x_arr[i], p_i, q_i, intercept_b)
        blocks.append((w, rows, S))

    # --- per-group design rank: [S, ylag1] must be full column rank -------
    # (ect column at theta=0 is ylag1; rank failure here means the short-run
    # design itself is collinear — e.g. a group with constant x.)
    group_ranks = []
    for i, (w, rows, S) in enumerate(blocks):
        ylag1 = y_arr[i][rows - 1]
        Z = np.column_stack([S, ylag1]) if S.shape[1] else ylag1[:, None]
        r = _design_rank(Z)
        group_ranks.append(r)
        if r < Z.shape[1]:
            raise PmgError(
                "rank_deficient",
                f"group {i} short-run design is rank deficient",
            )

    # --- pooled theta identification rank --------------------------------
    # Theta enters each equation only through phi_i * ect_i (ect_i linear in
    # theta), so identification requires the stacked [x_theta_i, S_i] design
    # (the total linear span theta shifts the regressors in) to be full rank.
    pooled_parts = []
    for i, (w, rows, S) in enumerate(blocks):
        if q_i == 0:
            x_theta = x_arr[i][rows, :]
        else:
            x_theta = x_arr[i][rows - 1, :]
        pooled_parts.append(np.hstack([x_theta, S]))
    pooled_Z = np.vstack(pooled_parts)
    pooled_rank = _design_rank(pooled_Z)
    pooled_required = K + m_static
    if pooled_rank < pooled_required:
        raise PmgError(
            "rank_deficient",
            "pooled long-run identification fails (collinear regressors)",
        )

    # --- profile objective -------------------------------------------------
    def group_fit(theta):
        """Return (ssr_list, coef_list) conditional on theta."""
        ssrs, coefs = [], []
        for i, (w, rows, S) in enumerate(blocks):
            ect0 = _theta_regressor(y_arr[i], x_arr[i], rows, q_i, theta)
            Z = np.column_stack([S, ect0]) if S.shape[1] else ect0[:, None]
            try:
                coef, *_ = np.linalg.lstsq(Z, w, rcond=None)
            except np.linalg.LinAlgError as exc:
                raise PmgError("numerical_failure", "conditional least squares failed") from exc
            resid = w - Z @ coef
            ssrs.append(float(resid @ resid))
            coefs.append(coef)
        return ssrs, coefs

    def profile_nll(theta):
        try:
            ssrs, _ = group_fit(theta)
        except PmgError:
            return np.inf
        total = 0.0
        for s in ssrs:
            total += n_i * math.log(max(s, _SIGMA2_FLOOR) / n_i)
        return 0.5 * total

    starts_meta = []
    best = None  # (fun, theta, res)
    for label, theta0 in (("zeros", np.zeros(K)),
                          ("plus_half", np.full(K, 0.5)),
                          ("minus_half", np.full(K, -0.5))):
        try:
            res = minimize(
                profile_nll, theta0, method="L-BFGS-B",
                options={"maxiter": maxiter_i, "gtol": tol_f},
            )
        except _ScipyLinAlgError as exc:
            starts_meta.append({
                "label": label, "theta0": [float(v) for v in theta0],
                "status": "failed", "objective": None, "theta": None,
                "nit": 0, "message": f"linear algebra failure: {exc}",
            })
            continue
        fun = float(res.fun) if res.fun is not None else np.inf
        ok = bool(res.success) and math.isfinite(fun)
        starts_meta.append({
            "label": label, "theta0": [float(v) for v in theta0],
            "status": "converged" if ok else "not_converged",
            "objective": fun if math.isfinite(fun) else None,
            "theta": [float(v) for v in res.x] if ok else None,
            "nit": int(getattr(res, "nit", 0)),
            "message": str(res.message),
        })
        if ok and (best is None or fun < best[0]):
            best = (fun, np.asarray(res.x, dtype=float), res)

    if best is None:
        raise PmgError("nonconvergence", "no start converged within the iteration budget")

    fun_best, theta_hat, res_best = best
    ssrs, coefs = group_fit(theta_hat)
    sigma2_floor_hit = min(ssrs) <= 1e-12 * n_i or min(s / n_i for s in ssrs) <= _SIGMA2_FLOOR
    if sigma2_floor_hit:
        raise PmgError("sigma_boundary", "noiseless fit: sigma2 at the boundary")
    sigma2 = np.array([s / n_i for s in ssrs], dtype=float)

    # --- unpack per-group coefficients ------------------------------------
    # Column order in Z: [S columns..., ect0]. S order: [const?] , dy lags,
    # dx blocks. phi is the coefficient on ect0 (last column).
    phi = np.empty(N)
    const = np.zeros(N)
    dy_coefs = np.zeros((N, n_dy))
    dx_coefs = np.zeros((N, n_dx * K))
    off = 1 if intercept_b else 0
    for i, coef in enumerate(coefs):
        phi[i] = coef[-1]
        if intercept_b:
            const[i] = coef[0]
        if n_dy:
            dy_coefs[i] = coef[off:off + n_dy]
        dx_coefs[i] = coef[off + n_dy:off + n_dy + n_dx * K]

    if np.any(phi >= -_PHI_TOL):
        # phi >= 0: adjustment away from equilibrium (or no adjustment),
        # which also destroys theta identification. Refuse, do not substitute.
        bad = int(np.argmax(phi >= -_PHI_TOL))
        raise PmgError(
            "adjustment_divergent",
            f"group {bad} adjustment is not mean-reverting (phi={phi[bad]:.6g} >= 0)",
        )

    mu = -const / phi if intercept_b else np.zeros(N)

    # Report the full Gaussian log-likelihood (authoritative; the profile
    # objective compared across starts differs only by constants):
    # ll = -0.5 * sum_i [ n_i * (log(2pi) + log(sigma2_i) + 1) ].
    loglik = -0.5 * float(np.sum(n_i * (math.log(2 * math.pi) + np.log(sigma2) + 1.0)))
    if not math.isfinite(loglik):
        raise PmgError("numerical_failure", "non-finite log-likelihood at the optimum")

    # Gradient norm at the optimum via finite differences on the profile
    # objective (cheap, K small; recorded as convergence evidence).
    grad_norm = _profile_grad_norm(profile_nll, theta_hat)

    nobs = N * n_i
    k_params = K + N * m_i + N  # theta + group coefs + sigma2 per group
    aic = -2.0 * loglik + 2.0 * k_params
    bic = -2.0 * loglik + k_params * math.log(nobs)
    hq = -2.0 * loglik + 2.0 * k_params * math.log(math.log(nobs)) if nobs > 2 else float("nan")

    return {
        "model": (
            "Pesaran-Shin-Smith pooled mean group (Gaussian conditional ML); "
            f"ARDL(p={p_i}, q={q_i}), intercept={intercept_b}, t0={t0}, "
            "common long-run slopes, group-specific adjustment/short-run/sigma2; "
            "no reference parity claimed (see parity_claim)"
        ),
        "theta": theta_hat,
        "adjustment": phi,
        "constant": const,
        "long_run_intercept": mu,
        "dy_lag_coefficients": dy_coefs,
        "dx_coefficients": dx_coefs,
        "sigma2": sigma2,
        "loglik": float(loglik),
        "nobs": int(nobs),
        "n_groups": int(N),
        "periods_per_group": int(n_i),
        "t0": int(t0),
        "k_params": int(k_params),
        "aic": float(aic),
        "bic": float(bic),
        "hq": float(hq),
        "converged": True,
        "gradient_norm": float(grad_norm),
        "optimizer": "L-BFGS-B (scipy.optimize.minimize), 3 deterministic starts",
        "starts": starts_meta,
        "checks": {
            "group_design_ranks": [int(r) for r in group_ranks],
            "pooled_theta_rank": int(pooled_rank),
            "pooled_rank_required": int(pooled_required),
            "phi_mean_reverting": bool(np.all(phi < -_PHI_TOL)),
            "sigma2_positive": bool(np.all(sigma2 > _SIGMA2_FLOOR)),
        },
        "parity_claim": None,
    }


def _profile_grad_norm(profile_nll, theta) -> float:
    """Central-difference gradient norm of the profile objective at theta."""
    K = len(theta)
    g = np.zeros(K)
    for j in range(K):
        h = 1e-6 * max(1.0, abs(theta[j]))
        tp = theta.copy(); tp[j] += h
        tm = theta.copy(); tm[j] -= h
        g[j] = (profile_nll(tp) - profile_nll(tm)) / (2.0 * h)
    n = float(np.linalg.norm(g))
    return n if math.isfinite(n) else float("inf")
