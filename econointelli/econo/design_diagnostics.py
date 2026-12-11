"""Design diagnostics: genuine Newey-West HAC covariance and OLS hat values.

This module owns two *scoped* quantities that the release suite
(``tests/release_diagnostics.py``) left open:

* **D-21 HAC covariance** -- the Bartlett-kernel Newey-West covariance of an
  OLS fit on a declared, contiguous, ordered time-series sample, numerically
  identical to R ``sandwich::NeweyWest`` (3.1-3) under pinned options.
* **D-19b design leverage** -- the hat-matrix diagonal
  ``h_i = x_i'(X'X)^{-1}x_i`` of an eligible OLS design, computed by a
  numerically stable QR/SVD route. Design leverage is x-distance only: it
  carries **no p-value** and is never volatility (Engle-Ng) leverage.

Conventions (exactly the R ``sandwich`` ``NeweyWest`` ones; see
``tests/test_r_diagnostics.py`` frozen oracles):

- kernel: Bartlett weights ``w_j = 1 - j/(L+1)`` for ``j = 0..L``;
- scores ``u_t = e_t * x_t`` (OLS residuals times design rows);
- meat ``S = (1/n) * [ sum_j w_j * Gamma_j ]`` symmetrised, in the
  ``meatHAC`` form ``S = 2*sum_j w_j*Gamma_j - Gamma_0`` with
  ``Gamma_j = (1/n) * sum_t u_t u_{t-j}'``;
- bread ``(X'X)^{-1}``; covariance ``(X'X)^{-1} S (X'X)^{-1}``;
- ``prewhite=True`` (the R default): fit a VAR(1) by OLS to the scores
  (no demeaning, lag rows only), form residuals, compute the Bartlett meat
  on the ``n-1`` residuals, and recolour with
  ``D = (I - A)^{-1}`` where ``A`` is the VAR(1) coefficient matrix --
  ``S <- D' S D``. In Python indexing ``A = B.T`` with
  ``B = argmin ||U_t - U_{t-1} B||``; R's ``ar()$ar`` layout makes its
  ``solve(diag - apply(ar, 2:3, sum))`` equal to ``(I - B)^{-1}`` here, so
  the recolouring is ``(I-B)^{-1}'``-congruent. Both descriptions give the
  identical matrix; the tests pin it against live R.
- ``adjust=True``: multiply the meat by ``n/(n-k)`` (R ``NeweyWest``
  ``adjust``; note R's ``vcovHAC`` *default* is ``adjust=TRUE`` while
  ``NeweyWest`` *default* is ``adjust=FALSE`` -- this module always names
  the choice explicitly, never inherits an unnamed default).
- ``lag=None``: R ``bwNeweyWest`` plug-in bandwidth (Bartlett kernel),
  ``floor`` applied, echoed as ``effective_lag``. The plug-in reuses the
  same VAR(1)-prewhitened scores when ``prewhite=True``.

Validity contract (fail closed, never substitute):

- HAC requires a *declared contiguous ordered time-series sample*: the
  caller must supply ``periods`` (aligned integer calendar positions).
  Gaps (``diff != 1``), duplicates, non-monotone order, panels/entities,
  missing periods, or an undeclared calendar are refused -- lagged score
  products across a gap would be meaningless, so rows are never bridged.
- The design must be finite and full column rank; ``n`` must exceed ``k``
  with residual degrees of freedom, and ``lag`` must satisfy
  ``0 <= lag < n`` (``lag >= n`` refused, as in R).
- If the residuals are all zero (perfect fit) the HAC meat is the zero
  matrix: returned honestly as zeros, never replaced by a classical
  covariance. If the Bartlett meat is not positive semidefinite (possible
  for finite samples at large lags), the covariance is still returned
  verbatim -- standard errors then require non-negative diagonal entries
  and are refused by the caller-facing helper, never silently clipped.
- The hat helper requires a finite design; rank is *reported*
  (``rank`` from the same SVD/QR), and a rank-deficient design is refused
  rather than projected onto an arbitrary subspace. For a full-rank
  design ``sum(h) == rank == k`` and ``0 <= h_i <= 1 - 1e-12`` in exact
  arithmetic; values are clipped only at the ``[-1e-12, 1+1e-12]``
  numerical slack band, anything outside is an engine failure.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

__all__ = [
    "DesignDiagnosticRefusal",
    "HACSettings",
    "HatValues",
    "bartlett_weights",
    "bw_newey_west",
    "hac_covariance_beta",
    "hat_values",
    "newey_west_covariance",
    "resolve_hac_settings",
]

KERNEL = "bartlett"


class DesignDiagnosticRefusal(ValueError):
    """The supplied design/sample/settings cannot support the diagnostic."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _refuse(code: str, message: str) -> DesignDiagnosticRefusal:
    return DesignDiagnosticRefusal(code, message)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HACSettings:
    """Pinned Newey-West options. ``lag=None`` means the bwNeweyWest plug-in."""

    lag: int | None
    prewhite: bool
    adjust: bool
    kernel: str = KERNEL

    def as_settings_dict(self) -> dict:
        return {
            "kernel": self.kernel,
            "lag": self.lag,
            "prewhite": self.prewhite,
            "adjust": self.adjust,
        }


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def resolve_hac_settings(raw: Mapping | None, *, n: int) -> HACSettings:
    """Validate an explicit HAC options mapping (never coerced).

    Accepted keys (all optional, defaults named here -- the caller declares
    them; nothing is inferred from data beyond the documented plug-in):

    - ``hac_kernel`` / ``kernel``: must be exactly ``"bartlett"``
      (case-sensitive). Any other kernel is refused, never substituted.
    - ``hac_lag`` / ``lag``: ``None`` (plug-in) or an integer
      ``0 <= lag < n``. Booleans, floats and strings are refused.
    - ``hac_prewhite`` / ``prewhite``: bool, default ``True`` (R default).
    - ``hac_adjust`` / ``adjust``: bool, default ``False`` (R
      ``NeweyWest`` default -- *not* the ``vcovHAC`` default).

    Unknown keys are refused by the caller (``fit_linear`` settings are a
    closed set); this helper refuses unknown keys it is handed directly.
    """
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise _refuse("invalid_settings", "HAC settings must be a mapping")

    def pick(*names: str):
        vals = [raw[nm] for nm in names if nm in raw]
        if len(vals) > 1 and any(v is not vals[0] and v != vals[0] for v in vals[1:]):
            raise _refuse("invalid_settings",
                          f"conflicting HAC settings under aliases {names}")
        return vals[0] if vals else None

    unknown = set(raw) - {"hac_kernel", "kernel", "hac_lag", "lag",
                          "hac_prewhite", "prewhite", "hac_adjust", "adjust"}
    if unknown:
        raise _refuse("invalid_settings",
                      f"unknown HAC setting(s): {sorted(unknown)}")

    kernel = pick("hac_kernel", "kernel")
    if kernel is None:
        kernel = KERNEL
    if not isinstance(kernel, str) or kernel != KERNEL:
        raise _refuse("invalid_settings",
                      f"HAC kernel {kernel!r} is not supported; exactly "
                      f"'{KERNEL}' (Bartlett/Newey-West) is implemented -- "
                      "no other kernel is ever substituted")

    lag = pick("hac_lag", "lag")
    if lag is not None:
        if not _is_int(lag):
            raise _refuse("invalid_settings",
                          "HAC lag must be null (plug-in) or an integer; "
                          "booleans/floats/strings are refused, never coerced")
        if int(lag) < 0 or int(lag) >= n:
            raise _refuse("invalid_settings",
                          "HAC lag must satisfy 0 <= lag < n")
        lag = int(lag)

    prewhite = pick("hac_prewhite", "prewhite")
    if prewhite is None:
        prewhite = True
    if not isinstance(prewhite, bool):
        raise _refuse("invalid_settings", "HAC prewhite must be a boolean")

    adjust = pick("hac_adjust", "adjust")
    if adjust is None:
        adjust = False
    if not isinstance(adjust, bool):
        raise _refuse("invalid_settings", "HAC adjust must be a boolean")

    return HACSettings(lag=lag, prewhite=bool(prewhite), adjust=bool(adjust),
                       kernel=KERNEL)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _as_finite_matrix(X: object, what: str = "design") -> np.ndarray:
    try:
        A = np.asarray(X, dtype=float)
    except (TypeError, ValueError):
        raise _refuse("invalid_input", f"{what} must be a numeric matrix")
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
        raise _refuse("invalid_input", f"{what} must be a non-empty 2-D matrix")
    if not np.all(np.isfinite(A)):
        raise _refuse("non_finite_input", f"{what} must be finite on every row")
    return A


def _validate_periods(periods: object, n: int) -> np.ndarray:
    """Require a declared contiguous ordered calendar (diff == 1, unique)."""
    if periods is None:
        raise _refuse("calendar_undeclared",
                      "HAC requires a declared ordered calendar: supply "
                      "aligned integer periods for the fitted rows")
    try:
        p = np.asarray(periods)
    except (TypeError, ValueError):
        raise _refuse("invalid_calendar", "periods must be aligned integers")
    if p.ndim != 1 or len(p) != n:
        raise _refuse("invalid_calendar",
                      "periods must align one-to-one with the fitted rows")
    if not np.all(np.isfinite(p.astype(float))):
        raise _refuse("invalid_calendar", "periods must be finite")
    pf = p.astype(float)
    if not np.all(pf == np.round(pf)):
        raise _refuse("invalid_calendar", "periods must be integer positions")
    pi = pf.astype(np.int64)
    if len(pi) > 1 and np.any(np.diff(pi) != 1):
        raise _refuse("calendar_not_contiguous",
                      "HAC requires a contiguous ordered time-series sample "
                      "(periods strictly increasing by 1); gaps, duplicates "
                      "or reordering are refused -- lagged products never "
                      "bridge a calendar gap")
    return pi


# ---------------------------------------------------------------------------
# Bartlett Newey-West core (R sandwich meatHAC / NeweyWest replication)
# ---------------------------------------------------------------------------

def bartlett_weights(lag: int) -> np.ndarray:
    """Bartlett weights ``w_j = 1 - j/(L+1)``, ``j = 0..L``."""
    if not _is_int(lag) or int(lag) < 0:
        raise _refuse("invalid_settings", "lag must be a non-negative integer")
    L = int(lag)
    return np.array([1.0 - j / (L + 1) for j in range(L + 1)], dtype=float)


def _var1_scores(U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS VAR(1) (demean=False) on scores; returns (residuals, B).

    ``B`` is the ``[lag, eq]`` coefficient matrix with
    ``U_t ~= U_{t-1} B`` fitted on rows ``1..n-1`` of ``U``.
    """
    Ulag = U[:-1]
    Ucur = U[1:]
    # lstsq (SVD) -- stable even if the lagged scores are near-singular;
    # R ar(method="ols") via lm matches this to machine precision on the
    # pinned fixtures (verified live against R 4.6.2 / sandwich 3.1-3).
    B, *_ = np.linalg.lstsq(Ulag, Ucur, rcond=None)
    resid = Ucur - Ulag @ B
    return resid, B


def _bartlett_meat(U: np.ndarray, lag: int) -> np.ndarray:
    """Unscaled Bartlett long-run meat of rows ``U`` (meatHAC form).

    ``S = 2 * sum_j w_j Gamma_j - Gamma_0`` with ``Gamma_j`` the lag-j
    cross-product sums (sums, not means -- the ``1/n`` normalisation is
    applied by the caller, mirroring ``meatHAC``'s ``rval = utu/n.orig``).
    """
    n = U.shape[0]
    w = bartlett_weights(lag)
    S = 0.5 * (U.T @ U) * w[0]
    for j in range(1, lag + 1):
        if w[j] == 0.0:
            continue
        S = S + w[j] * (U[j:].T @ U[:-j])
    S = S + S.T
    return S


def _scores_and_recolour(U: np.ndarray, settings: HACSettings, lag: int) -> np.ndarray:
    """Meat (before the ``1/n`` scaling) honouring prewhite/adjust."""
    n, k = U.shape
    if settings.prewhite:
        Uw, B = _var1_scores(U)
        meat = _bartlett_meat(Uw, lag)
        # R sandwich meatHAC:
        #   D = solve(diag(k) - apply(var.fit$ar, 2:3, sum))
        #   utu <- crossprod(t(D), utu) %*% t(D)    ==  D %*% utu %*% t(D)
        # With Python B[lag,eq] (U_t ~= U_{t-1} B), R's apply(ar,2:3,sum)
        # equals t(B) (verified against R 4.6.2 ar()), so
        # D = (I - t(B))^{-1}. The recolouring is D S D', NOT D' S D --
        # transposing it is the classic transcription trap; the tests pin
        # the correct orientation against live R sandwich 3.1-3.
        D = np.linalg.inv(np.eye(k) - B.T)
        meat = D @ meat @ D.T
    else:
        meat = _bartlett_meat(U, lag)
    if settings.adjust:
        meat = (n / (n - k)) * meat
    return meat


def bw_newey_west(U: np.ndarray, *, prewhite: bool = True,
                  weights: np.ndarray | None = None) -> float:
    """R ``sandwich::bwNeweyWest`` plug-in bandwidth (Bartlett kernel).

    Replicates the R computation on score matrix ``U``: optional VAR(1)
    prewhitening (``n <- n - 1``), ``m = floor((3 if prewhite else 4) *
    (n/100)^(2/9))``, lag-moment ratio ``s1/s0`` of the scalar aggregate
    ``hw = U_w %*% weights`` (all-ones weights unless supplied; R zeroes
    the intercept column's weight -- callers holding the design use
    :func:`hac_covariance_beta`, which applies that rule), then
    ``1.1447 * ((s1/s0)^2)^(1/3) * (n+prewhite)^(1/3)``. Returns the
    unfloored bandwidth; ``NeweyWest`` floors it.
    """
    U = _as_finite_matrix(U, "scores")
    n, k = U.shape
    if weights is None:
        wvec = np.ones(k)
    else:
        wvec = np.asarray(weights, dtype=float).ravel()
        if wvec.size != k or not np.all(np.isfinite(wvec)):
            raise _refuse("invalid_input", "bandwidth weights must align with scores")
    if prewhite:
        Uw, _B = _var1_scores(U)
    else:
        Uw = U
    nn = Uw.shape[0]
    m = int(math.floor((3.0 if prewhite else 4.0) * (nn / 100.0) ** (2.0 / 9.0)))
    if m < 0:
        m = 0
    hw = Uw @ wvec
    sigma = []
    for j in range(m + 1):
        if j == 0:
            sigma.append(float(hw @ hw) / nn)
        else:
            sigma.append(float(hw[j:] @ hw[:-j]) / nn)
    sigma = np.array(sigma, dtype=float)
    s0 = float(sigma[0] + 2.0 * np.sum(sigma[1:])) if len(sigma) > 1 else float(sigma[0])
    s1 = float(2.0 * np.sum(np.arange(1, len(sigma), dtype=float) * sigma[1:])) if len(sigma) > 1 else 0.0
    if s0 == 0.0 or not math.isfinite(s0):
        # Degenerate aggregate (e.g. zero scores): R returns NaN here;
        # refuse rather than invent a bandwidth.
        raise _refuse("not_estimable",
                      "Newey-West plug-in bandwidth is undefined "
                      "(zero long-run-variance aggregate)")
    return float(1.1447 * abs((s1 / s0) ** 2) ** (1.0 / 3.0)
                 * ((nn + (1 if prewhite else 0)) ** (1.0 / 3.0)))


def _bw_for_design(U: np.ndarray, X: np.ndarray, *, prewhite: bool) -> float:
    """bwNeweyWest with R's intercept-weight rule applied to scores.

    R zeroes the weight of the ``(Intercept)`` column; its fallback
    (``colSums((umat - res)^2) < 1e-16``) zeroes any score column equal
    to the residual vector. For OLS scores ``U_t = e_t x_t`` that is
    exactly a constant-``1`` design column. Reproduce that rule here:
    columns of ``X`` that are identically 1 get weight 0; if that
    zeroes everything, R resets all weights to 1.
    """
    weights = np.ones(U.shape[1])
    const_cols = np.all(X == X[0:1, :], axis=0) & np.all(np.abs(X - 1.0) < 1e-15, axis=0)
    if np.any(const_cols) and not np.all(const_cols):
        weights[const_cols] = 0.0
    return bw_newey_west(U, prewhite=prewhite, weights=weights)


def _effective_lag(U: np.ndarray, X: np.ndarray, settings: HACSettings) -> int:
    if settings.lag is not None:
        return int(settings.lag)
    bw = _bw_for_design(U, X, prewhite=settings.prewhite)
    eff = int(math.floor(bw))
    if eff < 0:
        eff = 0
    if eff >= U.shape[0]:
        raise _refuse("invalid_settings",
                      "plug-in HAC lag exceeds the sample size")
    return eff


def newey_west_covariance(resid: np.ndarray, X: np.ndarray, *,
                          settings: HACSettings) -> np.ndarray:
    """Bartlett Newey-West covariance of OLS ``y ~ X`` from residuals.

    ``resid`` and ``X`` must be aligned, finite, ordered rows of a single
    contiguous sample (calendar contiguity is enforced by
    :func:`hac_covariance_beta`, which owns the sample contract; this core
    takes the rows as given). Returns the symmetric ``(k, k)`` covariance
    ``(X'X)^{-1} S (X'X)^{-1}`` with ``S`` the Bartlett meat (``1/n``
    scaled), prewhitening/adjust per ``settings``.
    """
    e = np.asarray(resid, dtype=float).ravel()
    A = _as_finite_matrix(X)
    if e.ndim != 1 or len(e) != A.shape[0]:
        raise _refuse("invalid_input", "residuals must align with design rows")
    if not np.all(np.isfinite(e)):
        raise _refuse("non_finite_input", "residuals must be finite")
    n, k = A.shape
    if n <= k:
        raise _refuse("insufficient_observations",
                      "HAC covariance requires n > k (residual degrees of freedom)")
    if settings.kernel != KERNEL:
        raise _refuse("invalid_settings",
                      f"kernel {settings.kernel!r} is not Bartlett; refused, "
                      "never substituted")
    lag = settings.lag
    if lag is not None and (not _is_int(lag) or int(lag) < 0 or int(lag) >= n):
        raise _refuse("invalid_settings", "HAC lag must satisfy 0 <= lag < n")
    xtx_inv = _xtx_inv_stable(A)
    U = A * e[:, None]
    eff = _effective_lag(U, A, settings)
    # R sandwich chain, simplified exactly:
    #   meatHAC: rval = utu / n.orig            (utu = _scores_and_recolour)
    #   bread(lm) = n * (X'X)^{-1}
    #   sandwich: bread %*% rval %*% t(bread) / n
    #             = (X'X)^{-1} utu (X'X)^{-1}   (n factors cancel)
    # Verified to machine precision against sandwich 3.1-3 live (see
    # tests/test_covariance_leverage.py); do not add a stray /n here.
    utu = _scores_and_recolour(U, settings, eff)
    cov = xtx_inv @ utu @ xtx_inv
    cov = 0.5 * (cov + cov.T)
    if not np.all(np.isfinite(cov)):
        raise _refuse("not_estimable", "HAC covariance is non-finite")
    return cov


def _xtx_inv_stable(X: np.ndarray) -> np.ndarray:
    """``(X'X)^{-1}`` via QR (stable); rank deficiency is a refusal."""
    n, k = X.shape
    Q, R = np.linalg.qr(X, mode="reduced")
    diag = np.abs(np.diag(R))
    tol = np.finfo(float).eps * max(X.shape) * (float(diag.max()) if diag.size else 0.0)
    if diag.size < k or float(diag.min()) <= tol:
        raise _refuse("rank_deficient", "design is rank deficient")
    Rinv = np.linalg.inv(R)
    return Rinv @ Rinv.T


def hac_covariance_beta(y: np.ndarray, X: np.ndarray, periods: object, *,
                        settings: HACSettings | Mapping | None = None) -> dict:
    """OLS coefficients + Bartlett HAC covariance on a declared sample.

    ``periods`` must be the aligned integer calendar of the ``n`` rows
    (contiguous, strictly increasing by 1) -- see module docstring. The
    OLS fit itself is by SVD ``lstsq``; the covariance is
    :func:`newey_west_covariance` on the resulting residuals.

    Returns a dict: ``coefficients`` (tuple), ``covariance`` (ndarray),
    ``standard_errors`` (tuple; refused if any HAC variance is negative),
    ``residuals``, ``effective_lag``, ``settings`` (resolved dict with
    ``lag`` replaced by the effective lag and ``lag_rule`` naming the
    plug-in when ``lag=None`` was requested), ``nobs``, ``nreg``, ``rank``.
    """
    ya = np.asarray(y, dtype=float).ravel() if y is not None else np.array([])
    A = _as_finite_matrix(X)
    if ya.ndim != 1 or len(ya) != A.shape[0]:
        raise _refuse("invalid_input", "y must align with design rows")
    if not np.all(np.isfinite(ya)):
        raise _refuse("non_finite_input", "y must be finite on every row")
    n, k = A.shape
    if n <= k:
        raise _refuse("insufficient_observations",
                      "HAC covariance requires n > k (residual degrees of freedom)")
    _validate_periods(periods, n)
    resolved = (settings if isinstance(settings, HACSettings)
                else resolve_hac_settings(settings, n=n))
    beta, *_ , rank, _sv = np.linalg.lstsq(A, ya, rcond=None)
    if int(rank) < k:
        raise _refuse("rank_deficient", "design is rank deficient")
    resid = ya - A @ beta
    U = A * resid[:, None]
    eff = _effective_lag(U, A, resolved)
    eff_settings = HACSettings(lag=eff, prewhite=resolved.prewhite,
                               adjust=resolved.adjust, kernel=KERNEL)
    cov = newey_west_covariance(resid, A, settings=eff_settings)
    diag = np.diag(cov)
    if np.any(diag < 0) or not np.all(np.isfinite(diag)):
        raise _refuse("not_estimable",
                      "HAC covariance has negative/non-finite variances at "
                      "the declared lag; standard errors are undefined and "
                      "no alternative covariance is substituted")
    se = tuple(float(v) for v in np.sqrt(diag))
    settings_dict = eff_settings.as_settings_dict()
    settings_dict["lag_rule"] = ("explicit" if resolved.lag is not None
                                 else "bwNeweyWest_plugin_floor")
    if resolved.lag is None:
        settings_dict["requested_lag"] = None
    return {
        "coefficients": tuple(float(v) for v in beta),
        "covariance": cov,
        "standard_errors": se,
        "residuals": resid,
        "effective_lag": int(eff),
        "settings": settings_dict,
        "nobs": int(n),
        "nreg": int(k),
        "rank": int(rank),
    }


# ---------------------------------------------------------------------------
# Hat values (D-19b): stable QR/SVD diagonal, rank reported, no inference
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HatValues:
    """Hat-matrix diagonal of a full-rank design.

    ``values`` are ``h_i = x_i'(X'X)^{-1}x_i`` in row order; ``rank`` is
    the design rank (``== nreg`` for every accepted design, since a
    rank-deficient design is refused); ``nobs``/``nreg`` mirror the
    design shape. There is deliberately **no** p-value, threshold
    verdict field, or volatility field of any kind.
    """

    values: np.ndarray
    rank: int
    nobs: int
    nreg: int

    @property
    def max_hat(self) -> float:
        return float(np.max(self.values)) if self.values.size else 0.0

    @property
    def sum_hat(self) -> float:
        return float(np.sum(self.values))


def hat_values(X: object) -> HatValues:
    """Stable hat diagonal via reduced QR.

    ``h_i = ||Q_i||^2`` for the thin QR factor ``Q`` of a full-rank
    ``X`` -- no explicit ``(X'X)^{-1}`` is formed. Rank is taken from the
    ``R`` diagonal with the standard ``eps * max(shape) * max|diag|``
    tolerance; a rank-deficient (or empty) design is refused. Values
    within ``[-1e-12, 1+1e-12]`` are clipped to ``[0, 1]`` (pure
    round-off slack); anything outside the slack band is an engine
    failure, never a reported leverage number.
    """
    A = _as_finite_matrix(X)
    n, k = A.shape
    Q, R = np.linalg.qr(A, mode="reduced")
    diag = np.abs(np.diag(R))
    scale = float(diag.max()) if diag.size else 0.0
    tol = np.finfo(float).eps * max(A.shape) * scale
    rank = int(np.sum(diag > tol)) if diag.size else 0
    if rank < k:
        raise _refuse("rank_deficient",
                      f"design rank {rank} < {k} columns; hat values are "
                      "defined only for a full-rank design here and no "
                      "projection onto a chosen subspace is invented")
    h = np.einsum("ij,ij->i", Q, Q)
    if not np.all(np.isfinite(h)):
        raise _refuse("not_estimable", "hat values are non-finite")
    slack = 1e-12
    if float(h.min()) < -slack or float(h.max()) > 1.0 + slack:
        raise _refuse("engine_failure",
                      "hat values outside [0, 1] beyond numerical slack")
    h = np.clip(h, 0.0, 1.0)
    return HatValues(values=h, rank=rank, nobs=int(n), nreg=int(k))
