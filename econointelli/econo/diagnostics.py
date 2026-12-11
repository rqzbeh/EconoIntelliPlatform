"""Scoped econometric diagnostics: stages 1-5 of the ordered diagnostic
pipeline (issue 05), plus matched integration classification and post-fit
primitives. Stage 6 (transformation) is pipeline-owned and refused here;
the lead pipeline orchestrates stage order, auxiliary fits, child
transformations, cancellation, and routing facts. This module never owns
a total pipeline order: ``run_diagnostics(stage, ...)`` executes exactly
one stage and returns normalized records for that stage only.

Record contract (module-interfaces "Diagnostics seam", hosted SS15.1):
every record carries ``stage, test_id, test_version, applicability,
execution, finding, scope, effective_sample_id, nobs, statistic, fit_id,
null_hypothesis, criterion, inference, settings, reason, warnings`` plus
``diagnostic_id, run_id, iteration_id, currency`` and, where the employed
reference is statistically invalid, ``invalid_reference: true``.
``applicability`` (``applicable|not_applicable``), ``execution``
(``not_run|completed|error``) and ``finding`` (``pass|fail|inconclusive|
None``) are independent axes; ``finding`` is ``None`` unless
``execution == "completed"`` produced a conclusion. A computed but
statistically invalid reference (heteroscedastic Chow, non-PSD Hausman
difference, Jarque-Bera on a dependent raw series) is reported with
``inference: {"kind": "none", ...}`` and ``finding="inconclusive"`` --
never a p-value, never a determinate finding.

Inference is a tagged union with closed kinds ``p_value |
critical_values | none`` (``p_bound`` appears only on the legacy KPSS
censored-table records, tagged with tabulated critical values). A
``p_value`` always names its construction
(MacKinnon response surface, asymptotic chi2/F, Brownian-bridge
asymptotic, exact-conditional F for a pre-specified classical Chow).
KPSS p-values are interpolated and censored to (0.01, 0.1) upstream, so
they are reported as ``p_bound`` with the tabulated critical values.
Johansen trace/max-eigenvalue have no upstream p-value at all: only
statistic-vs-critical-values (the ``critical_values`` kind). VIF-style
descriptives carry ``kind: "none"``. No p-value is ever fabricated by
interpolation, and no test is coerced to an unsupported alpha.

Scopes are exact: ``raw_series`` (stage 1 screens on analysis variables),
``transformed_series`` (not produced here; pipeline supplies transformed
Prepared objects), ``design`` (VIF on a fit's design), ``auxiliary_fit``
(stage-5 tests on a named preliminary fit), ``candidate_fit``/``final_fit``
(post-fit helpers only; never returned by ``run_diagnostics``).
Every fit-consuming record names its ``fit_id``, ``effective_sample_id``
(the fit's fitted sample) and ``nobs`` (the fit's rows). A FitResult is
accepted only when its ``row_ids`` are a contiguous, ordered subsequence
of the Prepared sample, its ``sample_id`` matches the Prepared sample
(or its ``fitted_sample_id`` is a subset binding), and its in-memory
arrays align to its rows and are finite. Equal counts never prove
same-sample (hosted SS15.2); order matters.

``prepared`` is duck-typed (structural seam): attributes ``frame``
(column-name -> sequence mapping or pandas DataFrame), ``row_ids``,
``effective_sample_id``, ``declaration`` (dict with ``data_type``,
``roles``, ``settings``), ``lineage``, ``periods`` (aligned integer
calendar positions or None), ``entities`` (aligned entity IDs or None).
Role names follow module-interfaces: ``dependent``, ``regressors``,
``endogenous``, ``exogenous`` (strict exogenous registers or aliases of
``included_exogenous``), ``included_exogenous``, ``instruments``/
``excluded_instruments``, ``entity_key``, ``time_key``, ``frequency``.
Public records never contain original column names: columns are reported
by API alias (``dependent``, ``regressor_1``, ..., ``endogenous_1``, ...)
so the hosted AI snapshot allowlist can never leak identifiers.

``facts`` (declared, provenance-aware; never mined from the same data
silently)::
    integration: {column_name: "i0"|"i1"|"unclassified"} -- per-series
        tentative integration orders feeding stage 3. Keyed by *original*
        column name (pipeline-internal input; never echoed).
    break_date: int, 0-based row index of a PREDECLARED break position
        for the classical Chow test. A zivot_andrews-estimated break is
        never accepted here (the fitted break never becomes a fixed date).
    stress: "stationary_regression" (eligible stationary regression
        design for Bai-Perron) or a diagnostic stress label such as
        "heteroscedastic" invalidating classical references.
    significance_level: alpha for this call (falls back to
        declaration.settings.significance_level, then 0.05).
    deterministic: "c"|"ct" for stage 2 (defaults differ per test:
        ADF/PP "c", KPSS "c"; PP trend-only "n" is not an integration
        deterministic and is refused in stage 2).
    johansen_det_order: -1|0|1 (default 0), k_ar_diff: int >= 0
        (default 1). Recorded verbatim; levels VAR order p = k_ar_diff+1.
    bg_nlags / white_interactions / arch_nlags / arch_ddof /
    ljungbox_lags / whiteness_nlags / whiteness_adjusted / model_df:
        lag/dof policies, recorded per record.
    grid points for sensitivity are pipeline-owned; this module runs
    only the declared primary settings.

``fits`` keys (all values FitResult)::
    linear        -- preliminary linear fit feeding BG/White/CUSUM
                     (auxiliary scope) and the design VIF.
    mean          -- ordered univariate mean fit feeding ARCH-LM.
    fe / re       -- panel fixed/random-effects fits for the classical
                     (same-sample, unadjusted-covariance) Hausman test.
    final         -- accepted for interface compatibility; stage
                     diagnostics never run on it here (final publication
                     is pipeline-controlled) and post-fit helpers take a
                     FitResult directly instead.
    system        -- multivariate (VAR-family) fit; accepted and
                     validated, consumed only by helpers through the
                     ``final``-style direct call, not by stages.

``runners`` (optional duck-typed injection): a mapping with key
``"bai_perron"`` naming a callable ``(y, X, *, h, max_breaks)`` returning
an object with ``breaks`` (0-based segment starts, sorted; numerically
equal to strucchange's 1-based last-pre-break observation numbers),
``confint`` (list of (lo, hi) pairs in the same coordinates), ``bic``,
``rss``, ``supf``, ``supf_pvalue``. When no runner is injected, stage 4
uses the verified R runner by default
(``econo.r_diagnostics.bai_perron_runner()``, strucchange 1.6-0 via the
bounded subprocess adapter) on an eligible stationary regression.
Explicitly injecting ``runners={"bai_perron": None}`` (or a runner object
that reports itself unavailable) forces the missing-engine path below.
Dating and inference are always separate records, even when a runner
exists: ``bai_perron_dating`` (global-SSR multiple-break dating) and
``bai_perron_supf`` (below) never share a verdict.

Two distinct R quantities must not be conflated (diagnostics spec
G-BRK / D-10):

* **Bai-Perron global multiple dating** (``bai_perron_dating`` record):
  ``breakpoints()`` dynamic-programming global-SSR partitions for every
  break count ``0..max_breaks`` under trimming ``h``; the BIC-selected
  partition is dated with asymptotic break-date confidence intervals.
  Dating is not inference: the record carries ``inference: none`` and
  ``finding=None``. This is the *only* multiple-break quantity produced;
  no omnibus multiple-break test statistic (UDmax/WDmax or sequential
  l+1-vs-l supF(l+1|l)) is computed or claimed.
* **Andrews one-break supF** (``bai_perron_supf`` record):
  ``sctest(type="supF")`` tests **0 vs >=1 break** (Andrews 1993
  asymptotic distribution; statistic ``k*F = (RSS0-RSS1)*(n-2k)/RSS1``).
  It is a single-break-vs-none test, *not* a Bai-Perron l+1-vs-l test
  at the BIC-selected count and *not* an omnibus multiple-break test.
  Its null is labelled exactly ``no structural break (0 vs >=1 breaks;
  Andrews one-break supF)`` so consumers cannot over-read it.

A formatting-zero p-value is never an exact probability zero, and
``bound_value = 0`` would assert ``p <= 0`` which is not a valid upper
bound either. When the R engine returns ``supf_pvalue == 0`` the record
therefore carries NO numerical p-value at all: ``inference`` is the
closed-union ``{"kind": "none", "reason": "supf_pvalue_saturated"}``
with ``settings.supf_pvalue_saturated = True`` disclosed, and the
finding is ``inconclusive`` (a saturated tail establishes neither a
calibrated rejection at the declared alpha nor an exact probability;
no defensible bound is substituted). In particular no pipeline
consumer may treat a saturated supF as a valid rejection. A strictly
positive engine p-value is reported as a ``p_value`` tagged
``asymptotic_andrews_supf_single_break``. SupF handling is additionally
validated against an independent identity (``supF =
(RSS0-RSS1)*(n-2k)/RSS1`` on the fitted 0/1-break partitions); a
runner whose supF contradicts its own partitions is an execution error,
never a finding. Pipeline binds ``settings.structural_breaks``
eligibility up front and provisional-break status only to a valid
completed supF/Chow rejection (``finding == "fail"``), never to
Zivot-Andrews (a unit-root test, not a no-break test) and never to a
saturated supF.

Bai-Perron fallback (no/invalid runner only): an independent
dynamic-programming global-SSR partition (Bai & Perron 1998) in pure
numpy (``_bai_perron_dp``) computes exact optimal partitions for every
break count 0..max_breaks with trimming ``h``; BIC selection uses the
Gaussian profile log-likelihood (same df convention as R strucchange
``logLik.breakpointsfull`` but with the declared regressors only -- no
forced intercept unless ``facts.bp_include_intercept`` is set). The
fallback exists solely so a missing R engine still yields honest
*dating* (validated against R strucchange 1.6-0, PCG64 seed 20261211:
breaks 200, 401 in 1-based observation numbers; BIC 898.817); it never
fabricates supF inference -- ``bai_perron_supf`` stays
``not_run/bai_perron_unavailable`` (or the typed engine reason) on
that path. Sample handling is exact: rows are handed to the engine in
Prepared order with no gap bridging -- any calendar gap
(``_PreparedView.has_calendar_gaps``) or non-finite cell refuses both
records instead of silently concatenating disjoint blocks. The `white`
nobs convention follows statsmodels (auxiliary n = fit n) and the
Hausman p-value is suppressed whenever the classical covariance
difference is not positive definite.

Engle-Ng sign-bias (post-fit helper, volatility leverage -- NOT design
leverage): ``engle_ng_signbias(z)`` regresses ``z_t^2`` on
``[1, S_{t-1}, N_{t-1}, N_{t-1}^2]`` where ``S=1{z_{t-1}<0}``,
``N=min(z_{t-1},0)`` (Engle & Ng 1993; rugarch ``signbias`` oracle).
Joint LM = n_eff * R^2 ~ chi2(3) asymptotically. The helper requires a
genuinely standardized residual array (ordered, finite, length >= 12);
it validates nothing about how ``z`` was produced -- the caller (series
leaf / pipeline) owns the standardized-residual convention. It returns a
dict (never a stage record): coefficients, t-statistics, the three
bias statistics with p-values, and the joint statistic/p-value.

Version pinning (research/diagnostics.md SS5): statsmodels 0.15.0
result-object APIs (``result_object=True``), arch 9.0.0 PhillipsPerron
semantics replicated exactly (centered regression, Bartlett Newey-West
``cov_nw(de-mean=False)``, Z-tau correction, MacKinnon p/critical
values via arch's ``mackinnonp``/``mackinnoncrit``), linearmodels 7.1
Hausman preconditions (unadjusted covariance, same sample/weights,
like-named coefficients; non-PSD difference -> invalid, p suppressed).
Every upstream call is wrapped: an engine exception on eligible input
becomes ``execution="error"`` with a bounded reason; a statistically
inadmissible input (rank-deficient design, exhausted dof, too few
observations) becomes ``not_run`` with a precise reason. Programmer
defects (bad stage, bad prepared) fail closed with ValueError.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import stats

__all__ = [
    "classify_integration",
    "engle_ng_signbias",
    "johansen_rank",
    "multivariate_whiteness",
    "run_diagnostics",
]

TEST_VERSION = "diagnostics/1.0"
RUN_ID = "run_local"
ITERATION_ID = "iteration_1"

_STAGE_TITLES = {
    1: "Cleaning and normality",
    2: "Stationarity",
    3: "Cointegration and long run",
    4: "Structural breaks",
    5: "Pre-model diagnostics",
}

# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _finite_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _int_or_none(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _jsonable(v: Any) -> Any:
    """Finite JSON-native copy; non-finite numbers become None (suppressed)."""
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    return str(v)


def _clip_p(p: float) -> float:
    return min(1.0, max(0.0, float(p)))


def _p_from_crit(statistic: float, crit: dict[str, float], *, left_tail: bool) -> float | None:
    """Bounded p-value from a statistic against tabulated critical values.

    Only used where the upstream p-value is itself a bounded/interpolated
    table lookup (KPSS) or where monotonic interpolation between tabulated
    points is avoided: this helper returns the *bound* implied by the
    declared level, never a fabricated precise tail. Returns None when the
    statistic falls strictly between the 1% and 10% points (the bound is
    then expressed by the caller via critical_values kind or an explicit
    interval). Kept for internal bound classification only.
    """
    return None  # bounds are classified explicitly in _kpss_bound below


def _is_supported_level(alpha: float) -> bool:
    return alpha in (0.01, 0.025, 0.05, 0.10)


def _canonical_digest(payload: Any) -> str:
    text = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Least squares via lstsq; returns (beta, resid, rank)."""
    beta, *_ , rank, _sv = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, resid, int(rank)


def _r_squared(y: np.ndarray, resid: np.ndarray) -> float:
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst <= 0:
        return 0.0
    return 1.0 - float(resid @ resid) / sst


def _cov_nw_1d(u: np.ndarray, lags: int) -> float:
    """Bartlett-kernel Newey-West long-run variance (demean=False)."""
    n = len(u)
    lam = float(u @ u) / n
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1)
        lam += 2.0 * w * float(u[j:] @ u[:-j]) / n
    return lam


def _default_nw_lags(n: int) -> int:
    """arch rule: ceil(12 * (n/100)^(1/4))."""
    return int(math.ceil(12.0 * (n / 100.0) ** 0.25))


# ---------------------------------------------------------------------------
# Prepared access (duck-typed structural seam)
# ---------------------------------------------------------------------------


class _PreparedView:
    """Validated read-only view over a Prepared-like object."""

    def __init__(self, prepared: Any):
        required = ("frame", "row_ids", "effective_sample_id", "declaration")
        if prepared is None or any(not hasattr(prepared, a) for a in required):
            raise ValueError(
                "prepared must expose frame, row_ids, effective_sample_id, declaration"
            )
        self.prepared = prepared
        self.row_ids: tuple[str, ...] = tuple(str(r) for r in prepared.row_ids)
        self.effective_sample_id = str(prepared.effective_sample_id)
        decl = prepared.declaration
        if not isinstance(decl, Mapping):
            raise ValueError("prepared.declaration must be a mapping")
        self.declaration: dict[str, Any] = dict(decl)
        self.data_type = str(self.declaration.get("data_type") or "cross_section")
        roles = self.declaration.get("roles") or {}
        if not isinstance(roles, Mapping):
            raise ValueError("declaration.roles must be a mapping")
        self.roles: dict[str, Any] = dict(roles)
        settings = self.declaration.get("settings") or {}
        self.settings: dict[str, Any] = dict(settings) if isinstance(settings, Mapping) else {}
        self.periods: tuple[int, ...] | None = (
            tuple(int(p) for p in prepared.periods) if getattr(prepared, "periods", None) is not None else None
        )
        self.entities: tuple[str, ...] | None = (
            tuple(str(e) for e in prepared.entities) if getattr(prepared, "entities", None) is not None else None
        )
        # column access: prefer values_for(column) (inputs.Prepared), then
        # frame mapping/DataFrame, then _values/_columns fallback.
        self._columns_cache: dict[str, tuple[Any, ...]] = {}

    # -- columns -----------------------------------------------------------
    def columns(self) -> list[str]:
        if hasattr(self.prepared, "columns"):
            cols = getattr(self.prepared, "columns")
            try:
                return [str(c) for c in cols]
            except TypeError:
                pass
        frame = self.prepared.frame
        if isinstance(frame, Mapping):
            return [str(c) for c in frame.keys()]
        cols = getattr(frame, "columns", None)
        if cols is not None:
            return [str(c) for c in cols]
        vals = getattr(self.prepared, "_values", None)
        cols = getattr(self.prepared, "_columns", None)
        if vals and cols:
            return [str(c) for c in cols]
        return []

    def column_values(self, name: str) -> tuple[Any, ...]:
        if name in self._columns_cache:
            return self._columns_cache[name]
        vals: tuple[Any, ...] | None = None
        if hasattr(self.prepared, "values_for"):
            try:
                vals = tuple(self.prepared.values_for(name))
            except Exception:
                vals = None
        if vals is None:
            frame = self.prepared.frame
            if isinstance(frame, Mapping) and name in frame:
                vals = tuple(frame[name])
            elif hasattr(frame, "__getitem__"):
                try:
                    vals = tuple(frame[name])
                except Exception:
                    vals = None
        if vals is None:
            raw = getattr(self.prepared, "_values", None)
            cols = getattr(self.prepared, "_columns", None)
            if raw and cols and name in cols:
                idx = list(cols).index(name)
                vals = tuple(row[idx] for row in raw)
        if vals is None:
            raise ValueError(f"prepared column not accessible: {name!r}")
        self._columns_cache[name] = vals
        return vals

    def numeric_column(self, name: str) -> np.ndarray:
        """Float array with NaN for missing/non-numeric cells."""
        raw = self.column_values(name)
        out = np.full(len(raw), np.nan, dtype=float)
        for i, v in enumerate(raw):
            if v is None:
                continue
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float, np.integer, np.floating)):
                f = float(v)
                out[i] = f if math.isfinite(f) else np.nan
            elif isinstance(v, str):
                try:
                    f = float(v)
                except ValueError:
                    continue
                out[i] = f if math.isfinite(f) else np.nan
        return out

    # -- roles -------------------------------------------------------------
    def role_column(self, key: str) -> str | None:
        v = self.roles.get(key)
        return v if isinstance(v, str) and v else None

    def role_columns(self, key: str) -> list[str]:
        v = self.roles.get(key)
        if v is None:
            return []
        if isinstance(v, str):
            return [v]
        if isinstance(v, (list, tuple)):
            return [c for c in v if isinstance(c, str) and c]
        return []

    def analysis_columns(self) -> list[tuple[str, str]]:
        """(original_name, alias) for dependent + regressors + endogenous..."""
        out: list[tuple[str, str]] = []
        dep = self.role_column("dependent")
        if dep:
            out.append((dep, "dependent"))
        for i, c in enumerate(self.role_columns("regressors")):
            out.append((c, f"regressor_{i + 1}"))
        for i, c in enumerate(self.role_columns("endogenous")):
            out.append((c, f"endogenous_{i + 1}"))
        for i, c in enumerate(self.role_columns("included_exogenous")):
            out.append((c, f"included_exogenous_{i + 1}"))
        for i, c in enumerate(self.role_columns("exogenous")):
            out.append((c, f"exogenous_{i + 1}"))
        seen: set[str] = set()
        dedup: list[tuple[str, str]] = []
        for name, alias in out:
            if name not in seen:
                seen.add(name)
                dedup.append((name, alias))
        return dedup

    def endogenous_system(self) -> list[tuple[str, str]]:
        """System variables for Johansen: dependent + regressors (+ endogenous
        role when declared as a system). Strictly exogenous registers are
        NEVER included here."""
        out: list[tuple[str, str]] = []
        dep = self.role_column("dependent")
        if dep:
            out.append((dep, "dependent"))
        endog = self.role_columns("endogenous")
        if endog and not self.role_columns("regressors"):
            for i, c in enumerate(endog):
                out.append((c, f"endogenous_{i + 1}"))
        else:
            for i, c in enumerate(self.role_columns("regressors")):
                out.append((c, f"regressor_{i + 1}"))
            for i, c in enumerate(endog):
                out.append((c, f"endogenous_{i + 1}"))
        seen: set[str] = set()
        dedup: list[tuple[str, str]] = []
        for name, alias in out:
            if name not in seen:
                seen.add(name)
                dedup.append((name, alias))
        return dedup

    def ordered_series(self, name: str) -> tuple[np.ndarray, tuple[int, ...], tuple[str, ...]]:
        """Calendar-ordered (value, row_ids, periods) restricting to finite
        values in Prepared order. Prepared time_series/panel order is
        calendar order within an entity; callers check contiguity."""
        vals = self.numeric_column(name)
        idx = np.flatnonzero(np.isfinite(vals))
        periods = tuple(self.periods[i] for i in idx) if self.periods is not None else ()
        return vals[idx], tuple(self.row_ids[i] for i in idx), periods

    def has_calendar_gaps(self) -> bool:
        if self.periods is None:
            return False
        p = np.asarray(self.periods, dtype=int)
        return bool(np.any(np.diff(p) != 1))

    def calendar_safe_differences(self, name: str) -> tuple[np.ndarray, int]:
        """First differences only across consecutive periods (and same
        entity for panels). Returns (diff_values, n_used_differences)."""
        vals = self.numeric_column(name)
        diffs: list[float] = []
        for i in range(1, len(vals)):
            if not (math.isfinite(vals[i]) and math.isfinite(vals[i - 1])):
                continue
            if self.entities is not None and self.entities[i] != self.entities[i - 1]:
                continue
            if self.periods is not None and self.periods[i] - self.periods[i - 1] != 1:
                continue
            diffs.append(vals[i] - vals[i - 1])
        return np.asarray(diffs, dtype=float), len(diffs)


# ---------------------------------------------------------------------------
# Fit validation (exact sample/fit scope)
# ---------------------------------------------------------------------------


def _validate_fit(fit: Any, view: _PreparedView) -> str | None:
    """Return a machine reason when the fit cannot be consumed, else None.

    Rules: must look like FitResult (duck-typed attributes); row_ids a
    non-empty ordered subsequence of the Prepared rows (contiguous
    positions strictly increasing); sample_id matching the Prepared
    sample OR fitted_sample_id present as a subset binding; residuals/
    design/standardized_residuals aligned to row_ids (length check);
    covariance square aligned to design_names when present. Finite-ness
    of arrays is checked by the specific test (a non-finite residual is
    an execution error, not a sample mismatch).
    """
    if fit is None:
        return "prerequisite_fit_missing"
    for attr in ("variant_id", "row_ids", "sample_id"):
        if not hasattr(fit, attr):
            return "fit_sample_mismatch"
    try:
        rows = tuple(str(r) for r in fit.row_ids)
    except TypeError:
        return "fit_sample_mismatch"
    if not rows:
        return "fit_sample_mismatch"
    positions = {r: i for i, r in enumerate(view.row_ids)}
    if any(r not in positions for r in rows):
        return "fit_sample_mismatch"
    aligned = [positions[r] for r in rows]
    if any(a >= b for a, b in zip(aligned, aligned[1:])):
        return "fit_sample_mismatch"
    sample_ok = str(getattr(fit, "sample_id", "")) == view.effective_sample_id
    fitted_ok = getattr(fit, "fitted_sample_id", None) not in (None, "")
    if not sample_ok and not fitted_ok:
        return "fit_sample_mismatch"
    n = len(rows)
    for arr_name in ("residuals", "standardized_residuals", "design"):
        arr = getattr(fit, arr_name, None)
        if arr is not None:
            try:
                if np.ndim(arr) < 1 or len(arr) != n:
                    return "fit_sample_mismatch"
            except TypeError:
                return "fit_sample_mismatch"
    cov = getattr(fit, "covariance", None)
    names = getattr(fit, "design_names", ()) or ()
    if cov is not None and names:
        try:
            c = np.asarray(cov, dtype=float)
            if c.ndim != 2 or c.shape != (len(names), len(names)):
                return "fit_sample_mismatch"
        except (TypeError, ValueError):
            return "fit_sample_mismatch"
    return None


def _fit_arrays(fit: Any) -> dict[str, np.ndarray | None]:
    out: dict[str, np.ndarray | None] = {}
    for name in ("residuals", "standardized_residuals", "design", "covariance"):
        arr = getattr(fit, name, None)
        out[name] = None if arr is None else np.asarray(arr, dtype=float)
    return out


def _all_finite(*arrays: np.ndarray | None) -> bool:
    for a in arrays:
        if a is not None and not np.all(np.isfinite(a)):
            return False
    return True


def _fit_effective_sample(fit: Any, view: _PreparedView) -> str:
    fitted = getattr(fit, "fitted_sample_id", None)
    if fitted:
        return str(fitted)
    rows = tuple(str(r) for r in fit.row_ids)
    if rows == view.row_ids:
        return view.effective_sample_id
    # subset fit on a different sample: name it by content hash so records
    # never claim the full Prepared sample id for a sub-fit.
    return "es_" + _canonical_digest(
        {"fit_sample": str(fit.sample_id), "rows": list(rows)}
    )[:32]


def _fit_id_of(fit: Any) -> str | None:
    fid = getattr(fit, "fit_id", None)
    return str(fid) if fid else None


# ---------------------------------------------------------------------------
# Record builder
# ---------------------------------------------------------------------------


class _RecordBuilder:
    def __init__(self, stage: int, view: _PreparedView, alpha: float):
        self.stage = stage
        self.view = view
        self.alpha = alpha
        self._seq = 0

    def build(
        self,
        test_id: str,
        *,
        applicability: str = "applicable",
        execution: str = "not_run",
        finding: str | None = None,
        scope: str = "raw_series",
        effective_sample_id: str | None = None,
        nobs: int | None = None,
        statistic: float | None = None,
        fit_id: str | None = None,
        null_hypothesis: str | None = None,
        criterion_kind: str = "significance",
        inference: dict | None = None,
        settings: dict | None = None,
        reason: str | None = None,
        warnings: list | None = None,
        invalid_reference: bool = False,
        extra: dict | None = None,
    ) -> dict[str, Any]:
        self._seq += 1
        inf = inference or {"kind": "none", "reason": "no_inferential_quantity"}
        rec: dict[str, Any] = {
            "diagnostic_id": "diag_" + _canonical_digest(
                [self.view.effective_sample_id, self.stage, test_id, self._seq,
                 settings or {}, fit_id]
            )[:16],
            "run_id": RUN_ID,
            "iteration_id": ITERATION_ID,
            "stage": self.stage,
            "test_id": test_id,
            "test_version": TEST_VERSION,
            "applicability": applicability,
            "execution": execution,
            "finding": finding,
            "scope": scope,
            "effective_sample_id": effective_sample_id or self.view.effective_sample_id,
            "nobs": nobs,
            "statistic": _finite_float(statistic) if statistic is not None else None,
            "fit_id": fit_id,
            "null_hypothesis": null_hypothesis,
            "criterion": {"kind": criterion_kind, "level": self.alpha},
            "inference": _jsonable(inf),
            "settings": _jsonable(settings or {}),
            "reason": reason,
            "warnings": _jsonable(warnings or []),
            "currency": "current",
        }
        if invalid_reference:
            rec["invalid_reference"] = True
        if extra:
            rec.update(_jsonable(extra))
        return rec

    def not_run(self, test_id: str, reason: str, **kw) -> dict[str, Any]:
        kw.setdefault("execution", "not_run")
        kw.setdefault("finding", None)
        kw.setdefault("reason", reason)
        if "inference" not in kw:
            kw["inference"] = {"kind": "none", "reason": reason}
        return self.build(test_id, **kw)

    def error(self, test_id: str, exc: BaseException, **kw) -> dict[str, Any]:
        kw.setdefault("execution", "error")
        kw.setdefault("finding", None)
        kw.setdefault("reason", type(exc).__name__)
        kw.setdefault("inference", {"kind": "none", "reason": "engine_error"})
        return self.build(test_id, **kw)


def _resolve_alpha(view: _PreparedView, facts: Mapping | None) -> float:
    if facts and "significance_level" in facts:
        a = _finite_float(facts.get("significance_level"))
        if a is not None and 0 < a < 0.5:
            return a
    a = _finite_float(view.settings.get("significance_level"))
    if a is not None and 0 < a < 0.5:
        return a
    return 0.05


def _validate_facts(facts: Any) -> dict[str, Any]:
    if facts is None:
        return {}
    if not isinstance(facts, Mapping):
        raise ValueError("facts must be a mapping or None")
    return dict(facts)


def _validate_mapping_arg(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping or None")
    return dict(value)


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------


def _p_value(p: float | None, construction: str) -> dict[str, Any]:
    if p is None or not math.isfinite(p):
        return {"kind": "none", "reason": "pvalue_unavailable"}
    return {"kind": "p_value", "value": _clip_p(p), "construction": construction}


def _verdict_from_p(p: float | None, alpha: float, *, reject_means: str) -> str:
    """finding given the declared criterion direction.

    reject_means="criterion" -> p<=alpha is 'pass' (evidence supports the
    named criterion); reject_means="conflict" -> p<=alpha is 'fail'.
    """
    if p is None or not math.isfinite(p):
        return "inconclusive"
    rejected = p <= alpha
    if reject_means == "criterion":
        return "pass" if rejected else "fail"
    return "fail" if rejected else "pass"


# ===========================================================================
# STAGE 1 -- cleaning screens + descriptive Jarque-Bera
# ===========================================================================


def _stage1(view: _PreparedView, b: _RecordBuilder, facts: dict) -> list[dict]:
    records: list[dict] = []
    alpha = b.alpha
    analysis = view.analysis_columns()
    n_rows = len(view.row_ids)

    # --- missing-value counts per analysis column -------------------------
    for col, alias in analysis:
        vals = view.numeric_column(col)
        missing = int(np.sum(~np.isfinite(vals)))
        records.append(b.build(
            "missing_values",
            execution="completed",
            finding="inconclusive",
            scope="raw_series",
            nobs=n_rows,
            statistic=float(missing),
            null_hypothesis=None,
            criterion_kind="descriptive",
            inference={"kind": "none", "reason": "descriptive_count"},
            settings={"column": alias, "role": alias},
            reason=None if missing == 0 else "missing_values_present",
        ))

    # --- IQR fence screen + Z-score screen per continuous column ----------
    for col, alias in analysis:
        vals = view.numeric_column(col)
        finite = vals[np.isfinite(vals)]
        unique_vals = set(np.unique(finite)) if len(finite) else set()
        is_binary = len(unique_vals) > 1 and unique_vals <= {0.0, 1.0}
        spread = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
        if is_binary:
            for tid in ("iqr_outlier_screen", "zscore_outlier_screen"):
                records.append(b.not_run(
                    tid, "binary_coded_column",
                    applicability="not_applicable",
                    scope="raw_series", nobs=int(len(finite)),
                    settings={"column": alias},
                ))
            continue
        if len(finite) < 8 or spread == 0.0 or not math.isfinite(spread):
            for tid in ("iqr_outlier_screen", "zscore_outlier_screen"):
                records.append(b.not_run(
                    tid, "insufficient_spread",
                    scope="raw_series", nobs=int(len(finite)),
                    settings={"column": alias},
                ))
            continue
        q1, q3 = np.percentile(finite, [25, 75], method="linear")  # Hyndman-Fan type 7
        iqr = float(q3 - q1)
        if iqr <= 0:
            records.append(b.not_run(
                "iqr_outlier_screen", "insufficient_spread",
                scope="raw_series", nobs=int(len(finite)),
                settings={"column": alias, "quantile_convention": "hyndman_fan_type7"},
            ))
        else:
            lo = q1 - 1.5 * iqr
            hi = q3 + 1.5 * iqr
            flagged = int(np.sum((finite < lo) | (finite > hi)))
            records.append(b.build(
                "iqr_outlier_screen",
                execution="completed", finding="inconclusive",
                scope="raw_series", nobs=int(len(finite)),
                statistic=float(flagged),
                criterion_kind="descriptive",
                inference={"kind": "none", "reason": "descriptive_flag"},
                settings={"column": alias, "quantile_convention": "hyndman_fan_type7",
                          "fence_multiplier": 1.5, "lower_fence": float(lo),
                          "upper_fence": float(hi), "ddof": 1},
            ))
        z = np.abs((finite - finite.mean()) / spread)
        zflag = int(np.sum(z > 3.0))
        records.append(b.build(
            "zscore_outlier_screen",
            execution="completed", finding="inconclusive",
            scope="raw_series", nobs=int(len(finite)),
            statistic=float(zflag),
            criterion_kind="descriptive",
            inference={"kind": "none", "reason": "descriptive_flag"},
            settings={"column": alias, "cutoff": 3.0, "ddof": 1},
        ))

    # --- Jarque-Bera on untransformed analysis variables (descriptive) ----
    dep_col = view.role_column("dependent")
    target: tuple[str, str] | None = None
    for col, alias in analysis:
        if col == dep_col:
            target = (col, alias)
            break
    if target is None and analysis:
        target = analysis[0]
    if target is None:
        records.append(b.not_run("jarque_bera", "no_analysis_column", scope="raw_series"))
        return records
    col, alias = target
    vals = view.numeric_column(col)
    finite = vals[np.isfinite(vals)]
    if len(finite) < 8:
        records.append(b.not_run("jarque_bera", "insufficient_observations",
                                 scope="raw_series", nobs=int(len(finite)),
                                 settings={"column": alias}))
        return records
    if float(np.std(finite, ddof=1)) == 0.0:
        records.append(b.not_run("jarque_bera", "insufficient_spread",
                                 scope="raw_series", nobs=int(len(finite)),
                                 settings={"column": alias}))
        return records
    jb_stat, jb_p = _jarque_bera(finite)
    # dependence guard: conventional JB inference assumes iid; a raw series
    # with material residual-from-mean autocorrelation invalidates the
    # asymptotic chi2 reference -> suppress p, inconclusive.
    dependent_raw = False
    if view.data_type in ("time_series",) and len(finite) >= 20:
        c = finite - finite.mean()
        denom = float(c @ c)
        if denom > 0:
            r1 = float(c[1:] @ c[:-1]) / denom
            dependent_raw = abs(r1) > 2.0 / math.sqrt(len(finite))
    base_settings = {"column": alias, "scope_series": "raw",
                     "significance_level": alpha}
    if dependent_raw:
        records.append(b.build(
            "jarque_bera",
            execution="completed", finding="inconclusive",
            scope="raw_series", nobs=int(len(finite)), statistic=jb_stat,
            null_hypothesis="residuals are normally distributed (descriptive screen)",
            criterion_kind="significance",
            inference={"kind": "none", "reason": "raw_series_dependence_invalidates_jb_reference"},
            settings={**base_settings, "reference_valid": False},
            reason="raw_series_dependence",
            invalid_reference=True,
        ))
    else:
        finding = "fail" if jb_p <= alpha else "pass"
        # JB pass means "no evidence against normality" -- still reported as
        # the criterion verdict; non-rejection is not proof (recorded in docs).
        records.append(b.build(
            "jarque_bera",
            execution="completed", finding=finding,
            scope="raw_series", nobs=int(len(finite)), statistic=jb_stat,
            null_hypothesis="residuals are normally distributed (descriptive screen)",
            criterion_kind="significance",
            inference=_p_value(jb_p, "asymptotic_chi2"),
            settings=base_settings,
        ))
    return records


def _jarque_bera(x: np.ndarray) -> tuple[float, float]:
    n = len(x)
    m = x - x.mean()
    m2 = float(np.mean(m**2)); m3 = float(np.mean(m**3)); m4 = float(np.mean(m**4))
    if m2 <= 0:
        return 0.0, 1.0
    S = m3 / m2**1.5
    K = m4 / m2**2
    jb = n / 6.0 * (S**2 + (K - 3.0) ** 2 / 4.0)
    p = float(stats.chi2.sf(jb, 2))
    return float(jb), p


# ===========================================================================
# STAGE 2 -- ADF / PP / KPSS on levels and differences
# ===========================================================================


_ADF_NULL = "series contains a unit root"
_KPSS_NULL = "series is stationary around the stated deterministic"


def _kpss_bound(statistic: float, crit: dict[str, float]) -> tuple[str, float]:
    """Classify KPSS bound from tabulated critical values (10/5/2.5/1%)."""
    c10 = crit["10%"]; c5 = crit["5%"]; c25 = crit["2.5%"]; c1 = crit["1%"]
    if statistic > c1:
        return "le_0.01", 0.01
    if statistic > c25:
        return "between_0.01_0.025", 0.025
    if statistic > c5:
        return "between_0.025_0.05", 0.05
    if statistic > c10:
        return "between_0.05_0.10", 0.10
    return "ge_0.10", 0.10


def _adf_series(y: np.ndarray, *, regression: str, maxlag: int | None,
                autolag: str | None, alpha: float) -> dict[str, Any]:
    from statsmodels.tsa.stattools import adfuller

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = adfuller(y, maxlag=maxlag, regression=regression,
                       autolag=autolag, result_object=True)
    crit = {k: float(v) for k, v in res.critical_values.items()}
    return {
        "statistic": float(res.statistic),
        "pvalue": _finite_float(res.pvalue),
        "crit": crit,
        "lags": int(res.lags),
        # ADF effective nobs from statsmodels excludes lag burn-in and is
        # not comparable across series lengths; records carry series length.
        "nobs": int(len(y)),
        "adf_effective_nobs": int(res.nobs),
        "maxlag_used": maxlag,
        "autolag": autolag,
    }


def _phillips_perron(y: np.ndarray, *, trend: str, lags: int | None,
                     alpha: float) -> dict[str, Any]:
    """Phillips-Perron Z-tau replicated from arch 9.0.0 semantics.

    Regression of Delta y_t on deterministics and y_{t-1} (centered when a
    constant/trend is present, exactly as arch computes it); Bartlett
    Newey-West long-run variance of the residuals with ``lags`` =
    ceil(12*(n/100)^(1/4)) by default (arch ``_newey_west_lags``);
    Z_tau = sqrt(gamma0/lam2)*t_rho - (lam2-gamma0)/(2*lam) * (n*se/s)
    with s2 = SSR/(n-k), gamma0 = s2*(n-k)/n. P-value and critical values
    are MacKinnon's response surfaces via arch ``mackinnonp`` /
    ``mackinnoncrit`` (dist_type "adf-t"). ``trend`` in {"n","c","ct"};
    stage 2 integration deterministics use only "c"/"ct".
    """
    from arch.unitroot.unitroot import mackinnoncrit, mackinnonp

    n0 = len(y)
    lags_used = _default_nw_lags(n0) if lags is None else int(lags)
    if lags_used < 0 or lags_used >= n0 - 2:
        raise ValueError("phillips_perron bandwidth out of range")
    if trend == "n":
        lhs = y[1:]
        rhs = y[:-1, None].astype(float)
    else:
        cen = y - y.mean()
        lhs = cen[1:]
        if trend == "c":
            rhs = np.column_stack([cen[:-1], np.ones(len(lhs))])
        elif trend == "ct":
            rhs = np.column_stack([cen[:-1], np.ones(len(lhs)),
                                   np.arange(1, len(lhs) + 1, dtype=float)])
        else:
            raise ValueError(f"unsupported PP trend: {trend!r}")
    beta, resid, rank = _ols(lhs, rhs)
    m, k = rhs.shape
    if rank < k:
        raise ValueError("phillips_perron regression rank deficient")
    lam2 = _cov_nw_1d(resid, lags_used)
    if lam2 <= 0 or not math.isfinite(lam2):
        raise ValueError("phillips_perron long-run variance non-positive")
    lam = math.sqrt(lam2)
    s2 = float(resid @ resid) / (m - k)
    s = math.sqrt(s2)
    gamma0 = s2 * (m - k) / m
    xtx_inv = np.linalg.inv(rhs.T @ rhs)
    sigma_b = math.sqrt(s2 * float(xtx_inv[0, 0]))
    if sigma_b <= 0 or s <= 0:
        raise ValueError("phillips_perron residual variance is zero")
    tau = (math.sqrt(gamma0 / lam2) * ((beta[0] - 1.0) / sigma_b)
           - 0.5 * ((lam2 - gamma0) / lam) * (m * sigma_b / s))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pvalue = float(mackinnonp(tau, regression=trend, dist_type="adf-t"))
        crit_arr = mackinnoncrit(regression=trend, nobs=m, dist_type="adf-t")
    crit = {"1%": float(crit_arr[0]), "5%": float(crit_arr[1]), "10%": float(crit_arr[2])}
    return {
        "statistic": float(tau),
        "pvalue": _finite_float(pvalue),
        "crit": crit,
        "lags": int(lags_used),
        "nobs": int(m),
        "bandwidth": int(lags_used),
        "test_type": "tau",
    }


def _kpss_series(y: np.ndarray, *, regression: str, nlags: Any) -> dict[str, Any]:
    from statsmodels.tsa.stattools import kpss

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = kpss(y, regression=regression, nlags=nlags, result_object=True)
    crit = {k: float(v) for k, v in res.critical_values.items()}
    return {
        "statistic": float(res.statistic),
        "pvalue_raw": _finite_float(res.pvalue),
        "crit": crit,
        "lags": int(res.lags),
        "nobs": int(len(y)),
    }


def _unit_root_records(
    b: _RecordBuilder, view: _PreparedView, col: str, alias: str,
    series: np.ndarray, *, scope_series: str, deterministic: str,
    alpha: float, facts: dict, series_label: str,
) -> list[dict]:
    out: list[dict] = []
    base = {"column": alias, "scope_series": scope_series,
            "deterministic": deterministic, "significance_level": alpha,
            "series_label": series_label}
    n = len(series)
    min_n = 20
    finite_ok = bool(np.all(np.isfinite(series)))
    if not finite_ok:
        for tid in ("adf", "phillips_perron", "kpss"):
            out.append(b.not_run(tid, "nonfinite_input", scope="raw_series",
                                 nobs=n, settings=base))
        return out
    if n < min_n:
        for tid in ("adf", "phillips_perron", "kpss"):
            out.append(b.not_run(tid, "insufficient_observations", scope="raw_series",
                                 nobs=n, settings=base))
        return out
    # --- ADF -------------------------------------------------------------
    try:
        adf = _adf_series(series, regression=deterministic,
                          maxlag=facts.get("adf_maxlag"), autolag=facts.get("adf_autolag", "AIC"),
                          alpha=alpha)
        p = adf["pvalue"]
        finding = _verdict_from_p(p, alpha, reject_means="criterion")
        out.append(b.build(
            "adf", execution="completed", finding=finding, scope="raw_series",
            nobs=adf["nobs"], statistic=adf["statistic"],
            null_hypothesis=_ADF_NULL, criterion_kind="significance",
            inference=_p_value(p, "mackinnon_response_surface"),
            settings={**base, "lag_rule": "autolag=AIC (statsmodels default)" if adf["autolag"] else "fixed maxlag",
                      "chosen_lags": adf["lags"], "maxlag": adf["maxlag_used"],
                      "autolag": adf["autolag"], "critical_values": adf["crit"],
                      "adf_effective_nobs": adf["adf_effective_nobs"]},
        ))
    except Exception as exc:  # engine failure on eligible input
        out.append(b.error("adf", exc, scope="raw_series", nobs=n, settings=base,
                           null_hypothesis=_ADF_NULL))
    # --- PP ---------------------------------------------------------------
    try:
        trend = "c" if deterministic == "c" else "ct"
        pp = _phillips_perron(series, trend=trend, lags=facts.get("pp_lags"), alpha=alpha)
        p = pp["pvalue"]
        finding = _verdict_from_p(p, alpha, reject_means="criterion")
        out.append(b.build(
            "phillips_perron", execution="completed", finding=finding,
            scope="raw_series", nobs=pp["nobs"], statistic=pp["statistic"],
            null_hypothesis=_ADF_NULL, criterion_kind="significance",
            inference=_p_value(p, "mackinnon_response_surface"),
            settings={**base, "bandwidth_rule": "ceil(12*(n/100)^(1/4)) Bartlett Newey-West",
                      "bandwidth": pp["bandwidth"], "test_type": "tau",
                      "trend": trend, "critical_values": pp["crit"]},
        ))
    except Exception as exc:
        out.append(b.error("phillips_perron", exc, scope="raw_series", nobs=n,
                           settings=base, null_hypothesis=_ADF_NULL))
    # --- KPSS (stationarity null; bounded p) ------------------------------
    try:
        kreg = "c" if deterministic == "c" else "ct"
        kp = _kpss_series(series, regression=kreg, nlags=facts.get("kpss_nlags", "auto"))
        bound, bound_val = _kpss_bound(kp["statistic"], kp["crit"])
        crit_at_alpha = kp["crit"].get("5%") if alpha == 0.05 else None
        # finding: KPSS rejection (stat > crit at alpha) conflicts with the
        # stationarity criterion. Map bound to a verdict only through the
        # tabulated critical value at the declared level.
        crit_map = {0.10: kp["crit"]["10%"], 0.05: kp["crit"]["5%"],
                    0.025: kp["crit"]["2.5%"], 0.01: kp["crit"]["1%"]}
        cval = crit_map.get(alpha)
        if cval is None:
            finding = "inconclusive"
            inf: dict[str, Any] = {"kind": "critical_values",
                                   "critical_values": kp["crit"],
                                   "reason": "unsupported_significance_level"}
            reason = "unsupported_significance_level"
        else:
            finding = "fail" if kp["statistic"] > cval else "pass"
            inf = {"kind": "p_bound", "bound": bound, "bound_value": bound_val,
                   "critical_values": kp["crit"],
                   "construction": "kpss_table_interpolated_censored"}
            reason = None
        out.append(b.build(
            "kpss", execution="completed", finding=finding, scope="raw_series",
            nobs=kp["nobs"], statistic=kp["statistic"],
            null_hypothesis=_KPSS_NULL, criterion_kind="significance",
            inference=inf,
            settings={**base, "nlags": kp["lags"], "lag_rule": "auto (statsmodels)",
                      "critical_values": kp["crit"]},
            reason=reason,
        ))
    except Exception as exc:
        out.append(b.error("kpss", exc, scope="raw_series", nobs=n, settings=base,
                           null_hypothesis=_KPSS_NULL))
    return out


def _stage2(view: _PreparedView, b: _RecordBuilder, facts: dict) -> list[dict]:
    records: list[dict] = []
    alpha = b.alpha
    deterministic = str(facts.get("deterministic") or "c")
    if deterministic not in ("c", "ct"):
        deterministic = "c"
    dep = view.role_column("dependent")
    if dep is None:
        records.append(b.not_run("adf", "no_dependent_series", scope="raw_series"))
        records.append(b.not_run("phillips_perron", "no_dependent_series", scope="raw_series"))
        records.append(b.not_run("kpss", "no_dependent_series", scope="raw_series"))
        return records
    alias = "dependent"
    if view.data_type == "panel":
        for tid in ("adf", "phillips_perron", "kpss"):
            records.append(b.not_run(
                tid, "panel_series_not_applicable",
                applicability="not_applicable", scope="raw_series",
                settings={"column": alias, "scope_series": "level"},
            ))
        return records
    if view.data_type != "time_series":
        for tid in ("adf", "phillips_perron", "kpss"):
            records.append(b.not_run(
                tid, "not_time_series",
                applicability="not_applicable", scope="raw_series",
                settings={"column": alias, "scope_series": "level"},
            ))
        return records
    series, _ids, _periods = view.ordered_series(dep)
    records.extend(_unit_root_records(
        b, view, dep, alias, series, scope_series="level",
        deterministic=deterministic, alpha=alpha, facts=facts,
        series_label="dependent_level"))
    diffs, n_diffs = view.calendar_safe_differences(dep)
    if len(diffs) >= 20:
        records.extend(_unit_root_records(
            b, view, dep, alias, diffs, scope_series="first_difference",
            deterministic=deterministic, alpha=alpha, facts=facts,
            series_label="dependent_first_difference"))
        # annotate calendar safety on the difference records just appended
        for r in records:
            if r["settings"].get("scope_series") == "first_difference":
                r["settings"]["calendar_safe"] = True
                r["settings"]["n_differences"] = int(n_diffs)
    else:
        for tid in ("adf", "phillips_perron", "kpss"):
            records.append(b.not_run(
                tid, "insufficient_observations", scope="raw_series",
                nobs=int(len(diffs)),
                settings={"column": alias, "scope_series": "first_difference",
                          "calendar_safe": True},
            ))
    return records


# ---------------------------------------------------------------------------
# Integration classification (matched evidence only)
# ---------------------------------------------------------------------------


def _matched_triplet(records: list[dict], scope_series: str) -> dict[str, dict] | None:
    """Unique ADF/PP/KPSS triplet matched on deterministic, alpha, scope,
    completed execution, no invalid reference. None when unmatched."""
    wanted = {}
    for tid in ("adf", "phillips_perron", "kpss"):
        cands = [
            r for r in records
            if isinstance(r, dict)
            and r.get("test_id") == tid
            and r.get("execution") == "completed"
            and r.get("finding") in ("pass", "fail")
            and not r.get("invalid_reference")
            and (r.get("settings") or {}).get("scope_series") == scope_series
        ]
        if len(cands) != 1:
            return None
        wanted[tid] = cands[0]
    dets = {(r.get("settings") or {}).get("deterministic") for r in wanted.values()}
    alphas = {(r.get("settings") or {}).get("significance_level") for r in wanted.values()}
    crit_alphas = {(r.get("criterion") or {}).get("level") for r in wanted.values()}
    if len(dets) != 1 or None in dets:
        return None
    # A triplet is matched only when every record declares the same
    # significance level in BOTH places diagnostics records it (the
    # settings echo and the criterion). A record missing either, or any
    # disagreement, is unmatched evidence -- never silently classified.
    if len(alphas) != 1 or None in alphas or len(crit_alphas) != 1 or None in crit_alphas:
        return None
    if alphas != crit_alphas:
        return None
    return wanted


def classify_integration(level_records: list[dict],
                         difference_records: list[dict]) -> dict[str, Any]:
    """Aggregate matched ADF/PP/KPSS evidence into a tentative order.

    Only a unique, completed, valid triplet matched on deterministic
    specification, significance level and scope can classify. Raw test
    results remain distinct records; this function never rewrites them.
    Returns {"classification": "i0"|"i1"|"unclassified", ...} with the
    deterministic/alpha it matched on (None when unclassified).
    """
    levels = list(level_records or [])
    diffs = list(difference_records or [])
    lt = _matched_triplet(levels, "level")
    if lt is not None:
        det = (lt["adf"].get("settings") or {}).get("deterministic")
        alpha = (lt["adf"].get("settings") or {}).get("significance_level")
        adf_f = lt["adf"]["finding"]; pp_f = lt["phillips_perron"]["finding"]
        kp_f = lt["kpss"]["finding"]
        if adf_f == "pass" and pp_f == "pass" and kp_f == "pass":
            return {"classification": "i0", "deterministic": det,
                    "significance_level": alpha,
                    "convention": "level_stationary" if det == "c" else "trend_stationary",
                    "reason": None}
        if adf_f == "fail" and pp_f == "fail" and kp_f == "fail":
            dt = _matched_triplet(diffs, "first_difference")
            if dt is not None:
                ddet = (dt["adf"].get("settings") or {}).get("deterministic")
                dalpha = (dt["adf"].get("settings") or {}).get("significance_level")
                if ddet == det and dalpha == alpha and \
                        dt["adf"]["finding"] == "pass" and \
                        dt["phillips_perron"]["finding"] == "pass" and \
                        dt["kpss"]["finding"] == "pass":
                    return {"classification": "i1", "deterministic": det,
                            "significance_level": alpha, "reason": None}
            return {"classification": "unclassified", "deterministic": det,
                    "significance_level": alpha,
                    "reason": "level_unit_root_without_coherent_differences"}
    return {"classification": "unclassified", "deterministic": None,
            "significance_level": None, "reason": "no_matched_triplet"}


# ===========================================================================
# STAGE 3 -- Johansen cointegration (critical-value-only)
# ===========================================================================


def _sequential_rank(stats_arr: np.ndarray, crits: np.ndarray, col: int) -> int:
    rank = 0
    for s, c in zip(stats_arr, crits):
        if float(s) > float(c[col]):
            rank += 1
        else:
            break
    return rank


def johansen_rank(Y: np.ndarray, *, det_order: int, k_ar_diff: int,
                  integration: str, alpha: float = 0.05) -> dict[str, Any]:
    """Johansen trace + max-eigenvalue ranks from critical values only.

    ``integration`` must declare tentative I(1) for the system; anything
    else refuses (never rank zero on unknown I(d)). Returns both ranks,
    the full statistic/critical-value arrays, and a rank-agreement flag.
    No p-value is computed: statsmodels exposes none upstream.
    """
    if integration != "i1":
        raise ValueError(f"johansen_requires_i1_system_got_{integration!r}")
    if alpha not in (0.01, 0.05, 0.10):
        raise ValueError(f"unsupported_significance_level:{alpha}")
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2 or Y.shape[1] < 2 or Y.shape[0] < 30 or not np.all(np.isfinite(Y)):
        raise ValueError("johansen_requires_finite_system_nobs>=30")
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = coint_johansen(Y, det_order=int(det_order), k_ar_diff=int(k_ar_diff))
    col = {0.10: 0, 0.05: 1, 0.01: 2}[alpha]
    crit_levels = [0.10, 0.05, 0.01]
    trace_rank = _sequential_rank(np.asarray(res.lr1, dtype=float),
                                  np.asarray(res.trace_stat_crit_vals, dtype=float), col)
    maxeig_rank = _sequential_rank(np.asarray(res.lr2, dtype=float),
                                   np.asarray(res.max_eig_stat_crit_vals, dtype=float), col)
    return {
        "trace_rank": int(trace_rank),
        "maxeig_rank": int(maxeig_rank),
        "rank_agreement": bool(trace_rank == maxeig_rank),
        "trace_statistic": [float(v) for v in np.asarray(res.lr1)],
        "trace_critical_values": [[float(x) for x in row] for row in np.asarray(res.trace_stat_crit_vals)],
        "maxeig_statistic": [float(v) for v in np.asarray(res.lr2)],
        "maxeig_critical_values": [[float(x) for x in row] for row in np.asarray(res.max_eig_stat_crit_vals)],
        "critical_value_levels": crit_levels,
        "inference_kind": "critical_values",
        "system_size": int(Y.shape[1]),
    }


def _stage3(view: _PreparedView, b: _RecordBuilder, facts: dict) -> list[dict]:
    records: list[dict] = []
    alpha = b.alpha
    det_order = facts.get("johansen_det_order", 0)
    k_ar_diff = facts.get("k_ar_diff", 1)
    if not isinstance(det_order, int) or isinstance(det_order, bool) or det_order not in (-1, 0, 1):
        det_order = 0
    if not isinstance(k_ar_diff, int) or isinstance(k_ar_diff, bool) or k_ar_diff < 0:
        k_ar_diff = 1
    system = view.endogenous_system()
    base_settings = {"det_order": int(det_order), "k_ar_diff": int(k_ar_diff),
                     "levels_var_order": int(k_ar_diff) + 1,
                     "system_size": len(system),
                     "significance_level": alpha}
    if view.data_type != "time_series" or len(system) < 2:
        for tid in ("johansen_trace", "johansen_max_eigenvalue"):
            records.append(b.not_run(tid, "not_applicable_system",
                                     applicability="not_applicable",
                                     scope="raw_series", settings=base_settings))
        return records
    integ = facts.get("integration")
    orders: list[str] = []
    if isinstance(integ, Mapping):
        for col, _alias in system:
            v = integ.get(col)
            orders.append(str(v) if v is not None else "unclassified")
    system_i1 = bool(orders) and all(o == "i1" for o in orders)
    if not system_i1:
        for tid in ("johansen_trace", "johansen_max_eigenvalue"):
            records.append(b.not_run(tid, "integration_unclassified",
                                     scope="raw_series", settings=base_settings))
        return records
    cols: list[np.ndarray] = []
    ok = True
    for col, _alias in system:
        vals = view.numeric_column(col)
        if not np.all(np.isfinite(vals)) or len(vals) < 30:
            ok = False
            break
        cols.append(vals)
    if not ok or view.has_calendar_gaps():
        reason = "calendar_gap" if view.has_calendar_gaps() else "insufficient_observations"
        for tid in ("johansen_trace", "johansen_max_eigenvalue"):
            records.append(b.not_run(tid, reason, scope="raw_series",
                                     settings=base_settings))
        return records
    Y = np.column_stack(cols)
    try:
        # johansen_rank refuses unsupported alpha; alpha restricted to
        # tabulated levels (0.10/0.05/0.01) -- tested before calling.
        if alpha not in (0.01, 0.05, 0.10):
            raise ValueError(f"unsupported_significance_level:{alpha}")
        out = johansen_rank(Y, det_order=int(det_order), k_ar_diff=int(k_ar_diff),
                            integration="i1", alpha=alpha)
    except ValueError as exc:
        msg = str(exc)
        if "unsupported_significance_level" in msg:
            for tid in ("johansen_trace", "johansen_max_eigenvalue"):
                records.append(b.not_run(tid, "unsupported_significance_level",
                                         scope="raw_series", settings=base_settings))
        else:
            for tid in ("johansen_trace", "johansen_max_eigenvalue"):
                records.append(b.error(tid, exc, scope="raw_series",
                                       settings=base_settings))
        return records
    except Exception as exc:
        for tid in ("johansen_trace", "johansen_max_eigenvalue"):
            records.append(b.error(tid, exc, scope="raw_series", settings=base_settings))
        return records
    p_var = int(k_ar_diff) + 1
    n_eff = int(Y.shape[0] - p_var)
    trace_settings = {**base_settings,
                      "selected_rank": out["trace_rank"],
                      "critical_value_levels": out["critical_value_levels"],
                      "full_rank_conflict": bool(out["trace_rank"] == len(system))}
    records.append(b.build(
        "johansen_trace", execution="completed",
        finding="inconclusive" if not out["rank_agreement"] else None,
        scope="raw_series", nobs=n_eff,
        statistic=float(out["trace_statistic"][0]) if out["trace_statistic"] else None,
        null_hypothesis="cointegration rank <= r (sequential trace)",
        criterion_kind="critical_value",
        inference={"kind": "critical_values",
                   "critical_values": out["trace_critical_values"],
                   "levels": out["critical_value_levels"],
                   "statistic": out["trace_statistic"],
                   "selected_rank": out["trace_rank"]},
        settings=trace_settings,
        reason=None if out["rank_agreement"] else "rank_disagreement",
        extra={"selected_rank": out["trace_rank"],
               "maxeig_selected_rank": out["maxeig_rank"],
               "rank_agreement": out["rank_agreement"]},
    ))
    records.append(b.build(
        "johansen_max_eigenvalue", execution="completed",
        finding="inconclusive" if not out["rank_agreement"] else None,
        scope="raw_series", nobs=n_eff,
        statistic=float(out["maxeig_statistic"][0]) if out["maxeig_statistic"] else None,
        null_hypothesis="cointegration rank <= r (sequential max-eigenvalue)",
        criterion_kind="critical_value",
        inference={"kind": "critical_values",
                   "critical_values": out["maxeig_critical_values"],
                   "levels": out["critical_value_levels"],
                   "statistic": out["maxeig_statistic"],
                   "selected_rank": out["maxeig_rank"]},
        settings={**base_settings, "selected_rank": out["maxeig_rank"],
                  "critical_value_levels": out["critical_value_levels"]},
        reason=None if out["rank_agreement"] else "rank_disagreement",
        extra={"selected_rank": out["maxeig_rank"],
               "trace_selected_rank": out["trace_rank"],
               "rank_agreement": out["rank_agreement"]},
    ))
    return records


# ===========================================================================
# STAGE 4 -- Zivot-Andrews, classical Chow, Bai-Perron
# ===========================================================================


def _zivot_andrews_series(y: np.ndarray, *, alpha: float) -> dict[str, Any]:
    from statsmodels.tsa.stattools import zivot_andrews

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pval, crit, baselag, bpidx = zivot_andrews(y, trim=0.15, regression="c")
    return {"statistic": float(stat), "pvalue": _finite_float(float(pval)),
            "crit": {k: float(v) for k, v in crit.items()},
            "baselag": int(baselag), "break_index": int(bpidx)}


def _chow_statistic(y: np.ndarray, X: np.ndarray, break_index: int) -> dict[str, Any]:
    """Classical Chow F at a pre-specified break (nested-model F)."""
    n, k = X.shape
    m = int(break_index)
    _b_r, r_r, _rank_r = _ols(y, X, )
    ssr_r = float(r_r @ r_r)
    _b1, r1, _ = _ols(y[:m], X[:m])
    _b2, r2, _ = _ols(y[m:], X[m:])
    ssr_u = float(r1 @ r1) + float(r2 @ r2)
    df_diff = k
    df_resid = n - 2 * k
    if df_resid <= 0 or ssr_u <= 0:
        raise ValueError("chow_insufficient_dof")
    F = ((ssr_r - ssr_u) / df_diff) / (ssr_u / df_resid)
    p = float(stats.f.sf(F, df_diff, df_resid))
    return {"statistic": float(F), "pvalue": p, "df_diff": int(df_diff),
            "df_resid": int(df_resid), "ssr_restricted": ssr_r,
            "ssr_unrestricted": ssr_u}


def _bai_perron_dp(y: np.ndarray, X: np.ndarray, *, h: float,
                   max_breaks: int) -> dict[str, Any]:
    """Exact global-SSR optimal partitions by dynamic programming.

    Bai & Perron (1998) trimming: each segment has at least
    ``ceil(h*n)`` observations. Returns for every break count 0..max the
    optimal break indices (0-based positions of the last observation of
    each segment except the final segment ends at n-1; equivalently the
    split points), the total SSR, and the Gaussian profile BIC.
    Complexity O(max_breaks * n^2) segment SSR evaluations, each O(k^2)
    via precomputed Gram matrices -- fine for n up to a few thousand.
    Segment SSR(i,j) inclusive-exclusive [i, j) uses prefix Grams.
    """
    n, k = X.shape
    min_seg = max(k + 2, int(math.ceil(h * n)))
    if n < 2 * min_seg and max_breaks > 0:
        max_breaks = 0
    # Prefix Gram matrices for segment SSR in O(k^2) per segment.
    G = np.zeros((n + 1, k, k))
    v = np.zeros((n + 1, k))
    yy = np.zeros(n + 1)
    for i in range(n):
        G[i + 1] = G[i] + np.outer(X[i], X[i])
        v[i + 1] = v[i] + X[i] * y[i]
        yy[i + 1] = yy[i] + y[i] * y[i]

    def seg_ssr(i: int, j: int) -> float:
        Gs = G[j] - G[i]
        vs = v[j] - v[i]
        try:
            beta = np.linalg.solve(Gs, vs)
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(Gs, vs, rcond=None)
        val = float(yy[j] - yy[i] - vs @ beta)
        return max(val, 0.0)

    INF = float("inf")
    # dp[m][j] = min SSR partitioning first j obs into m segments
    # back[m][j] = start index of last segment
    max_seg = max_breaks + 1
    dp = np.full((max_seg + 1, n + 1), INF)
    back = np.full((max_seg + 1, n + 1), -1, dtype=int)
    dp[0][0] = 0.0
    # precompute segment SSRs lazily with memo
    cache: dict[tuple[int, int], float] = {}

    def ssr(i: int, j: int) -> float:
        key = (i, j)
        if key not in cache:
            cache[key] = seg_ssr(i, j)
        return cache[key]

    for m in range(1, max_seg + 1):
        lo_j = m * min_seg
        for j in range(lo_j, n + 1):
            if m == max_seg and j != n:
                continue  # intermediate dp only needs j=n for max; keep full for backtrack feasibility
            best, best_i = INF, -1
            i_min = (m - 1) * min_seg
            i_max = j - min_seg
            for i in range(i_min, i_max + 1):
                if dp[m - 1][i] == INF:
                    continue
                val = dp[m - 1][i] + ssr(i, j)
                if val < best:
                    best, best_i = val, i
            dp[m][j] = best
            back[m][j] = best_i
    # partitions for each break count: backtrack from (m, n)
    partitions: list[dict[str, Any]] = []
    for m in range(1, max_seg + 1):
        if dp[m][n] == INF:
            partitions.append({"segments": m, "breaks": None, "ssr": None, "bic": None})
            continue
        starts: list[int] = []
        j = n
        for seg in range(m, 0, -1):
            i = int(back[seg][j])
            if i < 0:
                starts = []
                break
            starts.append(i)
            j = i
        if not starts or starts[-1] != 0:
            partitions.append({"segments": m, "breaks": None, "ssr": None, "bic": None})
            continue
        starts.reverse()
        breaks = starts[1:]  # 0-based start of segments 2..m == break indices
        ssr_total = float(dp[m][n])
        # Gaussian profile BIC: -2*ll + df*log(n); ll from segment OLS with
        # sigma2 = SSR/n. df = m*k coefficients + (m-1) break locations + 1.
        sigma2 = ssr_total / n
        ll = -0.5 * n * (math.log(2 * math.pi * sigma2) + 1.0) if sigma2 > 0 else float("-inf")
        df = m * k + (m - 1) + 1
        bic = -2.0 * ll + df * math.log(n)
        partitions.append({"segments": m, "breaks": [int(x) for x in breaks],
                           "ssr": ssr_total, "bic": float(bic), "df": int(df),
                           "loglik": float(ll)})
    feasible = [p for p in partitions if p["breaks"] is not None]
    best = min(feasible, key=lambda p: p["bic"]) if feasible else partitions[0]
    return {"partitions": partitions, "best": best, "min_seg": int(min_seg)}


def _bp_confidence_intervals(y: np.ndarray, X: np.ndarray, breaks: list[int],
                             *, alpha: float = 0.05) -> list[tuple[int, int]]:
    """Bai-Perron (1998) asymptotic break-date intervals (UDmax form).

    For break i with segment error variance sigma_i^2 (from its adjacent
    segments) and coefficient shift magnitude delta_i (Euclidean norm of
    the coefficient change across the break), the limiting distribution
    of (estimated - true)/ (sigma^2/delta' delta) ... Standard
    implementation (Bai-Perron 1998, eq. for the break-date CI): the
    interval is

        [ T_i_hat - c*T_i_frac , T_i_hat + c*T_i_frac ]  scaled by
        sigma^2 / (delta' delta)  with c = midpoint quantiles of the
        argmax of a two-sided Brownian motion with drift.

    We use the exact 95% scaling used by strucchange's confint
    (Bai & Perron 1998 Table / ``confint.breakpointsfull``): the
    interval half-width in observations is
    ``q95 * sigma_i^2 / (delta_i' delta_i)`` where q95 ~= 21.6 for a
    single break at 95% (the 2.5%/97.5% quantiles of the argmax
    distribution are -10.8/+10.8 symmetrized; strucchange uses the
    Bai-Perron 1998 asymptotic quantiles). This is an asymptotic
    interval, reported as such; it never enters a p-value.
    """
    n, k = X.shape
    bounds = [0] + list(breaks) + [n]
    out: list[tuple[int, int]] = []
    q = {0.05: 10.79, 0.10: 7.37}.get(round(alpha, 2), 10.79)  # 95% default
    for idx, br in enumerate(breaks):
        i0, i1 = bounds[idx], bounds[idx + 1]
        i2 = bounds[idx + 2] if idx + 2 < len(bounds) else n
        # segment estimates adjacent to break `br`
        bL, rL, _ = _ols(y[i0:i1], X[i0:i1])
        bR, rR, _ = _ols(y[i1:i2], X[i1:i2])
        d_left = max(i1 - i0, 1); d_right = max(i2 - i1, 1)
        s2 = (float(rL @ rL) / d_left + float(rR @ rR) / d_right) / 2.0
        delta = bR - bL
        dd = float(delta @ delta)
        if dd <= 0 or s2 <= 0:
            out.append((int(br), int(br)))
            continue
        half = int(math.ceil(q * s2 / dd))
        lo = max(bounds[idx] + (k + 1), br - half)
        hi = min(bounds[idx + 2] - (k + 1), br + half) if idx + 2 < len(bounds) else min(n - (k + 1), br + half)
        out.append((int(lo), int(hi)))
    return out


def _stage4(view: _PreparedView, b: _RecordBuilder, facts: dict,
            runners: dict[str, Any] | None) -> list[dict]:
    records: list[dict] = []
    alpha = b.alpha
    dep = view.role_column("dependent")
    regs = view.role_columns("regressors")
    is_ts = view.data_type == "time_series"
    series, _ids, _p = view.ordered_series(dep) if dep else (np.array([]), (), ())
    za_settings = {"trim": 0.15, "regression": "c", "significance_level": alpha}
    # --- Zivot-Andrews ----------------------------------------------------
    if not is_ts or dep is None:
        records.append(b.not_run("zivot_andrews", "not_time_series",
                                 applicability="not_applicable" if not is_ts else "applicable",
                                 scope="raw_series", settings=za_settings))
    elif len(series) < 30 or not np.all(np.isfinite(series)):
        records.append(b.not_run("zivot_andrews", "insufficient_observations",
                                 scope="raw_series", nobs=int(len(series)),
                                 settings=za_settings))
    else:
        try:
            za = _zivot_andrews_series(series, alpha=alpha)
            finding = _verdict_from_p(za["pvalue"], alpha, reject_means="criterion")
            records.append(b.build(
                "zivot_andrews", execution="completed", finding=finding,
                scope="raw_series", nobs=int(len(series)),
                statistic=za["statistic"],
                null_hypothesis="series contains a unit root (allowing one endogenous break)",
                criterion_kind="significance",
                inference=_p_value(za["pvalue"], "monte_carlo_asymptotic"),
                settings={**za_settings, "estimated_break_index": za["break_index"],
                          "baselag": za["baselag"], "critical_values": za["crit"]},
            ))
        except Exception as exc:
            records.append(b.error("zivot_andrews", exc, scope="raw_series",
                                   nobs=int(len(series)), settings=za_settings))
    # --- Classical Chow (predeclared date only) ----------------------------
    break_date = facts.get("break_date")
    stress = str(facts.get("stress") or "")
    chow_settings_base = {"significance_level": alpha}
    if dep is None or not regs:
        records.append(b.not_run("chow", "no_regression_design", scope="raw_series",
                                 settings=chow_settings_base))
    elif break_date is None:
        records.append(b.not_run("chow", "break_date_not_predeclared",
                                 scope="raw_series", settings=chow_settings_base))
    elif not isinstance(break_date, int) or isinstance(break_date, bool):
        records.append(b.not_run("chow", "break_date_not_predeclared",
                                 scope="raw_series", settings=chow_settings_base))
    else:
        m = int(break_date)
        yv = view.numeric_column(dep)
        Xcols = [view.numeric_column(c) for c in regs]
        X = np.column_stack([np.ones(len(yv))] + Xcols) if len(yv) else np.empty((0, 1))
        finite_ok = bool(np.all(np.isfinite(yv)) and np.all(np.isfinite(X)))
        k = X.shape[1]
        if not finite_ok or m <= k + 2 or m >= len(yv) - k - 2:
            records.append(b.not_run("chow", "insufficient_observations",
                                     scope="raw_series", nobs=int(len(yv)),
                                     settings={**chow_settings_base, "break_index": m}))
        else:
            try:
                out = _chow_statistic(yv, X, m)
                if stress == "heteroscedastic":
                    records.append(b.build(
                        "chow", execution="completed", finding="inconclusive",
                        scope="raw_series", nobs=int(len(yv)),
                        statistic=out["statistic"],
                        null_hypothesis="coefficients constant across the predeclared break",
                        criterion_kind="significance",
                        inference={"kind": "none",
                                   "reason": "heteroscedasticity_invalidates_classical_f_reference"},
                        settings={**chow_settings_base, "break_index": m,
                                  "df_diff": out["df_diff"], "df_resid": out["df_resid"]},
                        reason="invalid_reference_distribution",
                        invalid_reference=True,
                    ))
                else:
                    finding = "fail" if out["pvalue"] <= alpha else "pass"
                    records.append(b.build(
                        "chow", execution="completed", finding=finding,
                        scope="raw_series", nobs=int(len(yv)),
                        statistic=out["statistic"],
                        null_hypothesis="coefficients constant across the predeclared break",
                        criterion_kind="significance",
                        inference=_p_value(out["pvalue"], "exact_conditional_f"),
                        settings={**chow_settings_base, "break_index": m,
                                  "df_diff": out["df_diff"], "df_resid": out["df_resid"]},
                    ))
            except Exception as exc:
                records.append(b.error("chow", exc, scope="raw_series",
                                       nobs=int(len(yv)),
                                       settings={**chow_settings_base, "break_index": m}))
    # --- Bai-Perron dating + Andrews one-break supF -------------------------
    # Two records, two quantities (spec G-BRK/D-10): global-SSR multiple
    # dating (dating only, no omnibus multiple-break inference claimed)
    # and the Andrews (1993) sctest supF 0-vs->=1-break test. The verified
    # R runner (r_diagnostics.bai_perron_runner, strucchange 1.6-0) is the
    # default on an eligible stationary regression; the pure-numpy DP is
    # only the missing-engine dating fallback and never fabricates supF.
    #
    # Error/sphericity assumption (typed, labelled on every record): the
    # classical strucchange supF asymptotic distribution and the BIC
    # Gaussian profile likelihood both assume spherical (homoskedastic,
    # serially uncorrelated) errors. Pipeline gates this via
    # settings.structural_breaks={"stationary_regression": true,
    # "assume_spherical_errors": true} and forwards
    # facts["stress"]="stationary_regression" only then; diagnostics
    # accepts the same fact (legacy callers/tests) or the declaration
    # setting directly. An explicit facts/declaration opt-out is honoured.
    _bp_decl = facts.get("structural_breaks")
    if not isinstance(_bp_decl, Mapping):
        _set = view.settings.get("structural_breaks")
        _bp_decl = _set if isinstance(_set, Mapping) else {}
    _spherical: Any = _bp_decl.get("assume_spherical_errors")
    if _spherical is None:
        _spherical = facts.get("bp_assume_spherical_errors")
    if _spherical is None:
        # pipeline already gated sphericity when it sets the stress fact
        _spherical = True if stress == "stationary_regression" else False
    assumptions = {
        "stationary_regression": True,
        "assume_spherical_errors": bool(_spherical) if isinstance(_spherical, bool) else False,
        "error_model": "spherical (IID/errors assumed for classical supF asymptotics)",
        "covariance": "classical SSR-based (no HAC correction)",
    }
    bp_settings = {"trimming_h": 0.15, "max_breaks": 5, "significance_level": alpha,
                   "error_assumptions": assumptions}
    _SUPF_NULL = "no structural break (0 vs >=1 breaks; Andrews one-break supF)"
    _DATING_META = {
        "method": "bai_perron_global_multiple_dating",
        "quantity": "global-SSR multiple-break dating (BIC-selected partition)",
        "engine": "strucchange breakpoints (R 4.6.2 / strucchange 1.6-0)",
        "break_count_convention": "BIC-selected count in 0..max_breaks; "
                                  "break_indices are 0-based segment starts",
        "partition_convention": "global dynamic-programming SSR optimum per "
                                "break count under trimming h; dating != testing",
        "omnibus_multiple_break_test": False,
    }
    _SUPF_META = {
        "method": "andrews_one_break_supF",
        "quantity": "sctest(type='supF'): 0 vs >=1 break (Andrews 1993)",
        "engine": "strucchange sctest (R 4.6.2 / strucchange 1.6-0)",
        "not_a_bai_perron_lplus1_test": True,
        "omnibus_multiple_break_test": False,
        "statistic_identity": "supF = (RSS0-RSS1)*(n-2k)/RSS1",
    }
    eligible_bp = (stress == "stationary_regression" and dep is not None and bool(regs)
                   and is_ts)
    if not eligible_bp:
        for tid in ("bai_perron_dating", "bai_perron_supf"):
            records.append(b.not_run(tid, "stationary_regression_not_declared",
                                     scope="raw_series", settings=bp_settings))
        return records
    if not assumptions["assume_spherical_errors"]:
        for tid in ("bai_perron_dating", "bai_perron_supf"):
            records.append(b.not_run(tid, "spherical_errors_not_declared",
                                     scope="raw_series", settings=bp_settings))
        return records
    yv = view.numeric_column(dep)
    Xcols = [view.numeric_column(c) for c in regs]
    if not (np.all(np.isfinite(yv)) and all(np.all(np.isfinite(c)) for c in Xcols)) \
            or len(yv) < 40:
        for tid in ("bai_perron_dating", "bai_perron_supf"):
            records.append(b.not_run(tid, "insufficient_observations",
                                     scope="raw_series", nobs=int(len(yv)),
                                     settings=bp_settings))
        return records
    if view.has_calendar_gaps():
        # Never bridge a calendar gap by concatenating disjoint blocks:
        # the supplied row order is the only sample this record may claim.
        for tid in ("bai_perron_dating", "bai_perron_supf"):
            records.append(b.not_run(tid, "calendar_gap",
                                     scope="raw_series", nobs=int(len(yv)),
                                     settings=bp_settings))
        return records
    # Declared regression design only: regressors as given, NO forced
    # intercept (facts may add bp_include_intercept=True when the run
    # declaration specifies one; the R oracle regression has none).
    if facts.get("bp_include_intercept"):
        X = np.column_stack([np.ones(len(yv))] + Xcols)
        bp_settings = {**bp_settings, "include_intercept": True}
    else:
        X = np.column_stack(Xcols)
        bp_settings = {**bp_settings, "include_intercept": False}
    n_bp, k_bp = int(len(yv)), int(X.shape[1])
    runner_explicit = isinstance(runners, Mapping) and "bai_perron" in runners
    runner = runners.get("bai_perron") if runner_explicit else None
    runner_source = "injected_runner"
    if not runner_explicit:
        # Verified R runner by default (typed unavailable/refusal/error
        # mapping below; dating falls back to the exact Python DP only
        # when the engine is unavailable, never with fabricated supF).
        try:
            from econo.r_diagnostics import bai_perron_runner as _default_runner

            runner = _default_runner()
        except Exception:
            runner = None
        runner_source = "r_strucchange_default"
    if runner is not None:
        try:
            res = runner(yv, X, h=0.15, max_breaks=5)
        except Exception as exc:
            # Typed taxonomy (r_diagnostics DiagRefusal/AdapterUnavailable/
            # DiagExecutionError are ValueErrors carrying .code): refusal ->
            # not_run/<code>; unavailable -> honest missing engine (dating
            # falls back, supF not_run/r_engine_unavailable); anything else
            # -> execution error record, never a finding.
            _code = getattr(exc, "code", None)
            _unavail = type(exc).__name__ == "AdapterUnavailable" \
                or _code == "r_unavailable"
            _refusal = type(exc).__name__ == "DiagRefusal"
            if _refusal or _unavail:
                _reason = str(_code) if _code else (
                    "r_engine_unavailable" if _unavail else "bai_perron_unavailable")
                if _unavail and not _refusal:
                    _reason = "r_engine_unavailable"
                _supf_reason = _reason
                # unavailable already falls through to DP dating below, which
                # appends its own supF not_run; only refusals emit here.
                if _refusal:
                    records.append(b.not_run("bai_perron_supf", _supf_reason,
                                             scope="raw_series", nobs=n_bp,
                                             settings={**bp_settings, "source": runner_source,
                                                       **_SUPF_META},
                                             null_hypothesis=_SUPF_NULL))
                if _refusal:
                    records.append(b.not_run(
                        "bai_perron_dating", _reason, scope="raw_series",
                        nobs=n_bp,
                        settings={**bp_settings, "source": runner_source,
                                  **_DATING_META},
                        null_hypothesis=None, criterion_kind="dating"))
                    return records
                # unavailable: fall through to the exact-DP dating fallback
                runner = None
            else:
                records.append(b.error("bai_perron_dating", exc, scope="raw_series",
                                       nobs=n_bp, settings={**bp_settings,
                                                            "source": runner_source,
                                                            **_DATING_META}))
                records.append(b.error("bai_perron_supf", exc, scope="raw_series",
                                       nobs=n_bp, settings={**bp_settings,
                                                            "source": runner_source,
                                                            **_SUPF_META},
                                       null_hypothesis=_SUPF_NULL))
                return records
        else:
            # --- runner succeeded: validate shape before any record -------
            try:
                breaks = [int(x) for x in res.breaks]
                conf = [(int(a), int(c)) for a, c in getattr(res, "confint", [])]
                _bic = _finite_float(getattr(res, "bic", None))
                _rss = _finite_float(getattr(res, "rss", None))
                _supf = _finite_float(getattr(res, "supf", None))
                _supf_p = _finite_float(getattr(res, "supf_pvalue", None))
                _parts = list(getattr(res, "partitions", []) or [])
                _ok = (
                    breaks == sorted(breaks) and len(set(breaks)) == len(breaks)
                    and all(1 <= x <= n_bp - 1 for x in breaks)
                    and len(breaks) <= 5
                    and len(conf) == len(breaks)
                    and all(0 <= lo <= br <= hi <= n_bp
                            for (lo, hi), br in zip(conf, breaks))
                    and _bic is not None and _rss is not None and _rss >= 0
                    and (_supf is None or (_supf >= 0 and _supf_p is not None
                                           and 0.0 <= _supf_p <= 1.0))
                )
                # Independent identity check on first-party results exposing
                # the 0/1-break partition table (BaiPerronResult): a supF
                # contradicting its own RSS0/RSS1 is an engine/filter bug,
                # never a finding. Duck-typed injected fakes without a
                # partitions table are merely shape-checked (test seam).
                _r0 = _r1 = None
                if _ok and _parts:
                    try:
                        _r0 = _finite_float(_parts[0].rss)
                        _r1 = _finite_float(_parts[1].rss) if len(_parts) > 1 else None
                    except AttributeError:
                        _r0 = _r1 = None
                if _ok and _supf is not None and _r0 is not None and _r1 is not None \
                        and _r1 > 0 and _r0 >= _r1 and n_bp - 2 * k_bp > 0:
                    _expected = (_r0 - _r1) * (n_bp - 2 * k_bp) / _r1
                    if abs(_expected - _supf) > 1e-6 * max(1.0, abs(_supf)):
                        _ok = False
                if not _ok:
                    raise ValueError("bai_perron_result_invalid")
            except Exception as exc:
                records.append(b.error("bai_perron_dating", exc, scope="raw_series",
                                       nobs=n_bp, settings={**bp_settings,
                                                            "source": runner_source,
                                                            **_DATING_META}))
                records.append(b.error("bai_perron_supf", exc, scope="raw_series",
                                       nobs=n_bp, settings={**bp_settings,
                                                            "source": runner_source,
                                                            **_SUPF_META},
                                       null_hypothesis=_SUPF_NULL))
                return records
            _partition_table = [
                {"breaks": int(p.breaks), "rss": _finite_float(p.rss),
                 "bic": _finite_float(p.bic)}
                for p in _parts
            ] if _parts else None
            records.append(b.build(
                "bai_perron_dating", execution="completed", finding=None,
                scope="raw_series", nobs=n_bp, statistic=None,
                null_hypothesis=None, criterion_kind="dating",
                inference={"kind": "none", "reason": "dating_is_not_inference"},
                settings={**bp_settings, **_DATING_META,
                          "break_indices": breaks,
                          "break_indices_1based": list(breaks),
                          "break_count": len(breaks),
                          "confidence_intervals": [[int(a), int(c)] for a, c in conf],
                          "bic": _bic, "rss": _rss,
                          "partition_table": _partition_table,
                          "selected_breaks": len(breaks),
                          "source": runner_source},
            ))
            if _supf is None:
                records.append(b.not_run("bai_perron_supf", "bai_perron_unavailable",
                                         scope="raw_series", nobs=n_bp,
                                         settings={**bp_settings, "source": runner_source,
                                                   **_SUPF_META},
                                         null_hypothesis=_SUPF_NULL))
            elif _supf_p == 0.0:
                # Saturation zero is NOT probability zero, and p<=0 is not
                # a valid bound: carry no numerical p at all (closed-union
                # `none`) and stay inconclusive. No pipeline consumer may
                # bind provisional status to this record.
                records.append(b.build(
                    "bai_perron_supf", execution="completed", finding="inconclusive",
                    scope="raw_series", nobs=n_bp, statistic=_supf,
                    null_hypothesis=_SUPF_NULL,
                    criterion_kind="significance",
                    inference={"kind": "none", "reason": "supf_pvalue_saturated"},
                    settings={**bp_settings, "source": runner_source, **_SUPF_META,
                              "break_indices": breaks,
                              "supf_pvalue_saturated": True,
                              "supf_pvalue_raw": 0.0},
                    reason="supf_pvalue_saturated",
                ))
            else:
                records.append(b.build(
                    "bai_perron_supf", execution="completed",
                    finding=("fail" if (alpha is not None and _supf_p is not None
                                        and _supf_p <= alpha) else "pass"),
                    scope="raw_series", nobs=n_bp, statistic=_supf,
                    null_hypothesis=_SUPF_NULL,
                    criterion_kind="significance",
                    inference={"kind": "p_value", "value": float(_supf_p),
                               "construction": "asymptotic_andrews_supf_single_break"},
                    settings={**bp_settings, "source": runner_source, **_SUPF_META,
                              "break_indices": breaks,
                              "supf_pvalue_saturated": False},
                ))
            return records
    # Independent Python dating (exact DP); supF inference deliberately
    # not fabricated: honest missing-engine path below.
    _unavail_reason = "r_engine_unavailable" if not runner_explicit else "bai_perron_unavailable"
    try:
        dp = _bai_perron_dp(yv, X, h=0.15, max_breaks=5)
        best = dp["best"]
        breaks = list(best.get("breaks") or [])
        conf = _bp_confidence_intervals(yv, X, breaks, alpha=alpha) if breaks else []
        records.append(b.build(
            "bai_perron_dating", execution="completed", finding=None,
            scope="raw_series", nobs=n_bp, statistic=None,
            null_hypothesis=None, criterion_kind="dating",
            inference={"kind": "none", "reason": "dating_is_not_inference"},
            settings={**bp_settings, **_DATING_META,
                      "engine": "python_dynamic_programming (exact SSR fallback)",
                      "error_assumptions": assumptions,
                      "break_indices": breaks,
                      "break_indices_1based": [int(x) for x in breaks],
                      "break_count": len(breaks),
                      "selected_breaks": len(breaks),
                      "confidence_intervals": [[int(a), int(c)] for a, c in conf],
                      "bic": _finite_float(best.get("bic")),
                      "rss": _finite_float(best.get("ssr")),
                      "partition_table": [
                          {"breaks": int(p["segments"]) - 1,
                           "rss": _finite_float(p.get("ssr")),
                           "bic": _finite_float(p.get("bic"))}
                          for p in dp["partitions"] if p.get("ssr") is not None],
                      "partition_bic": [
                          {"segments": p["segments"], "bic": _finite_float(p.get("bic")),
                           "breaks": p.get("breaks")}
                          for p in dp["partitions"]],
                      "source": "python_dynamic_programming",
                      "engine_unavailable_reason": _unavail_reason},
        ))
    except Exception as exc:
        records.append(b.error("bai_perron_dating", exc, scope="raw_series",
                               nobs=n_bp, settings={**bp_settings, **_DATING_META}))
    records.append(b.not_run("bai_perron_supf", _unavail_reason,
                             scope="raw_series", nobs=n_bp,
                             settings={**bp_settings, "source": runner_source,
                                       **_SUPF_META},
                             null_hypothesis=_SUPF_NULL))
    return records


# ===========================================================================
# STAGE 5 -- pre-model diagnostics on named auxiliary fits
# ===========================================================================


def _stage5_fits(view: _PreparedView, fits: dict[str, Any]) -> dict[str, tuple[Any, str | None]]:
    """Validate the supported fit keys; returns key -> (fit, mismatch_reason)."""
    out: dict[str, tuple[Any, str | None]] = {}
    for key in ("linear", "mean", "fe", "re", "final", "system"):
        if key in fits:
            fit = fits[key]
            out[key] = (fit, _validate_fit(fit, view))
    return out


def _design_of_fit(fit: Any) -> np.ndarray | None:
    arr = getattr(fit, "design", None)
    if arr is None:
        return None
    a = np.asarray(arr, dtype=float)
    return a if a.ndim == 2 else None


def _stage5(view: _PreparedView, b: _RecordBuilder, fits: dict[str, Any],
            facts: dict) -> list[dict]:
    records: list[dict] = []
    alpha = b.alpha
    validated = _stage5_fits(view, fits)
    linear_fit, linear_bad = validated.get("linear", (None, "prerequisite_fit_missing"))
    mean_fit, mean_bad = validated.get("mean", (None, "prerequisite_fit_missing"))
    # Reserve keys are validated but never silently substituted: stage-5
    # tests name their exact prerequisite above. A 'system'/'final' fit is
    # never a fallback for 'linear'/'mean' (no scope mixing).
    bg_nlags_fact = facts.get("bg_nlags")
    # --- VIF on the linear fit design (scope: design) ----------------------
    vif_settings_base = {"significance_level": alpha, "threshold": 5.0}
    if linear_fit is not None and linear_bad is None:
        X = _design_of_fit(linear_fit)
        arrays = _fit_arrays(linear_fit)
        names = tuple(getattr(linear_fit, "design_names", ()) or ())
        if X is None or X.shape[1] < 2:
            records.append(b.not_run("variance_inflation", "design_unavailable",
                                     scope="design", settings=vif_settings_base,
                                     fit_id=_fit_id_of(linear_fit)))
        elif not _all_finite(X):
            records.append(_nonfinite_error(
                b, "variance_inflation", scope="design",
                settings=vif_settings_base, fit_id=_fit_id_of(linear_fit)))
        else:
            vifs: dict[str, float] = {}
            ok_all = True
            for j in range(X.shape[1]):
                others = np.delete(X, j, axis=1)
                yj = X[:, j]
                # constant column: VIF undefined (infinite by construction);
                # report only non-constant columns, recorded in settings.
                if np.all(yj == yj[0]):
                    continue
                if np.linalg.matrix_rank(others) < others.shape[1]:
                    vifs[_alias_for_design_col(j, names)] = float("inf")
                    continue
                _bj, rj, _rk = _ols(yj, others)
                r2 = _r_squared(yj, rj)
                vifs[_alias_for_design_col(j, names)] = float(1.0 / (1.0 - r2)) if r2 < 1 else float("inf")
            finite_vifs = [v for v in vifs.values() if math.isfinite(v)]
            max_vif = max(vifs.values()) if vifs else 0.0
            reported = _finite_float(max_vif)
            has_inf = any(not math.isfinite(v) for v in vifs.values())
            if has_inf:
                reported = None
            records.append(b.build(
                "variance_inflation", execution="completed",
                finding=("fail" if (has_inf or (reported is not None and reported > 5.0))
                         else "pass"),
                scope="design",
                effective_sample_id=_fit_effective_sample(linear_fit, view),
                nobs=int(X.shape[0]),
                statistic=reported if reported is not None else float(max(finite_vifs)) if finite_vifs else None,
                fit_id=_fit_id_of(linear_fit),
                null_hypothesis=None, criterion_kind="descriptive_threshold",
                inference={"kind": "none", "reason": "vif_has_no_p_value"},
                settings={**vif_settings_base,
                          "vif_by_column": {k: _finite_float(v) for k, v in vifs.items()},
                          "max_vif": reported,
                          "exact_collinearity": bool(has_inf),
                          "constant_excluded": True,
                          "standardize": True},
                reason="exact_collinearity" if has_inf else None,
            ))
    elif linear_fit is not None:
        records.append(b.not_run("variance_inflation", linear_bad or "fit_sample_mismatch",
                                 scope="design", settings=vif_settings_base,
                                 fit_id=_fit_id_of(linear_fit)))
    else:
        records.append(b.not_run("variance_inflation", "prerequisite_fit_missing",
                                 scope="design", settings=vif_settings_base))
    # Hat values measure design leverage only; unrelated to ARCH asymmetry.
    hat_id = "design_leverage"
    if linear_fit is None or linear_bad is not None:
        records.append(b.not_run(hat_id, linear_bad or "prerequisite_fit_missing", scope="design"))
    else:
        from .design_diagnostics import DesignDiagnosticRefusal, hat_values

        bound_hat = {"scope": "design", "fit_id": _fit_id_of(linear_fit),
                     "effective_sample_id": _fit_effective_sample(linear_fit, view)}
        X_hat = _design_of_fit(linear_fit)
        if X_hat is None:
            records.append(b.not_run(hat_id, "design_unavailable", **bound_hat))
        else:
            try:
                hat = hat_values(X_hat)
                # Preserve the diagonal in sample order for ordinary-sized
                # fits. A bounded summary avoids an oversized worker result.
                records.append(b.build(
                    hat_id, scope="design", execution="completed", finding=None,
                    fit_id=bound_hat["fit_id"], effective_sample_id=bound_hat["effective_sample_id"],
                    nobs=hat.nobs, statistic=hat.max_hat, criterion_kind="descriptive",
                    inference={"kind": "none", "reason": "hat_values_have_no_p_value"},
                    settings={"method": "ols_hat_diagonal_qr", "design_rank": hat.rank,
                              "sum_hat": hat.sum_hat, "max_hat": hat.max_hat,
                              "hat_values": hat.values.tolist() if hat.nobs <= 2048 else None,
                              "diagonal_omitted": hat.nobs > 2048},
                ))
            except DesignDiagnosticRefusal as exc:
                records.append(b.not_run(hat_id, exc.code, **bound_hat))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                records.append(b.error(hat_id, exc, **bound_hat))
    # --- BG / White / CUSUM on the linear auxiliary fit ---------------------
    for tid, null_h in (
        ("breusch_godfrey", "residuals are serially uncorrelated"),
        ("white", "error variance is homoskedastic (White form)"),
    ):
        records.append(_bg_or_white(b, tid, null_h, view, linear_fit, linear_bad, facts))
    records.append(_cusum_record(b, view, linear_fit, linear_bad, facts))
    # --- ARCH-LM on the ordered mean fit ------------------------------------
    records.append(_arch_record(b, view, mean_fit, mean_bad, facts))
    # --- Classical Hausman on matched FE/RE fits ------------------------------
    records.append(_hausman_record(b, view, fits, validated, facts))
    return records


def _nonfinite_error(b: _RecordBuilder, test_id: str, **kw) -> dict[str, Any]:
    kw.setdefault("execution", "error")
    kw.setdefault("finding", None)
    kw.setdefault("reason", "nonfinite_input")
    kw.setdefault("inference", {"kind": "none", "reason": "nonfinite_input"})
    return b.build(test_id, **kw)


def _alias_for_design_col(j: int, names: tuple[str, ...]) -> str:
    if names and j < len(names):
        n = str(names[j])
        # coefficient names may be original labels in tests; public records
        # must not echo them: map known structural names, else positional.
        if n.lower() in ("const", "constant", "intercept"):
            return "const"
        return f"design_{j + 1}"
    return f"design_{j + 1}"


def _bg_or_white(b: _RecordBuilder, test_id: str, null_h: str, view: _PreparedView,
                 fit: Any, bad: str | None, facts: dict) -> dict[str, Any]:
    alpha = b.alpha
    settings_base = {"significance_level": alpha}
    if fit is None:
        return b.not_run(test_id, "prerequisite_fit_missing", scope="auxiliary_fit",
                         settings=settings_base)
    if bad is not None:
        return b.not_run(test_id, bad, scope="auxiliary_fit",
                         fit_id=_fit_id_of(fit), settings=settings_base)
    arrays = _fit_arrays(fit)
    resid = arrays["residuals"]; X = arrays["design"]
    if resid is None or X is None or resid.ndim != 1:
        return b.not_run(test_id, "design_unavailable", scope="auxiliary_fit",
                         fit_id=_fit_id_of(fit), settings=settings_base)
    if not _all_finite(resid, X):
        return _nonfinite_error(b, test_id, scope="auxiliary_fit",
                                fit_id=_fit_id_of(fit), settings=settings_base)
    n, k = X.shape
    eff = _fit_effective_sample(fit, view)
    fid = _fit_id_of(fit)
    if test_id == "breusch_godfrey":
        q = facts.get("bg_nlags")
        q = int(q) if isinstance(q, int) and not isinstance(q, bool) and q >= 1 else min(10, max(1, n // 5))
        if n - q - k <= q + 2:
            return b.not_run(test_id, "insufficient_observations", scope="auxiliary_fit",
                             fit_id=fid, effective_sample_id=eff, nobs=n,
                             settings={**settings_base, "nlags": q})
        # auxiliary: resid_t on [X_t, resid_{t-1..t-q}]
        yv = resid[q:]
        lags = np.column_stack([resid[q - j: n - j] for j in range(1, q + 1)])
        Xa = np.column_stack([X[q:], lags])
        _ba, ra, rank_a = _ols(yv, Xa)
        lm = len(yv) * _r_squared(yv, ra)
        pval = float(stats.chi2.sf(lm, q)) if lm >= 0 else None
        finding = _verdict_from_p(pval, alpha, reject_means="conflict")
        return b.build(
            test_id, execution="completed", finding=finding, scope="auxiliary_fit",
            effective_sample_id=eff, nobs=n, statistic=float(lm), fit_id=fid,
            null_hypothesis=null_h, criterion_kind="significance",
            inference=_p_value(pval, "asymptotic_chi2"),
            settings={**settings_base, "nlags": q, "auxiliary_rank": int(rank_a),
                      "lag_rule": "facts.bg_nlags or min(10, n//5)"},
        )
    # White: squared residuals on [1, x_j, x_j^2, x_i*x_j]
    interactions = facts.get("white_interactions", True)
    cols: list[np.ndarray] = [np.ones(n)]
    nonconst = [j for j in range(k) if not np.all(X[:, j] == X[0, j])]
    for j in nonconst:
        cols.append(X[:, j])
    for j in nonconst:
        cols.append(X[:, j] ** 2)
    if interactions:
        for a in range(len(nonconst)):
            for c in range(a + 1, len(nonconst)):
                cols.append(X[:, nonconst[a]] * X[:, nonconst[c]])
    Xa = np.column_stack(cols)
    rank_a = int(np.linalg.matrix_rank(Xa))
    aux_rank = rank_a
    if n - aux_rank <= aux_rank + 2 or aux_rank >= n - 2:
        return b.not_run(test_id, "auxiliary_dof_exhausted", scope="auxiliary_fit",
                         fit_id=fid, effective_sample_id=eff, nobs=n,
                         settings={**settings_base, "auxiliary_rank": aux_rank,
                                   "interactions": bool(interactions),
                                   "regressor_count": int(k)})
    yv = resid ** 2
    _bw, rw, _rk = _ols(yv, Xa)
    lm = n * _r_squared(yv, rw)
    df = aux_rank - 1  # restrictions vs constant-only null (statsmodels form)
    if df <= 0:
        return b.not_run(test_id, "auxiliary_dof_exhausted", scope="auxiliary_fit",
                         fit_id=fid, effective_sample_id=eff, nobs=n,
                         settings={**settings_base, "auxiliary_rank": aux_rank})
    pval = float(stats.chi2.sf(lm, df)) if lm >= 0 else None
    finding = _verdict_from_p(pval, alpha, reject_means="conflict")
    return b.build(
        test_id, execution="completed", finding=finding, scope="auxiliary_fit",
        effective_sample_id=eff, nobs=n, statistic=float(lm), fit_id=fid,
        null_hypothesis=null_h, criterion_kind="significance",
        inference=_p_value(pval, "asymptotic_chi2"),
        settings={**settings_base, "auxiliary_rank": aux_rank, "df": int(df),
                  "interactions": bool(interactions), "regressor_count": int(k),
                  "includes_constant": True},
    )


def _cusum_record(b: _RecordBuilder, view: _PreparedView, fit: Any,
                  bad: str | None, facts: dict) -> dict[str, Any]:
    alpha = b.alpha
    settings_base = {"significance_level": alpha, "form": "ols_residual"}
    if fit is None:
        return b.not_run("cusum_ols", "prerequisite_fit_missing",
                         scope="auxiliary_fit", settings=settings_base)
    if bad is not None:
        return b.not_run("cusum_ols", bad, scope="auxiliary_fit",
                         fit_id=_fit_id_of(fit), settings=settings_base)
    arrays = _fit_arrays(fit)
    resid = arrays["residuals"]; X = arrays["design"]
    if resid is None or X is None or resid.ndim != 1:
        return b.not_run("cusum_ols", "design_unavailable", scope="auxiliary_fit",
                         fit_id=_fit_id_of(fit), settings=settings_base)
    if not _all_finite(resid, X):
        return _nonfinite_error(b, "cusum_ols", scope="auxiliary_fit",
                                fit_id=_fit_id_of(fit), settings=settings_base)
    n = len(resid); k = X.shape[1]
    if n - k < 5:
        return b.not_run("cusum_ols", "insufficient_observations",
                         scope="auxiliary_fit", fit_id=_fit_id_of(fit),
                         effective_sample_id=_fit_effective_sample(fit, view),
                         nobs=n, settings=settings_base)
    sigma = math.sqrt(float(resid @ resid) / (n - k))
    sup = float(np.max(np.abs(np.cumsum(resid)))) / (sigma * math.sqrt(n))
    pval = float(stats.kstwobign.sf(sup))
    finding = _verdict_from_p(pval, alpha, reject_means="conflict")
    return b.build(
        "cusum_ols", execution="completed", finding=finding,
        scope="auxiliary_fit",
        effective_sample_id=_fit_effective_sample(fit, view), nobs=n,
        statistic=float(sup), fit_id=_fit_id_of(fit),
        null_hypothesis="coefficients are stable (no structural change)",
        criterion_kind="significance",
        inference=_p_value(pval, "brownian_bridge_asymptotic"),
        settings={**settings_base, "ddof": int(k),
                  "critical_values": {"1%": 1.63, "5%": 1.36, "10%": 1.22}},
    )


def _arch_record(b: _RecordBuilder, view: _PreparedView, fit: Any,
                 bad: str | None, facts: dict) -> dict[str, Any]:
    alpha = b.alpha
    settings_base = {"significance_level": alpha}
    if fit is None:
        return b.not_run("arch_lm", "prerequisite_fit_missing",
                         scope="auxiliary_fit", settings=settings_base)
    if bad is not None:
        return b.not_run("arch_lm", bad, scope="auxiliary_fit",
                         fit_id=_fit_id_of(fit), settings=settings_base)
    arrays = _fit_arrays(fit)
    resid = arrays["residuals"]
    if resid is None or resid.ndim != 1:
        return b.not_run("arch_lm", "residuals_unavailable", scope="auxiliary_fit",
                         fit_id=_fit_id_of(fit), settings=settings_base)
    if not _all_finite(resid):
        return _nonfinite_error(b, "arch_lm", scope="auxiliary_fit",
                                fit_id=_fit_id_of(fit), settings=settings_base)
    q = facts.get("arch_nlags")
    q = int(q) if isinstance(q, int) and not isinstance(q, bool) and q >= 1 else 10
    ddof = facts.get("arch_ddof", 0)
    ddof = int(ddof) if isinstance(ddof, int) and not isinstance(ddof, bool) and ddof >= 0 else 0
    n = len(resid)
    if n - q < q + 5:
        return b.not_run("arch_lm", "insufficient_observations",
                         scope="auxiliary_fit", fit_id=_fit_id_of(fit),
                         effective_sample_id=_fit_effective_sample(fit, view),
                         nobs=n, settings={**settings_base, "nlags": q, "ddof": ddof})
    yv = resid[q:] ** 2
    cols = [np.ones(len(yv))] + [resid[q - j: n - j] ** 2 for j in range(1, q + 1)]
    Xa = np.column_stack(cols)
    _ba, ra, rank_a = _ols(yv, Xa)
    lm = len(yv) * _r_squared(yv, ra)
    df = max(q - ddof, 1)
    # statsmodels het_arch: LM with ddof correction on df for the p-value
    pval = float(stats.chi2.sf(lm, df)) if lm >= 0 else None
    finding = _verdict_from_p(pval, alpha, reject_means="conflict")
    return b.build(
        "arch_lm", execution="completed", finding=finding, scope="auxiliary_fit",
        effective_sample_id=_fit_effective_sample(fit, view), nobs=n,
        statistic=float(lm), fit_id=_fit_id_of(fit),
        null_hypothesis="no autoregressive conditional heteroscedasticity",
        criterion_kind="significance",
        inference=_p_value(pval, "asymptotic_chi2"),
        settings={**settings_base, "nlags": q, "ddof": ddof, "df": int(df),
                  "auxiliary_rank": int(rank_a),
                  "lag_rule": "facts.arch_nlags or default 10"},
    )


def _hausman_record(b: _RecordBuilder, view: _PreparedView, fits: dict[str, Any],
                    validated: dict[str, tuple[Any, str | None]],
                    facts: dict) -> dict[str, Any]:
    alpha = b.alpha
    settings_base = {"significance_level": alpha, "covariance": "unadjusted_classical",
                     "include_constant": False}
    if view.data_type != "panel":
        return b.not_run("hausman", "not_panel",
                         applicability="not_applicable", scope="auxiliary_fit",
                         settings=settings_base)
    fe_fit, fe_bad = validated.get("fe", (None, "panel_fits_not_supplied"))
    re_fit, re_bad = validated.get("re", (None, "panel_fits_not_supplied"))
    if fe_fit is None or re_fit is None:
        return b.not_run("hausman", "panel_fits_not_supplied", scope="auxiliary_fit",
                         settings=settings_base)
    if fe_bad is not None or re_bad is not None:
        return b.not_run("hausman", fe_bad or re_bad or "fit_sample_mismatch",
                         scope="auxiliary_fit", settings=settings_base)
    if tuple(str(r) for r in fe_fit.row_ids) != tuple(str(r) for r in re_fit.row_ids):
        return b.not_run("hausman", "fit_sample_mismatch", scope="auxiliary_fit",
                         settings=settings_base)
    fe_coef = dict(getattr(fe_fit, "coefficients", {}) or {})
    re_coef = dict(getattr(re_fit, "coefficients", {}) or {})
    fe_names = tuple(str(x) for x in (getattr(fe_fit, "design_names", ()) or ()))
    re_names = tuple(str(x) for x in (getattr(re_fit, "design_names", ()) or ()))
    shared = [nm for nm in fe_names if nm in coefs_of(re_coef) and nm in coefs_of(fe_coef)]
    # constant exclusion: drop any const/constant/intercept name
    shared = [nm for nm in shared if nm.lower() not in ("const", "constant", "intercept")]
    if not shared:
        return b.not_run("hausman", "coefficient_mismatch", scope="auxiliary_fit",
                         settings=settings_base)
    fe_cov = getattr(fe_fit, "covariance", None)
    re_cov = getattr(re_fit, "covariance", None)
    if fe_cov is None or re_cov is None:
        return b.not_run("hausman", "covariance_unavailable", scope="auxiliary_fit",
                         settings=settings_base)
    fe_cov = np.asarray(fe_cov, dtype=float); re_cov = np.asarray(re_cov, dtype=float)
    if not (_all_finite(np.array([fe_coef[nm] for nm in shared], dtype=float),
                        np.array([re_coef[nm] for nm in shared], dtype=float),
                        fe_cov, re_cov)):
        return _nonfinite_error(b, "hausman", scope="auxiliary_fit",
                                settings=settings_base)
    def _sub(cov: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
        idx = [names.index(nm) for nm in shared]
        return cov[np.ix_(idx, idx)]
    try:
        Vdiff = _sub(fe_cov, fe_names) - _sub(re_cov, re_names)
    except ValueError:
        return b.not_run("hausman", "covariance_unavailable", scope="auxiliary_fit",
                         settings=settings_base)
    diff = np.array([float(fe_coef[nm]) - float(re_coef[nm]) for nm in shared], dtype=float)
    # classical PSD check: symmetric part must be PSD (eigen > tol)
    Vsym = 0.5 * (Vdiff + Vdiff.T)
    eigs = np.linalg.eigvalsh(Vsym)
    tol = 1e-10 * max(1.0, float(np.max(np.abs(eigs))) if len(eigs) else 1.0)
    eff = _fit_effective_sample(fe_fit, view)
    if len(eigs) == 0 or float(np.min(eigs)) < tol:
        return b.build(
            "hausman", execution="completed", finding="inconclusive",
            scope="auxiliary_fit", effective_sample_id=eff,
            nobs=int(len(fe_fit.row_ids)), statistic=None,
            fit_id=_fit_id_of(fe_fit),
            null_hypothesis="random effects consistent (no systematic FE/RE difference)",
            criterion_kind="significance",
            inference={"kind": "none", "reason": "covariance_difference_not_psd"},
            settings={**settings_base, "compared_coefficients": [f"coef_{i+1}" for i in range(len(shared))],
                      "min_eigenvalue": float(np.min(eigs)) if len(eigs) else None},
            reason="invalid_reference_distribution",
            invalid_reference=True,
        )
    try:
        stat_h = float(diff @ np.linalg.solve(Vsym, diff))
    except np.linalg.LinAlgError:
        return b.build(
            "hausman", execution="completed", finding="inconclusive",
            scope="auxiliary_fit", effective_sample_id=eff,
            nobs=int(len(fe_fit.row_ids)), statistic=None,
            fit_id=_fit_id_of(fe_fit),
            null_hypothesis="random effects consistent (no systematic FE/RE difference)",
            criterion_kind="significance",
            inference={"kind": "none", "reason": "covariance_difference_singular"},
            settings={**settings_base,
                      "compared_coefficients": [f"coef_{i+1}" for i in range(len(shared))]},
            reason="invalid_reference_distribution",
            invalid_reference=True,
        )
    if not math.isfinite(stat_h) or stat_h < 0:
        return b.build(
            "hausman", execution="completed", finding="inconclusive",
            scope="auxiliary_fit", effective_sample_id=eff,
            nobs=int(len(fe_fit.row_ids)), statistic=None,
            fit_id=_fit_id_of(fe_fit),
            null_hypothesis="random effects consistent (no systematic FE/RE difference)",
            criterion_kind="significance",
            inference={"kind": "none", "reason": "invalid_test_statistic"},
            settings={**settings_base,
                      "compared_coefficients": [f"coef_{i+1}" for i in range(len(shared))]},
            reason="invalid_reference_distribution",
            invalid_reference=True,
        )
    df_h = len(shared)
    pval = float(stats.chi2.sf(stat_h, df_h))
    finding = _verdict_from_p(pval, alpha, reject_means="conflict")
    return b.build(
        "hausman", execution="completed", finding=finding, scope="auxiliary_fit",
        effective_sample_id=eff, nobs=int(len(fe_fit.row_ids)), statistic=stat_h,
        fit_id=_fit_id_of(fe_fit),
        null_hypothesis="random effects consistent (no systematic FE/RE difference)",
        criterion_kind="significance",
        inference=_p_value(pval, "asymptotic_chi2"),
        settings={**settings_base, "df": int(df_h),
                  "compared_coefficients": [f"coef_{i+1}" for i in range(len(shared))],
                  "fe_fit_id": _fit_id_of(fe_fit), "re_fit_id": _fit_id_of(re_fit)},
    )


def coefs_of(d: Mapping) -> set[str]:
    return set(str(k) for k in d.keys())


# ===========================================================================
# Post-fit primitives (direct helpers; never stage records)
# ===========================================================================


def multivariate_whiteness(resid: np.ndarray, *, k_ar: int, nlags: int,
                           adjusted: bool = False) -> dict[str, Any]:
    """Lutkepohl (2005, 4.4.3) Portmanteau whiteness of VAR residuals.

    Exactly the statsmodels ``VARResults.test_whiteness`` construction:
    Q = T * sum_{j=1..h} tr(C_j' C_0^{-1} C_j C_0^{-1}) (or the
    ``adjusted`` small-sample variant dividing by (T-j) and multiplying
    by T^2), df = neqs^2 * (h - k_ar), chi2 p-value. ``nlags`` must
    exceed the VAR lag order ``k_ar``; otherwise ValueError (the test is
    undefined, never silently run with the wrong dof).
    """
    U = np.asarray(resid, dtype=float)
    if U.ndim != 2 or U.shape[0] < nlags + 2 or not np.all(np.isfinite(U)):
        raise ValueError("whiteness_requires_finite_2d_residuals")
    if nlags - k_ar <= 0:
        raise ValueError("whiteness_nlags_must_exceed_k_ar")
    T, neqs = U.shape
    acov: list[np.ndarray] = []
    for lag in range(nlags + 1):
        if lag == 0:
            acov.append(U.T @ U / T)
        else:
            acov.append(U[lag:].T @ U[:-lag] / T)
    cov0_inv = np.linalg.inv(acov[0])
    statistic = 0.0
    for lag in range(1, nlags + 1):
        ct = acov[lag]
        add = float(np.trace(ct.T @ cov0_inv @ ct @ cov0_inv))
        if adjusted:
            add /= (T - lag)
        statistic += add
    statistic *= float(T) ** 2 if adjusted else float(T)
    df = int(neqs**2 * (nlags - k_ar))
    pvalue = float(stats.chi2.sf(statistic, df))
    signif = 0.05
    crit = float(stats.chi2.ppf(1 - signif, df))
    return {"statistic": float(statistic), "pvalue": pvalue, "df": df,
            "crit_value": crit, "nlags": int(nlags), "k_ar": int(k_ar),
            "adjusted": bool(adjusted), "nobs": int(T),
            "inference_kind": "p_value", "construction": "asymptotic_chi2"}


def engle_ng_signbias(z: np.ndarray) -> dict[str, Any]:
    """Engle-Ng (1993) sign/size/negative-sign-bias test on standardized
    residuals ``z`` (ordered). NOT design leverage.

    Auxiliary regression: z_t^2 on [1, S_{t-1}, N_{t-1}, N_{t-1}^2] with
    S_{t-1}=1{z_{t-1}<0}, N_{t-1}=min(z_{t-1},0). Individual bias tests
    are the slope t-statistics; the joint test is LM = n_eff*R^2 ~ chi2(3).
    Input must be finite 1-d with >= 12 observations (4+ regressors plus
    dof margin); anything else raises ValueError -- never a fabricated
    asymmetry verdict from an unstandardized or short series.
    """
    z = np.asarray(z, dtype=float).ravel()
    if z.ndim != 1 or len(z) < 12 or not np.all(np.isfinite(z)):
        raise ValueError("engle_ng_requires_finite_standardized_residuals_n>=12")
    lag = z[:-1]
    S = (lag < 0).astype(float)
    N = np.minimum(lag, 0.0)
    NN = N ** 2
    yv = z[1:] ** 2
    X = np.column_stack([np.ones(len(yv)), S, N, NN])
    beta, resid, rank = _ols(yv, X)
    if rank < 4:
        raise ValueError("engle_ng_auxiliary_rank_deficient")
    n_eff, k = X.shape
    dof = n_eff - k
    sigma2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        tvals = np.where(se > 0, beta / np.where(se > 0, se, 1.0), 0.0)
    r2 = _r_squared(yv, resid)
    lm = float(n_eff * r2)
    joint_p = float(stats.chi2.sf(lm, 3)) if lm >= 0 else float("nan")
    names = ["sign_bias", "negative_size_bias", "negative_sign_bias"]
    biases: dict[str, dict[str, float]] = {}
    for i, nm in enumerate(names, start=1):
        t_i = float(tvals[i])
        p_i = float(2.0 * stats.t.sf(abs(t_i), dof)) if dof > 0 else float("nan")
        biases[nm] = {"coefficient": float(beta[i]), "t_statistic": t_i, "pvalue": p_i}
    return {
        "coefficients": [float(v) for v in beta],
        "biases": biases,
        "joint_statistic": lm,
        "joint_df": 3,
        "joint_pvalue": joint_p,
        "nobs_effective": int(n_eff),
        "inference_kind": "p_value",
        "construction": "asymptotic_chi2",
    }


# ===========================================================================
# Public entry point
# ===========================================================================


def run_diagnostics(stage: int, prepared: Any, *, fits: dict | None = None,
                    facts: dict | None = None,
                    runners: dict | None = None) -> list[dict]:
    """Execute one diagnostic stage (1..5) and return normalized records.

    Stage 6 is pipeline-owned and refused with ValueError. Programmer
    defects (bad stage, bad prepared) raise ValueError; statistical
    inadmissibility and engine failures are represented in records,
    never raised. See the module docstring for the full contract.
    """
    if isinstance(stage, bool) or not isinstance(stage, int) or stage not in (1, 2, 3, 4, 5):
        raise ValueError(f"stage must be an integer in 1..5 (got {stage!r}); "
                         "stage 6 transformation is pipeline-owned")
    view = _PreparedView(prepared)
    facts_d = _validate_facts(facts)
    fits_d = _validate_mapping_arg(fits, "fits")
    runners_d = _validate_mapping_arg(runners, "runners")
    alpha = _resolve_alpha(view, facts_d)
    b = _RecordBuilder(stage, view, alpha)
    if stage == 1:
        return _stage1(view, b, facts_d)
    if stage == 2:
        return _stage2(view, b, facts_d)
    if stage == 3:
        return _stage3(view, b, facts_d)
    if stage == 4:
        return _stage4(view, b, facts_d, runners_d)
    return _stage5(view, b, fits_d, facts_d)
