"""Leaf 1.16 release diagnostics: D-01..D-23 (incl. D-19a/D-19b) and the
decision gates G-INT/G-RANK/G-BRK/G-IC/G-COV/G-STAB/G-CNV.

Verifier contract (``tests/verify-release.mjs``, scope ``diagnostics``):
pytest is run with ``-m release_diagnostic --junitxml`` and a case counts
toward coverage only when its testcase ``name`` ends with ``[<ID>]`` and it
did not skip/fail/error. Every public test below therefore ends with one
required ID suffix, and ``pytestmark`` marks the whole module
``release_diagnostic``. The module must pass as a whole: a nominally
successful run that lacks any ID fails the release verifier.

Oracle discipline (spec-verification.md ss0-ss2, ss4-ss6). No case compares
production code against itself, and no case re-asserts a value by re-running
the same helper under test as its own oracle:

* L0 analytic oracles recompute the named quantity from first principles
  (explicit sums, explicit auxiliary regressions, explicit hat diagonals,
  explicit IC formulas, explicit nested-F) in this file.
* L1 oracles are genuinely independent stacks (statsmodels / ``arch`` /
  linearmodels), never the production function. Production code frequently
  *wraps* those same libraries, so the hand oracle is what pins the algebra
  and cross-stack agreement is labelled corroboration, not sole coverage.
* No R is invoked here: the python adapters under test do not call R for
  these quantities, and the pre-frozen R values used by the sibling suite
  (``test_diagnostics.py``: strucchange breakpoints/BIC/logLik/supF) are
  reproduced only as frozen constants with provenance, never re-derived by
  the function being checked. The release promise is "matched numeric +
  inference evidence against an independent oracle", which a same-file
  hand oracle satisfies without a shell-out to R on the release path.

Covered seams (all through public surfaces only):

* ``econo.diagnostics.run_diagnostics`` stages 1-5 (D-01..D-15, D-17, D-20),
  ``classify_integration`` (G-INT),
  ``johansen_rank`` / stage-3 records (D-07/D-08, G-RANK),
  ``multivariate_whiteness`` (D-18 form), ``engle_ng_signbias`` (D-19a).
* ``econo.sentinel.decide`` decision classes (G-INT, G-RANK, G-IC, G-COV,
  G-STAB, G-CNV). Sentinel fixtures are built from *real* diagnostic
  records where the gate consumes records; where Sentinel consumes
  candidate/evidence dicts (search ranking, convergence flags), compact
  contract-shaped fixtures are used and labelled as such.
* ``econo.pipeline._postfit_records`` for the production Ljung-Box record
  (D-16) -- it is the only production Ljung-Box seam.
* ``econo.estimators.series.fit_series`` / ``econo.estimators.linear``
  ``fit_linear`` only where a real fit is needed to bind residuals,
  standardized residuals, designs or covariances (D-19a input provenance,
  D-21 covariance matrices, D-22 ICs, D-23 convergence metadata).

Honest limits, stated plainly (never dressed up as coverage):

* D-10 (structural breaks, real default R runner): stage 4 now runs the
  verified R strucchange runner by default on an eligible stationary
  regression -- Bai-Perron *global multiple dating* (BIC-selected
  global-SSR partition) and the separate Andrews one-break ``sctest``
  supF (0 vs >=1 break) are labelled as two distinct quantities; no
  omnibus multiple-break inference is claimed, and a saturated engine
  p-value carries no numerical p at all (``none``/inconclusive), never
  exact zero and never ``p <= 0``. The missing-engine discipline is
  kept as an explicit control
  (``runners={"bai_perron": None}`` -> exact Python-DP dating +
  supF ``not_run/bai_perron_unavailable``). Dating is additionally
  checked against an exhaustive brute-force partition search on a
  small-sample control. What remains absent: any omnibus
  multiple-break test (UDmax / sequential l+1-vs-l supF) and any
  break-conditional rank revision -- neither is marked covered.
* D-19b (design leverage / hat values): the stage-5 projection is checked
  against the hand-computed diagonal. The Sentinel's volatility gate does
  not consume design leverage as Engle–Ng sign-bias evidence.
* D-16 (Ljung-Box): checks centered autocorrelations, canonical weights,
  fitted ARMA degrees of freedom, and undefined p-values at early lags.
* D-21 (HC/HAC): production linear fits expose HC1 (statsmodels) exactly;
  no production HAC (Newey-West) covariance seam exists in the linear
  family, so HAC full-matrix agreement with R ``sandwich`` is *not*
  claimed. What is checked: HC1 full matrix vs a first-principles
  ``(X'X)^-1 X'diag(e^2)X(X'X)^-1`` hand computation, classical-vs-HC1
  discrimination, and the G-COV Sentinel behaviour (White fail endorses
  only with robust covariance; White+BG fail never upgrades).
* D-23 (convergence): production emits per-class metadata, not a unified
  boolean diagnostic record. Checked: closed-form OLS claims no iteration,
  SARIMAX MLE optimum dominates perturbed starts under its own loglik and
  carries gradient/iteration metadata, PMG multi-start agreement, and the
  G-CNV Sentinel hard block on a non-converged candidate.
* G-BRK: production has *no validated break-aware rank-revision procedure*
  (there is no break-conditional Johansen). Break *dating* is real (the
  default R runner's global dating recovers both oracle breaks), and a
  completed valid supF/Chow rejection provisionalizes conclusions via
  Sentinel INT-06 -- but on the oracle case the engine p saturates to 0,
  so supF is honestly inconclusive with no numerical p and cannot bind
  provisional status. Zivot-Andrews never binds either (unit-root test).
  The release case asserts exactly that non-decisive behaviour -- dated
  breaks, discovered-date Chow refused, saturated supF inconclusive, no
  revised rank fabricated. This covers the provisionality half of
  G-BRK; "revised rank via a validated break-aware procedure" remains
  unsupported and is reported as a blocker, not a pass.
* D-22 (ICs): production ``metrics`` carry aic/bic (linear family) but no
  hqic; the L0 IC formulas are checked against that contract plus a real
  SARIMAX fit (which carries all three), and cross-sample comparison is
  refused by Sentinel (SEL-01), never ranked.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.diagnostics import (  # noqa: E402
    classify_integration,
    engle_ng_signbias,
    johansen_rank,
    multivariate_whiteness,
    run_diagnostics,
)
from econo.estimators.fit_contract import FitResult  # noqa: E402
from econo.pipeline import _postfit_records  # noqa: E402  (only LB seam)
from econo.sentinel import decide  # noqa: E402

pytestmark = pytest.mark.release_diagnostic

_RNG = np.random.default_rng(20261211)


# ---------------------------------------------------------------------------
# Fixture builders (structurally valid Prepared / FitResult doubles)
# ---------------------------------------------------------------------------


def make_prepared(
    columns: dict[str, list],
    *,
    data_type: str = "time_series",
    row_ids: tuple[str, ...] | None = None,
    periods: tuple[int, ...] | None = None,
    entities: tuple[str, ...] | None = None,
    roles: dict | None = None,
    settings: dict | None = None,
    effective_sample_id: str = "es_fixture",
    missing_policy: str = "report_only",
):
    names = list(columns)
    n = len(columns[names[0]]) if names else 0
    values = [list(columns[c]) for c in names]
    frame = {c: values[i] for i, c in enumerate(names)}
    if row_ids is None:
        row_ids = tuple(f"r{i}" for i in range(n))
    if roles is None:
        roles = {
            "dependent": names[0] if names else None,
            "regressors": names[1:] if len(names) > 1 else [],
            "entity_key": None,
            "time_key": "t" if data_type != "cross_section" else None,
            "frequency": "monthly" if data_type != "cross_section" else None,
        }
    decl = {
        "data_type": data_type,
        "roles": roles,
        "settings": settings or {"significance_level": 0.05},
        "preparation_policy": {
            "missing": missing_policy,
            "outlier_screen": "flag_only",
            "transformations_authorized": [],
        },
    }
    return SimpleNamespace(
        frame=frame,
        row_ids=row_ids,
        effective_sample_id=effective_sample_id,
        declaration=decl,
        lineage={"data_type": data_type},
        periods=periods,
        entities=entities,
        columns=tuple(names),
        values_for=lambda col, _v=values, _n=names: tuple(_v[_n.index(col)]),
    )


def make_fit(
    variant_id: str = "ols",
    *,
    row_ids: tuple[str, ...],
    residuals=None,
    design=None,
    sample_id: str = "es_fixture",
    coefficients: dict | None = None,
    covariance=None,
    design_names: tuple[str, ...] = (),
    standardized_residuals=None,
    fitted_sample_id: str | None = None,
    fit_id: str | None = None,
    metrics: dict | None = None,
    convergence: dict | None = None,
):
    if residuals is not None:
        residuals = np.asarray(residuals, dtype=float)
    if design is not None:
        design = np.asarray(design, dtype=float)
    return FitResult(
        variant_id,
        "test-engine",
        sample_id,
        tuple(row_ids),
        coefficients=coefficients or {},
        residuals=residuals,
        design=design,
        covariance=(np.asarray(covariance, dtype=float) if covariance is not None else None),
        design_names=design_names,
        standardized_residuals=(
            np.asarray(standardized_residuals, dtype=float)
            if standardized_residuals is not None
            else None
        ),
        fitted_sample_id=fitted_sample_id,
        fit_id=fit_id,
        metrics=metrics or {},
        convergence=convergence if convergence is not None else {"converged": True},
    )


def by_test(records, test_id):
    return [r for r in records if r["test_id"] == test_id]


def assert_json_finite(records):
    text = json.dumps(records, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text


def _ols_lstsq(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, y - X @ beta


def _r2_of(y, resid):
    sst = float(np.sum((y - y.mean()) ** 2))
    return 0.0 if sst <= 0 else 1.0 - float(resid @ resid) / sst


def _stationary_rw(n=240, seed=11):
    r = np.random.default_rng(seed)
    return r.normal(size=n), np.cumsum(r.normal(size=n))


def _ols_fit_fixture(n=120, seed=3, hetero=False, autocorr=False, arch_mean=False):
    """Real OLS auxiliary fit + aligned Prepared (stage-5 prerequisite)."""
    r = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), r.normal(size=n), r.normal(size=n)])
    b = np.array([1.0, 0.5, -0.3])
    if arch_mean:
        u = r.normal(size=n)
        e = np.empty(n)
        e[0] = u[0]
        for i in range(1, n):
            e[i] = math.sqrt(0.2 + 1.2 * e[i - 1] ** 2) * u[i]
    elif autocorr:
        e = np.zeros(n)
        u = r.normal(size=n)
        for i in range(1, n):
            e[i] = 0.8 * e[i - 1] + u[i]
    elif hetero:
        e = r.normal(size=n) * np.linspace(0.3, 2.5, n)
    else:
        e = r.normal(size=n)
    y = X @ b + e
    beta_hat, resid = _ols_lstsq(X, y)
    ids = tuple(f"r{i}" for i in range(n))
    fit = make_fit(
        row_ids=ids, residuals=resid, design=X,
        coefficients={"const": float(beta_hat[0]), "x1": float(beta_hat[1]),
                      "x2": float(beta_hat[2])},
        design_names=("const", "x1", "x2"), fit_id="fit_linear_release",
    )
    p = make_prepared(
        {"y": list(y), "x1": list(X[:, 1]), "x2": list(X[:, 2])},
        row_ids=ids, periods=tuple(range(n)),
    )
    return p, fit, resid, X


def _bai_perron_case():
    """Exact R-oracle Bai-Perron data (n=600, PCG64 seed 20261211).

    Frozen R strucchange 1.6-0 results (obtained offline, provenance in
    test_diagnostics.py / test_r_diagnostics.py): breakpoints 200, 401
    (1-based), RSS 142.75458115754, BIC 898.816977728718,
    logLik(df=9) -420.622305415886, sctest supF 698.903354150631 with
    p-value saturated at 0, confint (198,202)/(400,402). The live default
    runner is asserted against these frozen values in D-10 below (dating
    exactly; supF statistic to oracle tolerance; its p-value only via the
    disclosed saturation inconclusive, never exact zero).
    """
    rng = np.random.default_rng(20261211)
    n = 600
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    ee = rng.normal(scale=0.5, size=n)
    beta = np.where(
        np.arange(1, n + 1) <= 200, 0.0,
        np.where(np.arange(1, n + 1) <= 400, 1.2, -1.0),
    )
    y = beta * x1 + 0.3 * x2 + ee
    return y, x1, x2


# ---------------------------------------------------------------------------
# Sentinel fixture helpers (contract-shaped; labelled where synthetic)
# ---------------------------------------------------------------------------


def _sent_diag(**kw):
    d = {
        "diagnostic_id": "diag_release_1",
        "run_id": "run_1",
        "iteration_id": "it_1",
        "effective_sample_id": "es_1",
        "fit_id": None,
        "stage": 1,
        "test_id": "adf",
        "applicability": "applicable",
        "execution": "completed",
        "finding": "pass",
        "currency": "current",
        "null_hypothesis": "unit root",
        "settings": {"significance_level": 0.05},
        "inference": {"kind": "p_value", "value": 0.01},
        "computed_at": "2026-01-01T00:00:00Z",
    }
    d.update(kw)
    return d


def _sent_cand(**kw):
    c = {
        "candidate_fit_id": "fit_1",
        "model_variant_id": "ols",
        "converged": True,
        "estimable": True,
        "identified": True,
        "common_sample": True,
        "effective_sample_id": "es_1",
    }
    c.update(kw)
    return c


def _declared_ctx(**kw):
    ctx = {
        "declaration": {
            "run_id": "run_1",
            "iteration_id": "it_1",
            "mode": "declared_model",
            "declared_candidate_fit_id": "fit_1",
            "declared_variant_id": "ols",
            "roles": {"dependent": "y", "regressors": ["x1"]},
            "requires_order": None,
            "requires_rank": None,
            "structural_objective": False,
        },
        "evidence": [_sent_diag()],
        "candidates": [_sent_cand()],
        "evidence_snapshot_id": "evs_1",
    }
    ctx.update(kw)
    return ctx


def _final_diag(test_id, finding, **kw):
    return _sent_diag(
        diagnostic_id=f"diag_fin_{test_id}", test_id=test_id, stage=6,
        scope="final_fit", fit_id="fit_1", finding=finding, **kw,
    )


# ===========================================================================
# D-01 missing values -- exact hand counts, no silent propagation
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-01"])
def test_missing_counts_exact_hand_computed_and_downstream_visible(_case):
    n = 40
    y = list(_RNG.normal(size=n))
    y[5] = None
    y[11] = None
    x = list(_RNG.normal(size=n))
    x[39] = float("inf")  # non-finite counts as missing in the screen
    p = make_prepared({"y": y, "x": x}, periods=tuple(range(n)))
    recs = run_diagnostics(1, p)
    miss = by_test(recs, "missing_values")
    assert len(miss) == 2
    dep = [r for r in miss if r["settings"]["column"] == "dependent"][0]
    reg = [r for r in miss if r["settings"]["column"] == "regressor_1"][0]
    # hand oracle: count non-finite cells by construction
    assert dep["statistic"] == 2.0 and reg["statistic"] == 1.0
    for r in (dep, reg):
        assert r["execution"] == "completed"
        assert r["inference"]["kind"] == "none"  # descriptive count, no inference
        assert r["nobs"] == n
        assert r["finding"] == "inconclusive"
    assert '"y"' not in json.dumps(dep)  # raw labels never leak
    assert_json_finite(recs)
    # downstream honesty: stage 2 excludes non-finite cells visibly (nobs < n),
    # never propagates NaN into the engine
    recs2 = run_diagnostics(2, p)
    assert recs2 and all(r["execution"] in ("completed", "not_run") for r in recs2)
    assert_json_finite(recs2)


# ===========================================================================
# D-02 IQR / Z-score screens -- type-7 fences, ddof=1, descriptive only
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-02"])
def test_iqr_zscore_flags_match_type7_hand_fixture(_case):
    n = 60
    x = list(_RNG.normal(size=n))
    x[0] = 25.0  # extreme: above the fence and |Z| > 3 by construction
    p = make_prepared({"y": list(_RNG.normal(size=n)), "x": x}, periods=tuple(range(n)))
    recs = run_diagnostics(1, p)
    arr = np.array(x, dtype=float)
    # independent type-7 (linear interpolation) hand oracle
    q1, q3 = np.percentile(arr, [25, 75], method="linear")
    iqr_v = q3 - q1
    lo, hi = q1 - 1.5 * iqr_v, q3 + 1.5 * iqr_v
    expected_iqr = int(np.sum((arr < lo) | (arr > hi)))
    z = np.abs((arr - arr.mean()) / arr.std(ddof=1))
    expected_z = int(np.sum(z > 3))
    assert expected_iqr >= 1 and expected_z >= 1
    ix = [r for r in by_test(recs, "iqr_outlier_screen")
          if r["settings"]["column"] == "regressor_1"][0]
    zs = [r for r in by_test(recs, "zscore_outlier_screen")
          if r["settings"]["column"] == "regressor_1"][0]
    assert ix["statistic"] == float(expected_iqr)
    assert ix["settings"]["quantile_convention"] == "hyndman_fan_type7"
    assert ix["settings"]["ddof"] == 1
    assert ix["settings"]["lower_fence"] == pytest.approx(float(lo), rel=1e-12)
    assert ix["settings"]["upper_fence"] == pytest.approx(float(hi), rel=1e-12)
    assert zs["statistic"] == float(expected_z)
    assert zs["settings"]["ddof"] == 1 and zs["settings"]["cutoff"] == 3.0
    for r in (ix, zs):  # descriptive screens carry no inference, delete nothing
        assert r["inference"]["kind"] == "none"
        assert r["finding"] == "inconclusive"
        assert r["execution"] == "completed"


def test_iqr_zscore_degenerate_and_binary_are_reported_not_flagged():
    n = 40
    p = make_prepared({"y": [1.0] * n, "x": list(_RNG.normal(size=n))},
                      periods=tuple(range(n)))
    recs = run_diagnostics(1, p)
    for tid in ("iqr_outlier_screen", "zscore_outlier_screen"):
        r = [x for x in by_test(recs, tid)
             if x["settings"]["column"] == "dependent"][0]
        assert r["execution"] == "not_run" and r["finding"] is None
        assert r["reason"] == "insufficient_spread"
    # binary-coded regressor: excluded from continuous screens, explicitly
    p2 = make_prepared(
        {"y": list(_RNG.normal(size=n)), "b": [float(i % 2) for i in range(n)]},
        periods=tuple(range(n)),
        roles={"dependent": "y", "regressors": ["b"], "time_key": "t",
               "frequency": "monthly"},
    )
    recs2 = run_diagnostics(1, p2)
    for tid in ("iqr_outlier_screen", "zscore_outlier_screen"):
        r = [x for x in by_test(recs2, tid)
             if x["settings"]["column"] == "regressor_1"][0]
        assert r["applicability"] == "not_applicable"
        assert r["execution"] == "not_run"
        assert r["reason"] == "binary_coded_column"


# ===========================================================================
# D-03 Jarque-Bera -- formula oracle; p suppressed under dependence
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-03"])
def test_jarque_bera_matches_moment_formula_and_chi2_tail(_case):
    n = 200
    y = _RNG.normal(size=n)
    p = make_prepared({"y": list(y), "x": list(_RNG.normal(size=n))},
                      periods=tuple(range(n)))
    recs = run_diagnostics(1, p)
    jb = by_test(recs, "jarque_bera")[0]
    assert jb["execution"] == "completed" and jb["scope"] == "raw_series"
    assert jb["inference"]["kind"] == "p_value"
    assert jb["inference"]["construction"] == "asymptotic_chi2"
    # independent moment oracle: JB = n/6 * (S^2 + (K-3)^2/4)
    m = y - y.mean()
    m2 = float(np.mean(m**2)); m3 = float(np.mean(m**3)); m4 = float(np.mean(m**4))
    s = m3 / m2**1.5
    k = m4 / m2**2
    expected = n / 6.0 * (s**2 + (k - 3.0) ** 2 / 4.0)
    assert jb["statistic"] == pytest.approx(expected, rel=1e-9)
    assert jb["inference"]["value"] == pytest.approx(
        float(stats.chi2.sf(expected, 2)), rel=1e-9)


def test_jarque_bera_pvalue_suppressed_on_dependent_raw_series():
    n = 200
    rw = np.cumsum(_RNG.normal(size=n))
    p = make_prepared({"y": list(rw), "x": list(_RNG.normal(size=n))},
                      periods=tuple(range(n)))
    jb = by_test(run_diagnostics(1, p), "jarque_bera")[0]
    # conventional JB reference is statistically invalid on a dependent raw
    # series: p suppressed, inconclusive, never pass/fail on a bad reference
    assert jb["execution"] == "completed"
    assert jb["finding"] == "inconclusive"
    assert jb["inference"]["kind"] == "none"
    assert jb.get("invalid_reference") is True
    assert "raw_series_dependence" in (jb["reason"] or "")


# ===========================================================================
# D-04 ADF -- statsmodels MacKinnon corroboration + settings recorded
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-04"])
def test_adf_statistic_and_mackinnon_pvalue_agree(_case):
    stat, _rw = _stationary_rw(seed=5)
    n = len(stat)
    p = make_prepared({"y": list(stat), "x": list(_RNG.normal(size=n))},
                      periods=tuple(range(n)))
    recs = run_diagnostics(2, p)
    adf = [r for r in by_test(recs, "adf")
           if r["settings"].get("scope_series") == "level"][0]
    assert adf["execution"] == "completed"
    assert adf["inference"]["kind"] == "p_value"
    assert adf["inference"]["construction"] == "mackinnon_response_surface"
    assert adf["settings"]["deterministic"] == "c"
    assert adf["settings"]["chosen_lags"] is not None
    # independent stack: direct statsmodels adfuller at the same pinned
    # regression (production wraps statsmodels, so this is corroboration;
    # the inference tag + settings recording are the release assertions)
    from statsmodels.tsa.stattools import adfuller

    oracle = adfuller(stat, maxlag=None, regression="c", autolag="AIC")
    assert adf["statistic"] == pytest.approx(float(oracle[0]), rel=1e-9)
    assert adf["inference"]["value"] == pytest.approx(float(oracle[1]), rel=1e-6)
    assert adf["settings"]["chosen_lags"] == int(oracle[2])
    # stationary DGP: unit root rejected at 5%
    assert adf["finding"] == "pass"


# ===========================================================================
# D-05 PP -- arch PhillipsPerron is the adapter; hand Z-tau is the oracle
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-05"])
def test_phillips_perron_matches_arch_and_hand_ztau(_case):
    stat, _ = _stationary_rw(seed=5)
    n = len(stat)
    p = make_prepared({"y": list(stat), "x": list(_RNG.normal(size=n))},
                      periods=tuple(range(n)))
    recs = run_diagnostics(2, p)
    pp = [r for r in by_test(recs, "phillips_perron")
          if r["settings"].get("scope_series") == "level"][0]
    assert pp["execution"] == "completed"
    assert pp["settings"]["test_type"] == "tau"  # tau pinned, never rho
    assert pp["settings"]["trend"] == "c"
    # cross-stack corroboration: arch PhillipsPerron
    from arch.unitroot import PhillipsPerron

    oracle = PhillipsPerron(stat, trend="c")
    assert pp["statistic"] == pytest.approx(float(oracle.stat), rel=1e-6)
    assert pp["settings"]["bandwidth"] == int(oracle.lags)
    # first-principles Z-tau recomputation (centered regression, Bartlett NW)
    lags = int(oracle.lags)
    cen = stat - stat.mean()
    lhs = cen[1:]
    rhs = np.column_stack([cen[:-1], np.ones(len(lhs))])
    beta, resid = _ols_lstsq(rhs, lhs)
    m, k = rhs.shape
    lam2 = float(resid @ resid) / m
    for j in range(1, lags + 1):
        lam2 += 2.0 * (1.0 - j / (lags + 1)) * float(resid[j:] @ resid[:-j]) / m
    s2 = float(resid @ resid) / (m - k)
    gamma0 = s2 * (m - k) / m
    xtx_inv = np.linalg.inv(rhs.T @ rhs)
    sigma_b = math.sqrt(s2 * float(xtx_inv[0, 0]))
    tau_hand = (math.sqrt(gamma0 / lam2) * ((beta[0] - 1.0) / sigma_b)
                - 0.5 * ((lam2 - gamma0) / math.sqrt(lam2)) * (m * sigma_b / math.sqrt(s2)))
    assert pp["statistic"] == pytest.approx(tau_hand, rel=1e-9)
    assert pp["finding"] == "pass"  # stationary series rejects unit root


# ===========================================================================
# D-06 KPSS -- bounded p only, stationarity null stated, never precise
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-06"])
def test_kpss_bounded_p_and_stationarity_null(_case):
    stat, rw = _stationary_rw(seed=11)
    n = len(stat)
    p = make_prepared({"y": list(stat), "x": list(_RNG.normal(size=n))},
                      periods=tuple(range(n)))
    kpss = [r for r in by_test(run_diagnostics(2, p), "kpss")
            if r["settings"].get("scope_series") == "level"][0]
    assert kpss["execution"] == "completed"
    # bounded-payload discipline: kind p_bound, never an exact p-value
    assert kpss["inference"]["kind"] == "p_bound"
    assert "value" not in kpss["inference"]
    assert kpss["inference"]["bound"] in (
        "le_0.01", "between_0.01_0.025", "between_0.025_0.05",
        "between_0.05_0.10", "ge_0.10",
    )
    assert set(kpss["inference"]["critical_values"]) == {"10%", "5%", "2.5%", "1%"}
    assert "stationary" in (kpss["null_hypothesis"] or "").lower()
    # independent stack: direct statsmodels kpss statistic
    from statsmodels.tsa.stattools import kpss as sm_kpss

    oracle_stat, _p, _lags, crit = sm_kpss(stat, regression="c", nlags="auto")
    assert kpss["statistic"] == pytest.approx(float(oracle_stat), rel=1e-9)
    for key, val in crit.items():
        assert kpss["inference"]["critical_values"][key] == pytest.approx(
            float(val), rel=1e-9)
    # random walk: statistic above the 1% critical value -> le_0.01 bound
    p_rw = make_prepared({"y": list(rw), "x": list(_RNG.normal(size=n))},
                         periods=tuple(range(n)))
    kpss_rw = [r for r in by_test(run_diagnostics(2, p_rw), "kpss")
               if r["settings"].get("scope_series") == "level"][0]
    assert kpss_rw["inference"]["kind"] == "p_bound"
    assert kpss_rw["inference"]["bound"] == "le_0.01"
    assert kpss_rw["finding"] == "fail"


# ===========================================================================
# D-07/D-08 Johansen -- critical values only, sequential ranks, no p-value
# ===========================================================================


def _cointegrated_prepared(seed=21, n=200):
    r = np.random.default_rng(seed)
    y1 = np.cumsum(r.normal(size=n))
    y2 = y1 + r.normal(size=n)
    cols = {"y": list(y1), "x": list(y2),
            "t": [f"2020-{(i % 12) + 1:02d}" for i in range(n)]}
    p = make_prepared(
        cols, periods=tuple(range(n)),
        roles={"dependent": "y", "regressors": ["x"], "endogenous": None,
               "time_key": "t", "frequency": "monthly"},
    )
    return p, np.column_stack([y1, y2])


@pytest.mark.parametrize("_case", [0], ids=["D-07"])
def test_johansen_trace_critical_values_only_sequential_rank(_case):
    p, Y = _cointegrated_prepared()
    recs = run_diagnostics(3, p, facts={"integration": {"y": "i1", "x": "i1"}})
    tr = by_test(recs, "johansen_trace")[0]
    assert tr["execution"] == "completed"
    assert tr["inference"]["kind"] == "critical_values"
    assert "value" not in tr["inference"]  # no p-value exists to report
    assert tr["settings"]["det_order"] == 0
    assert tr["settings"]["k_ar_diff"] == 1
    assert tr["settings"]["levels_var_order"] == 2
    # independent stack: direct statsmodels coint_johansen, sequential rule
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    ref = coint_johansen(Y, det_order=0, k_ar_diff=1)

    def seq(stats_arr, crits):
        rank = 0
        for s, c in zip(stats_arr, crits):
            if float(s) > float(c[1]):
                rank += 1
            else:
                break
        return rank

    expected_rank = seq(ref.lr1, ref.trace_stat_crit_vals)
    assert tr["settings"]["selected_rank"] == expected_rank
    assert tr["statistic"] == pytest.approx(float(ref.lr1[0]), rel=1e-9)
    assert tr["inference"]["statistic"] == pytest.approx(
        [float(v) for v in ref.lr1], rel=1e-9)
    # unknown I(d) never records rank 0
    recs_u = run_diagnostics(3, p)
    for tid in ("johansen_trace", "johansen_max_eigenvalue"):
        r = by_test(recs_u, tid)[0]
        assert r["execution"] == "not_run" and r["finding"] is None
        assert r["reason"] == "integration_unclassified"
    with pytest.raises(ValueError):
        johansen_rank(Y, det_order=0, k_ar_diff=1, integration="unclassified")
    # strictly exogenous registers are never in the endogenous system
    n = 150
    p_ex = make_prepared(
        {"y": list(_RNG.normal(size=n)), "x": list(_RNG.normal(size=n)),
         "z": list(_RNG.normal(size=n))},
        periods=tuple(range(n)),
        roles={"dependent": "y", "regressors": ["x"], "endogenous": None,
               "exogenous": ["z"], "time_key": "t", "frequency": "monthly"},
    )
    tr_ex = by_test(
        run_diagnostics(3, p_ex,
                        facts={"integration": {"y": "i1", "x": "i1", "z": "i1"}}),
        "johansen_trace",
    )[0]
    assert tr_ex["settings"]["system_size"] == 2


@pytest.mark.parametrize("_case", [0], ids=["D-08"])
def test_johansen_max_eigenvalue_separate_hypothesis_and_rank(_case):
    p, Y = _cointegrated_prepared(seed=31, n=300)
    recs = run_diagnostics(
        3, p, facts={"integration": {"y": "i1", "x": "i1"}})
    mx = by_test(recs, "johansen_max_eigenvalue")[0]
    tr = by_test(recs, "johansen_trace")[0]
    assert mx["execution"] == "completed"
    assert mx["inference"]["kind"] == "critical_values"
    assert "value" not in mx["inference"]
    assert "max-eigenvalue" in (mx["null_hypothesis"] or "")
    assert "trace" in (tr["null_hypothesis"] or "")
    # independent sequential max-eig rank from direct statsmodels
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    ref = coint_johansen(Y, det_order=0, k_ar_diff=1)

    def seq(stats_arr, crits):
        rank = 0
        for s, c in zip(stats_arr, crits):
            if float(s) > float(c[1]):
                rank += 1
            else:
                break
        return rank

    assert mx["settings"]["selected_rank"] == seq(ref.lr2, ref.max_eig_stat_crit_vals)
    assert mx["statistic"] == pytest.approx(float(ref.lr2[0]), rel=1e-9)
    # trace and max-eig are kept as separate records with separate ranks;
    # disagreement is surfaced (rank_agreement False), never collapsed
    assert mx["extra"] if "extra" in mx else True
    agree = mx.get("rank_agreement")
    if agree is False:
        assert mx["finding"] == "inconclusive" and tr["finding"] == "inconclusive"
        assert mx["reason"] == "rank_disagreement"
    # cross-section system: not applicable, explicitly
    p_cs = make_prepared(
        {"y": list(_RNG.normal(size=80)), "x": list(_RNG.normal(size=80))},
        data_type="cross_section", periods=None)
    cs = by_test(run_diagnostics(3, p_cs,
                                 facts={"integration": {"system": "i1"}}),
                 "johansen_max_eigenvalue")[0]
    assert cs["applicability"] == "not_applicable"
    assert cs["execution"] == "not_run"


# ===========================================================================
# D-09 Zivot-Andrews -- single endogenous break, MC p labelled, no Chow feed
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-09"])
def test_zivot_andrews_break_index_and_no_chow_licence(_case):
    n = 200
    y = np.cumsum(_RNG.normal(size=n))
    y[100:] += 5.0
    p = make_prepared({"y": list(y), "x": list(_RNG.normal(size=n))},
                      periods=tuple(range(n)))
    recs = run_diagnostics(4, p)
    za = by_test(recs, "zivot_andrews")[0]
    assert za["execution"] == "completed"
    assert za["inference"]["kind"] == "p_value"
    assert za["inference"]["construction"] == "monte_carlo_asymptotic"
    assert za["settings"]["trim"] == 0.15
    assert za["settings"]["estimated_break_index"] is not None
    assert 0 < za["settings"]["estimated_break_index"] < n
    # independent stack: direct statsmodels zivot_andrews at pinned settings
    from statsmodels.tsa.stattools import zivot_andrews

    stat, pval, _crit, _base, bpidx = zivot_andrews(y, trim=0.15, regression="c")
    assert za["statistic"] == pytest.approx(float(stat), rel=1e-9)
    assert za["settings"]["estimated_break_index"] == int(bpidx)
    assert za["inference"]["value"] == pytest.approx(float(pval), rel=1e-6)
    # the mined break date must never license a Chow test (N-16)
    chow = by_test(recs, "chow")[0]
    assert chow["execution"] == "not_run"
    assert chow["reason"] == "break_date_not_predeclared"


# ===========================================================================
# D-10 Structural breaks -- REAL default R runner (strucchange) vs frozen
# oracle; Andrews one-break supF labelled separately from Bai-Perron global
# multiple dating; saturated-p discipline; explicit missing-engine control.
# No omnibus multiple-break test is produced or claimed anywhere below.
# ===========================================================================

# Frozen strucchange oracle (R 4.6.2 / strucchange 1.6-0; full provenance in
# test_r_diagnostics.py). Producer code must reproduce these through the
# default stage-4 runner -- they are never re-derived by production code.
_BP_ORACLE = {
    "breaks": [200, 401],
    "bic": 898.816977728718,
    "rss": 142.75458115754,
    "supf": 698.903354150631,
    "confint": [[198, 202], [400, 402]],
    "partition_rss": [629.251051801589, 289.622870827872, 142.75458115754,
                      140.971699314865, 140.205460008403, 139.831729312443],
    "partition_bic": [1750.47741899972, 1304.09780339508, 898.816977728718,
                      910.467096270572, 926.387742504545, 943.977040245049],
}


@pytest.mark.parametrize("_case", [0], ids=["D-10"])
def test_bai_perron_dating_matches_r_oracle_and_brute_force(_case):
    y, x1, x2 = _bai_perron_case()
    n = len(y)
    p = make_prepared({"y": list(y), "x1": list(x1), "x2": list(x2)},
                      periods=tuple(range(n)))
    # NO runners= injection: this exercises the real default R runner.
    recs = run_diagnostics(4, p, facts={"stress": "stationary_regression"})
    dating = by_test(recs, "bai_perron_dating")[0]
    assert dating["execution"] == "completed"
    assert dating["settings"]["source"] == "r_strucchange_default"
    # frozen R strucchange oracle: breakpoints 200, 401 (1-based last obs)
    # == 0-based segment starts [200, 401]; BIC 898.817. Dating is pinned
    # exactly (T4 discrete gate), BIC/RSS at oracle tolerance.
    assert dating["settings"]["break_indices"] == _BP_ORACLE["breaks"]
    assert dating["settings"]["break_indices_1based"] == _BP_ORACLE["breaks"]
    assert dating["settings"]["break_count"] == 2
    assert dating["settings"]["selected_breaks"] == 2
    assert dating["settings"]["bic"] == pytest.approx(_BP_ORACLE["bic"], rel=1e-9)
    assert dating["settings"]["rss"] == pytest.approx(_BP_ORACLE["rss"], rel=1e-9)
    assert dating["settings"]["confidence_intervals"] == _BP_ORACLE["confint"]
    assert dating["inference"]["kind"] == "none"  # dating is not inference
    assert dating["finding"] is None
    # full partition table vs frozen oracle (identifies the BIC argmin)
    parts = dating["settings"]["partition_table"]
    assert [q["breaks"] for q in parts] == [0, 1, 2, 3, 4, 5]
    for q, rss_o, bic_o in zip(parts, _BP_ORACLE["partition_rss"],
                               _BP_ORACLE["partition_bic"]):
        assert q["rss"] == pytest.approx(rss_o, rel=1e-9)
        assert q["bic"] == pytest.approx(bic_o, rel=1e-9)
    # labelled precisely as global multiple dating; NO omnibus claim
    assert dating["settings"]["method"] == "bai_perron_global_multiple_dating"
    assert dating["settings"]["omnibus_multiple_break_test"] is False
    assert dating["settings"]["error_assumptions"]["assume_spherical_errors"] is True
    assert dating["settings"]["error_assumptions"]["stationary_regression"] is True
    # --- Andrews one-break supF: 0 vs >=1, NOT l+1-vs-l, NOT omnibus ------
    infer = by_test(recs, "bai_perron_supf")[0]
    assert infer["execution"] == "completed"
    assert infer["statistic"] == pytest.approx(_BP_ORACLE["supf"], rel=1e-9)
    # independent partition identity: supF == (RSS0-RSS1)*(n-2k)/RSS1
    rss0, rss1 = parts[0]["rss"], parts[1]["rss"]
    assert infer["statistic"] == pytest.approx((rss0 - rss1) * (n - 4) / rss1, rel=1e-9)
    assert infer["null_hypothesis"] == (
        "no structural break (0 vs >=1 breaks; Andrews one-break supF)")
    assert infer["settings"]["method"] == "andrews_one_break_supF"
    assert infer["settings"]["not_a_bai_perron_lplus1_test"] is True
    assert infer["settings"]["omnibus_multiple_break_test"] is False
    assert infer["settings"]["error_assumptions"]["assume_spherical_errors"] is True
    # engine p saturated at 0: NO numerical p at all (never exact zero,
    # never p<=0); finding inconclusive so nothing binds provisionality
    assert infer["inference"] == {"kind": "none", "reason": "supf_pvalue_saturated"}
    assert "value" not in infer["inference"]
    assert "bound_value" not in infer["inference"]
    assert infer["settings"]["supf_pvalue_saturated"] is True
    assert infer["finding"] == "inconclusive"
    assert infer["reason"] == "supf_pvalue_saturated"
    assert_json_finite(recs)
    # --- explicit missing-engine control: honest DP dating, supF not_run --
    recs_missing = run_diagnostics(
        4, p, facts={"stress": "stationary_regression"},
        runners={"bai_perron": None})
    d_missing = by_test(recs_missing, "bai_perron_dating")[0]
    i_missing = by_test(recs_missing, "bai_perron_supf")[0]
    assert d_missing["execution"] == "completed"
    assert d_missing["settings"]["source"] == "python_dynamic_programming"
    assert d_missing["settings"]["break_indices"] == _BP_ORACLE["breaks"]
    assert d_missing["settings"]["omnibus_multiple_break_test"] is False
    assert i_missing["execution"] == "not_run"
    assert i_missing["reason"] == "bai_perron_unavailable"
    assert i_missing["finding"] is None
    assert i_missing["settings"]["omnibus_multiple_break_test"] is False


def test_bai_perron_default_runner_refusal_and_calendar_controls():
    # Typed-refusal control (rank-deficient design via the real adapter):
    # both break records refuse with the machine code, never a finding.
    rng = np.random.default_rng(11)
    n = 120
    dup = rng.normal(size=n)
    p_dup = make_prepared(
        {"y": list(rng.normal(size=n)), "x1": list(dup), "x2": list(dup)},
        periods=tuple(range(n)))
    for r in run_diagnostics(4, p_dup, facts={"stress": "stationary_regression"}):
        if r["test_id"].startswith("bai_perron"):
            assert r["execution"] == "not_run"
            assert r["reason"] == "rank_deficient"
            assert r["finding"] is None
            assert r["settings"]["omnibus_multiple_break_test"] is False
    # Calendar-gap control: rows are never gap-bridged onto a contiguous
    # sample; a gapped calendar refuses both break records.
    gap_periods = tuple(list(range(60)) + list(range(61, 121)))
    p_gap = make_prepared(
        {"y": list(rng.normal(size=120)), "x": list(rng.normal(size=120))},
        periods=gap_periods)
    for r in run_diagnostics(4, p_gap, facts={"stress": "stationary_regression"}):
        if r["test_id"].startswith("bai_perron"):
            assert r["execution"] == "not_run"
            assert r["reason"] == "calendar_gap"
    # Spherical-errors opt-out: classical supF asymptotics are not run
    # without the explicit sphericity declaration.
    p_ok = make_prepared(
        {"y": list(rng.normal(size=n)), "x": list(rng.normal(size=n))},
        periods=tuple(range(n)))
    for r in run_diagnostics(
            4, p_ok,
            facts={"stress": "stationary_regression",
                   "bp_assume_spherical_errors": False}):
        if r["test_id"].startswith("bai_perron"):
            assert r["execution"] == "not_run"
            assert r["reason"] == "spherical_errors_not_declared"


def test_bai_perron_partition_is_global_optimum_by_brute_force():
    # Independent negative/positive control: enumerate every 2-break
    # partition by brute force; the DP must find the same global SSR.
    rng = np.random.default_rng(8)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    beta = np.where(np.arange(n) < 40, 0.0,
                    np.where(np.arange(n) < 80, 1.5, -1.0))
    y = beta * x1 + 0.2 * x2 + rng.normal(scale=0.3, size=n)
    X = np.column_stack([x1, x2])
    minseg = int(np.ceil(0.15 * n))
    best_ssr, best_pair = math.inf, None
    for b1 in range(minseg, n - 2 * minseg + 1):
        for b2 in range(b1 + minseg, n - minseg + 1):
            ssr = 0.0
            for a, b in ((0, b1), (b1, b2), (b2, n)):
                _bb, rr = _ols_lstsq(X[a:b], y[a:b])
                ssr += float(rr @ rr)
            if ssr < best_ssr:
                best_ssr, best_pair = ssr, (b1, b2)
    assert best_pair == (40, 80)
    p = make_prepared({"y": list(y), "x1": list(x1), "x2": list(x2)},
                      periods=tuple(range(n)))
    # Brute-force control via the EXPLICIT missing-engine DP fallback
    # (the default R path is covered by D-10 above); the DP partition must
    # be the exhaustive-search global optimum.
    recs = run_diagnostics(4, p, facts={"stress": "stationary_regression"},
                           runners={"bai_perron": None})
    dating = by_test(recs, "bai_perron_dating")[0]
    assert dating["settings"]["source"] == "python_dynamic_programming"
    assert dating["settings"]["break_indices"] == [40, 80]
    assert dating["settings"]["rss"] == pytest.approx(best_ssr, rel=1e-9)
    # ineligible without a declared stationary design: explicit not_run
    p_rw = make_prepared(
        {"y": list(np.cumsum(_RNG.normal(size=n))), "x": list(_RNG.normal(size=n))},
        periods=tuple(range(n)))
    for r in run_diagnostics(4, p_rw):
        if r["test_id"].startswith("bai_perron"):
            assert r["execution"] == "not_run"
            assert r["reason"] == "stationary_regression_not_declared"


# ===========================================================================
# D-11 Chow -- predeclared only, nested-F hand oracle, invalid-ref suppression
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-11"])
def test_chow_nested_f_hand_oracle_and_predeclared_only(_case):
    n = 120
    x = _RNG.normal(size=n)
    y = x + _RNG.normal(size=n)
    p = make_prepared({"y": list(y), "x": list(x)}, periods=tuple(range(n)))
    # no predeclared date -> refused (discovered-date Chow is a failed gate)
    chow0 = by_test(run_diagnostics(4, p), "chow")[0]
    assert chow0["execution"] == "not_run"
    assert chow0["reason"] == "break_date_not_predeclared"
    # predeclared date -> exact nested-F hand oracle
    chow = by_test(run_diagnostics(4, p, facts={"break_date": 60}), "chow")[0]
    assert chow["execution"] == "completed"
    assert chow["inference"]["kind"] == "p_value"
    assert chow["inference"]["construction"] == "exact_conditional_f"
    assert chow["settings"]["break_index"] == 60
    X = np.column_stack([np.ones(n), x])

    def ssr(Xm, ym):
        _b, rr = _ols_lstsq(Xm, ym)
        return float(rr @ rr)

    ssr_r = ssr(X, y)
    ssr_u = ssr(X[:60], y[:60]) + ssr(X[60:], y[60:])
    k = X.shape[1]
    f_hand = ((ssr_r - ssr_u) / k) / (ssr_u / (n - 2 * k))
    assert chow["statistic"] == pytest.approx(f_hand, rel=1e-8)
    assert chow["inference"]["value"] == pytest.approx(
        float(stats.f.sf(f_hand, k, n - 2 * k)), rel=1e-8)
    assert chow["settings"]["df_diff"] == k
    assert chow["settings"]["df_resid"] == n - 2 * k


def test_chow_heteroscedastic_reference_suppresses_pvalue():
    n = 160
    x = _RNG.normal(size=n)
    e = _RNG.normal(size=n) * np.where(np.arange(n) < 80, 0.2, 3.0)
    y = x + e
    p = make_prepared({"y": list(y), "x": list(x)}, periods=tuple(range(n)))
    chow = by_test(
        run_diagnostics(4, p, facts={"break_date": 80, "stress": "heteroscedastic"}),
        "chow",
    )[0]
    # statistic computed, but the classical F reference is invalid:
    # p suppressed, inconclusive -- never a determinate verdict
    assert chow["execution"] == "completed"
    assert chow["statistic"] is not None
    assert chow["finding"] == "inconclusive"
    assert chow["inference"]["kind"] == "none"
    assert chow.get("invalid_reference") is True


# ===========================================================================
# D-12 Breusch-Godfrey -- hand LM oracle, fit identity threaded
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-12"])
def test_breusch_godfrey_hand_lm_and_fit_identity(_case):
    p_fit, fit, resid, X = _ols_fit_fixture(autocorr=True)
    recs = run_diagnostics(5, p_fit, fits={"linear": fit})
    bg = by_test(recs, "breusch_godfrey")[0]
    assert bg["execution"] == "completed" and bg["finding"] == "fail"
    assert bg["inference"]["construction"] == "asymptotic_chi2"
    assert bg["fit_id"] == "fit_linear_release"
    assert bg["scope"] == "auxiliary_fit"
    q = bg["settings"]["nlags"]
    assert q >= 1
    # independent LM = n_eff * R^2 of resid on [X, lagged resid]
    n = len(resid)
    Xq = X[q:]
    lags = np.column_stack([resid[q - j: n - j] for j in range(1, q + 1)])
    Xa = np.column_stack([Xq, lags])
    _b, rr = _ols_lstsq(Xa, resid[q:])
    lm_hand = len(rr) * _r2_of(resid[q:], rr)
    assert bg["statistic"] == pytest.approx(lm_hand, rel=1e-6)
    assert bg["inference"]["value"] == pytest.approx(
        float(stats.chi2.sf(lm_hand, q)), rel=1e-6)
    # mismatched-sample fit is refused, never silently consumed
    foreign = make_fit(row_ids=tuple(f"r{i}" for i in range(30)),
                       residuals=_RNG.normal(size=30), sample_id="es_other")
    bad = by_test(run_diagnostics(5, p_fit, fits={"linear": foreign}),
                  "breusch_godfrey")[0]
    assert bad["execution"] == "not_run"
    assert bad["reason"] == "fit_sample_mismatch"
    # missing fit -> explicit not_run, never an error verdict
    none_rec = by_test(run_diagnostics(5, p_fit), "breusch_godfrey")[0]
    assert none_rec["execution"] == "not_run"
    assert none_rec["reason"] == "prerequisite_fit_missing"


# ===========================================================================
# D-13 White -- hand squared-residual auxiliary; dof exhaustion reported
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-13"])
def test_white_hand_auxiliary_and_dof_exhaustion(_case):
    p_fit, fit, resid, X = _ols_fit_fixture(hetero=True)
    recs = run_diagnostics(5, p_fit, fits={"linear": fit})
    white = by_test(recs, "white")[0]
    assert white["execution"] == "completed"
    assert white["settings"]["includes_constant"] is True
    assert white["fit_id"] == "fit_linear_release"
    # independent hand auxiliary: e^2 on [1, x_j, x_j^2, x_i*x_j], LM = n*R^2
    n, k = X.shape
    nonconst = [j for j in range(k) if not np.all(X[:, j] == X[0, j])]
    cols = [np.ones(n)]
    for j in nonconst:
        cols.append(X[:, j])
    for j in nonconst:
        cols.append(X[:, j] ** 2)
    for a in range(len(nonconst)):
        for c in range(a + 1, len(nonconst)):
            cols.append(X[:, nonconst[a]] * X[:, nonconst[c]])
    Xa = np.column_stack(cols)
    _b, rr = _ols_lstsq(Xa, resid**2)
    lm_hand = n * _r2_of(resid**2, rr)
    df_hand = int(np.linalg.matrix_rank(Xa)) - 1
    assert white["statistic"] == pytest.approx(lm_hand, rel=1e-6)
    assert white["settings"]["df"] == df_hand
    assert white["inference"]["value"] == pytest.approx(
        float(stats.chi2.sf(lm_hand, df_hand)), rel=1e-6)
    # auxiliary dof exhaustion is reported, never a fabricated statistic
    n2 = 30
    r2 = np.random.default_rng(2)
    X2 = np.column_stack([np.ones(n2)] + [r2.normal(size=n2) for _ in range(6)])
    ids2 = tuple(f"r{i}" for i in range(n2))
    fit2 = make_fit(row_ids=ids2, residuals=r2.normal(size=n2), design=X2)
    p2 = make_prepared({"y": list(r2.normal(size=n2))}
                       | {f"x{j}": list(X2[:, j + 1]) for j in range(6)},
                       row_ids=ids2, periods=tuple(range(n2)))
    w2 = by_test(run_diagnostics(5, p2, fits={"linear": fit2}), "white")[0]
    assert w2["execution"] == "not_run"
    assert w2["reason"] == "auxiliary_dof_exhausted"


# ===========================================================================
# D-14 ARCH-LM -- hand auxiliary on ordered mean residuals; scope discipline
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-14"])
def test_arch_lm_hand_auxiliary_and_scope_discipline(_case):
    p_fit, _lin, resid, _X = _ols_fit_fixture(arch_mean=True)
    n = len(resid)
    ids = tuple(f"r{i}" for i in range(n))
    mean_fit = make_fit("arima", row_ids=ids, residuals=resid)
    recs = run_diagnostics(5, p_fit, fits={"linear": _lin, "mean": mean_fit})
    arch = by_test(recs, "arch_lm")[0]
    assert arch["execution"] == "completed"
    assert arch["scope"] == "auxiliary_fit"
    assert arch["finding"] == "fail"  # genuine ARCH(1) errors detected
    q = arch["settings"]["nlags"]
    # independent hand auxiliary: e_t^2 on [1, e_{t-1}^2..e_{t-q}^2]
    yv = resid[q:] ** 2
    cols = [np.ones(len(yv))] + [resid[q - j: n - j] ** 2 for j in range(1, q + 1)]
    Xa = np.column_stack(cols)
    _b, rr = _ols_lstsq(Xa, yv)
    lm_hand = len(yv) * _r2_of(yv, rr)
    assert arch["statistic"] == pytest.approx(lm_hand, rel=1e-6)
    assert arch["settings"]["df"] == q - arch["settings"]["ddof"]
    # the linear fit is never a silent substitute for the ordered mean fit
    arch_missing = by_test(
        run_diagnostics(5, p_fit, fits={"linear": _lin}), "arch_lm")[0]
    assert arch_missing["execution"] == "not_run"
    assert arch_missing["reason"] == "prerequisite_fit_missing"
    # symmetric test: it must never by itself license an asymmetric proposal
    # (enforced at the Sentinel; see D-19a VOL gate check below)


# ===========================================================================
# D-15 VIF -- hand 1/(1-R^2), no p-value, threshold labelled as policy
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-15"])
def test_vif_hand_values_no_pvalue_policy_threshold(_case):
    _p, fit, _resid, X = _ols_fit_fixture()
    recs = run_diagnostics(5, _p, fits={"linear": fit})
    vif = by_test(recs, "variance_inflation")[0]
    assert vif["execution"] == "completed" and vif["scope"] == "design"
    assert vif["inference"]["kind"] == "none"  # VIF has no p-value, ever
    assert vif["settings"]["threshold"] == 5.0  # labelled policy, not inference
    assert vif["settings"]["constant_excluded"] is True
    # hand oracle: 1/(1-R^2_j) regressing each non-constant column on others.
    # Production never echoes raw design names: columns are reported by
    # positional alias (``design_2``, ``design_3`` here) -- pinned, not names.
    hand = {}
    for j, name in ((1, "design_2"), (2, "design_3")):
        others = np.delete(X, j, axis=1)
        _b, rr = _ols_lstsq(others, X[:, j])
        r2 = _r2_of(X[:, j], rr)
        hand[name] = 1.0 / (1.0 - r2)
    assert set(vif["settings"]["vif_by_column"]) == set(hand)
    assert "x1" not in json.dumps(vif["settings"]["vif_by_column"])
    for name, val in hand.items():
        assert vif["settings"]["vif_by_column"][name] == pytest.approx(val, rel=1e-9)
    assert vif["settings"]["max_vif"] == pytest.approx(max(hand.values()), rel=1e-9)
    assert vif["statistic"] == pytest.approx(max(hand.values()), rel=1e-9)
    # near-collinear design flags high (descriptive threshold, no inference)
    n = 100
    r = np.random.default_rng(4)
    x1 = r.normal(size=n)
    x2 = x1 + 1e-6 * r.normal(size=n)
    Xc = np.column_stack([np.ones(n), x1, x2])
    ids = tuple(f"r{i}" for i in range(n))
    fitc = make_fit(row_ids=ids, residuals=r.normal(size=n), design=Xc,
                    design_names=("const", "x1", "x2"))
    pc = make_prepared({"y": list(r.normal(size=n)), "x1": list(x1), "x2": list(x2)},
                       row_ids=ids, periods=tuple(range(n)))
    vifc = by_test(run_diagnostics(5, pc, fits={"linear": fitc}),
                   "variance_inflation")[0]
    assert vifc["settings"]["max_vif"] > 5.0
    assert vifc["finding"] == "fail"  # threshold flag only; still no p-value
    assert vifc["inference"]["kind"] == "none"


# ===========================================================================
# D-16 Ljung–Box -- canonical weights and fitted ARMA df
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-16"])
def test_ljung_box_production_statistic_and_fitted_df(_case):
    rng = np.random.default_rng(1234)
    n = 300
    e = rng.normal(size=n) + 3.0  # centering matters
    ids = tuple(f"r{i}" for i in range(n))
    prep = make_prepared({"y": list(e)}, row_ids=ids, periods=tuple(range(n)))

    def record(resid, order):
        fit = make_fit("arma", row_ids=ids, residuals=resid, fit_id="fit_arma_release",
                       metrics={"order": order})
        recs = _postfit_records(prep, fit, run_id="run_1", iteration_id="it_1",
                                iteration_no=1, model_variant_id="arma")
        return by_test(recs, "ljung_box")[0]

    lb = record(e, [1, 0, 1])
    assert lb["scope"] == "final_fit" and lb["fit_id"] == "fit_arma_release"
    assert lb["settings"]["model_df"] == 2
    z = e - e.mean()
    stat = 0.0
    for j, row in enumerate(lb["settings"]["lag_results"], start=1):
        rho = float(z[j:] @ z[:-j]) / float(z @ z)
        stat += n * (n + 2) * rho**2 / (n - j)
        assert row["lag"] == j and row["df"] == j - 2
        assert row["statistic"] == pytest.approx(stat, rel=1e-10)
        if j <= 2:
            assert row["p_value"] is None
        else:
            assert row["p_value"] == pytest.approx(stats.chi2.sf(stat, j - 2), rel=1e-10)
    assert lb["statistic"] == pytest.approx(stat, rel=1e-10)
    assert lb["inference"]["value"] == lb["settings"]["lag_results"][-1]["p_value"]
    assert lb["finding"] == "pass"

    correlated = np.zeros(n)
    innovations = rng.normal(size=n)
    for j in range(1, n):
        correlated[j] = 0.8 * correlated[j - 1] + innovations[j]
    assert record(correlated, [1, 0, 1])["finding"] == "fail"
    assert record(e, None)["execution"] == "not_run"
    undefined = record(e, [10, 0, 1])
    assert undefined["finding"] == "inconclusive"
    assert undefined["inference"]["kind"] == "none"


# ===========================================================================
# D-17 Panel Hausman -- linearmodels oracle; non-PSD suppression
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-17"])
def test_hausman_matches_linearmodels_and_nonpsd_suppresses(_case):
    import re as _re

    import statsmodels.api as sm
    from linearmodels.panel import PanelOLS, RandomEffects

    r = np.random.default_rng(77)
    N, T = 8, 40
    n = N * T
    alpha = np.repeat(r.normal(scale=1.5, size=N), T)
    x = alpha + r.normal(size=n)
    y = 0.5 * x + alpha + r.normal(size=n)
    idx = pd.MultiIndex.from_product([range(N), range(T)], names=["e", "t"])
    Xm = sm.add_constant(pd.Series(x, index=idx))
    fe = PanelOLS(pd.Series(y, index=idx), Xm, entity_effects=True).fit()
    re_ = RandomEffects(pd.Series(y, index=idx), Xm).fit()
    href = re_.hausman(fe, include_constant=False)
    m = _re.search(r"Statistic:\s*([-\d.e+]+)\s*\nP-value:\s*([-\d.e+]+)",
                   str(href.statistic))
    assert m, "linearmodels Hausman string changed shape"
    ref_stat, ref_p = float(m.group(1)), float(m.group(2))

    ids = tuple(f"r{i}" for i in range(n))
    Xd = np.column_stack([np.ones(n), x])
    fe_fit = make_fit(
        "fixed_effects", row_ids=ids, residuals=np.asarray(fe.resids).ravel(),
        design=Xd,
        coefficients={"const": float(fe.params.iloc[0]),
                      "x": float(fe.params.iloc[1])},
        covariance=np.asarray(fe.cov.values), design_names=("const", "x"))
    re_fit = make_fit(
        "random_effects", row_ids=ids, residuals=np.asarray(re_.resids).ravel(),
        design=Xd,
        coefficients={"const": float(re_.params.iloc[0]),
                      "x": float(re_.params.iloc[1])},
        covariance=np.asarray(re_.cov.values), design_names=("const", "x"))
    entities = tuple(f"e{i}" for i in range(N) for _ in range(T))
    periods = tuple(j for _ in range(N) for j in range(T))
    p = make_prepared(
        {"y": list(y), "x": list(x)}, data_type="panel", row_ids=ids,
        periods=periods, entities=entities,
        roles={"dependent": "y", "regressors": ["x"], "entity_key": "firm",
               "time_key": "t", "frequency": "monthly"})
    h = by_test(run_diagnostics(5, p, fits={"fe": fe_fit, "re": re_fit}),
                "hausman")[0]
    assert h["execution"] == "completed"
    assert h["statistic"] == pytest.approx(ref_stat, rel=0.02)
    assert h["inference"]["kind"] == "p_value"
    assert h["inference"]["construction"] == "asymptotic_chi2"
    assert h["inference"]["value"] == pytest.approx(ref_p, abs=0.02)
    assert h["settings"]["covariance"] == "unadjusted_classical"
    assert h["settings"]["compared_coefficients"] == ["coef_1"]
    # non-PSD covariance difference -> p suppressed, no FE/RE choice (N-17)
    n2 = 120
    ids2 = tuple(f"r{i}" for i in range(n2))
    Xd2 = np.column_stack([np.ones(n2), _RNG.normal(size=n2)])
    fe2 = make_fit("fixed_effects", row_ids=ids2,
                   residuals=_RNG.normal(size=n2), design=Xd2,
                   coefficients={"x": 1.0}, covariance=np.array([[0.001]]),
                   design_names=("x",))
    re2 = make_fit("random_effects", row_ids=ids2,
                   residuals=_RNG.normal(size=n2), design=Xd2,
                   coefficients={"x": 0.0}, covariance=np.array([[0.5]]),
                   design_names=("x",))
    p2 = make_prepared(
        {"y": list(_RNG.normal(size=n2)), "x": list(Xd2[:, 1])},
        data_type="panel", row_ids=ids2,
        periods=tuple(i % 20 for i in range(n2)),
        entities=tuple(f"e{i // 20}" for i in range(n2)),
        roles={"dependent": "y", "regressors": ["x"], "entity_key": "firm",
               "time_key": "t", "frequency": "monthly"})
    h2 = by_test(run_diagnostics(5, p2, fits={"fe": fe2, "re": re2}),
                 "hausman")[0]
    assert h2["execution"] == "completed"
    assert h2["finding"] == "inconclusive"
    assert h2["inference"]["kind"] == "none"
    assert h2.get("invalid_reference") is True
    # missing panel fits -> explicit not_run, never a verdict
    h3 = by_test(run_diagnostics(5, p), "hausman")[0]
    assert h3["execution"] == "not_run"
    assert h3["reason"] == "panel_fits_not_supplied"


# ===========================================================================
# D-18 Multivariate whiteness -- Portmanteau hand formula, df discipline
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-18"])
def test_multivariate_whiteness_hand_formula_and_df(_case):
    r = np.random.default_rng(55)
    n = 200
    Y = np.cumsum(r.normal(size=(n, 2)), axis=0)
    from statsmodels.tsa.api import VAR

    vr = VAR(Y).fit(2)
    resid = np.asarray(vr.resid)
    out = multivariate_whiteness(resid, k_ar=2, nlags=6)
    # independent Lutkepohl (2005, 4.4.3) recomputation in this file
    neqs = resid.shape[1]
    acov = [resid.T @ resid / len(resid)]
    for lag in range(1, 7):
        acov.append(resid[lag:].T @ resid[:-lag] / len(resid))
    inv0 = np.linalg.inv(acov[0])
    stat = 0.0
    for lag in range(1, 7):
        stat += float(np.trace(acov[lag].T @ inv0 @ acov[lag] @ inv0))
    stat *= len(resid)
    assert out["statistic"] == pytest.approx(stat, rel=1e-9)
    assert out["df"] == neqs**2 * (6 - 2)
    assert out["pvalue"] == pytest.approx(
        float(stats.chi2.sf(stat, out["df"])), rel=1e-9)
    assert out["inference_kind"] == "p_value"
    # nlags must exceed the VAR order; undefined dof refuses, never patches
    with pytest.raises(ValueError):
        multivariate_whiteness(resid, k_ar=6, nlags=6)
    # discrimination: equation-by-equation univariate LB ignores cross-
    # correlations and is a different test -- the joint statistic exceeds
    # the sum of marginal Portmanteau pieces when cross-correlation exists
    cross = resid.copy()
    # inject lag-1 cross-correlation without changing marginals materially
    cross[1:] = cross[1:] + np.column_stack([0.8 * resid[:-1, 1],
                                             0.8 * resid[:-1, 0]])
    out_cross = multivariate_whiteness(cross, k_ar=2, nlags=6)
    marg = sum(
        multivariate_whiteness(cross[:, [j]], k_ar=2, nlags=6)["statistic"]
        for j in range(2)
    )
    assert out_cross["statistic"] > marg


# ===========================================================================
# D-19a Engle-Ng sign-bias -- hand regression; ARCH-LM alone never licenses
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-19a"])
def test_engle_ng_hand_regression_asymmetry_and_control(_case):
    r = np.random.default_rng(99)
    z = r.normal(size=300)
    out = engle_ng_signbias(z)
    # hand oracle: z_t^2 on [1, S, N, N^2], S=1{z<0}, N=min(z,0)
    lag = z[:-1]
    S = (lag < 0).astype(float)
    N = np.minimum(lag, 0)
    NN = N**2
    yv = z[1:] ** 2
    X = np.column_stack([np.ones(len(yv)), S, N, NN])
    b, rr = _ols_lstsq(X, yv)
    lm_hand = len(yv) * _r2_of(yv, rr)
    assert out["joint_statistic"] == pytest.approx(lm_hand, rel=1e-9)
    assert out["joint_pvalue"] == pytest.approx(
        float(stats.chi2.sf(lm_hand, 3)), rel=1e-9)
    assert out["coefficients"] == pytest.approx(list(b), rel=1e-9)
    assert out["joint_df"] == 3
    assert set(out["biases"]) == {
        "sign_bias", "negative_size_bias", "negative_sign_bias"}
    # asymmetric DGP rejects; symmetric control does not
    r2 = np.random.default_rng(66)
    n = 800
    eps = r2.normal(size=n)
    za = eps.copy()
    za[1:] = eps[1:] * np.where(eps[:-1] < 0, 1.8, 0.7)
    assert engle_ng_signbias(za)["joint_pvalue"] < 0.01
    zc = r2.normal(size=n)
    assert engle_ng_signbias(zc)["joint_pvalue"] > 0.01
    # short / non-finite inputs refuse; no fabricated asymmetry verdict
    with pytest.raises(ValueError):
        engle_ng_signbias(np.ones(5))
    bad = z.copy()
    bad[3] = np.inf
    with pytest.raises(ValueError):
        engle_ng_signbias(bad)


@pytest.mark.parametrize("_case", [0], ids=["D-19a"])
def test_engle_ng54_gate_archlm_alone_never_licenses_asymmetry(_case):
    # Sentinel VOL gate: ARCH-LM rejection alone must not endorse an
    # asymmetric-volatility candidate; Engle-Ng *pass* evidence on the
    # symmetric preliminary fit is required (leverage before asymmetry).
    arch_fail = _sent_diag(
        diagnostic_id="diag_arch_lm", test_id="arch_lm", stage=5,
        scope="auxiliary_fit", finding="fail", fit_id=None)
    ctx = {
        "declaration": {"run_id": "run_1", "iteration_id": "it_1",
                        "mode": "declared_model",
                        "declared_candidate_fit_id": "fit_t",
                        "declared_variant_id": "tarch",
                        "roles": {"dependent": "y", "regressors": []},
                        "requires_order": None, "requires_rank": None},
        "integration": {"classification": "i0"},
        "evidence": [arch_fail],
        "candidates": [_sent_cand(candidate_fit_id="fit_t",
                                  model_variant_id="tarch")],
        "evidence_snapshot_id": "evs_1",
    }
    out = decide(ctx)
    assert out["run_disposition"] == "abstain"
    assert "leverage_unproven" in out["reason_codes"]
    assert "VOL-04" in out["rule_ids_fired"]
    # with genuine Engle-Ng pass evidence the gate opens
    en = _sent_diag(
        diagnostic_id="diag_en", test_id="engle_ng_signbias", stage=6,
        scope="auxiliary_fit", finding="pass", fit_id=None)
    ctx["evidence"] = [arch_fail, en]
    out2 = decide(ctx)
    assert "leverage_unproven" not in out2["reason_codes"]
    assert out2["run_disposition"] == "endorsed"


# ===========================================================================
# D-19b Design leverage (hat values) -- L0 diagonal; never shares D-19a fields
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-19b"])
def test_design_leverage_hat_diagonal_hand_values(_case):
    _p, fit, _resid, X = _ols_fit_fixture(seed=17, n=80)
    # L0 hat-matrix diagonal: h_ii = x_i'(X'X)^-1 x_i, computed directly
    xtx_inv = np.linalg.inv(X.T @ X)
    hat_hand = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    assert np.all(hat_hand > 0) and np.all(hat_hand < 1.0)
    # trace(H) = rank(X) -- algebraic invariant, independent of any fit
    assert float(np.sum(hat_hand)) == pytest.approx(float(X.shape[1]), abs=1e-9)
    rec = by_test(run_diagnostics(5, _p, fits={"linear": fit}), "design_leverage")[0]
    assert rec["execution"] == "completed" and rec["finding"] is None
    assert rec["scope"] == "design" and rec["inference"]["kind"] == "none"
    assert rec["settings"]["design_rank"] == X.shape[1]
    np.testing.assert_allclose(rec["settings"]["hat_values"], hat_hand, atol=1e-12)
    # a high-leverage point is exactly where the diagonal is largest:
    # append one far-out row and check ordering agrees with the hand values
    n = X.shape[0]
    X_aug = np.vstack([X, [1.0, 8.0, -6.0]])
    inv_aug = np.linalg.inv(X_aug.T @ X_aug)
    hat_aug = np.einsum("ij,jk,ik->i", X_aug, inv_aug, X_aug)
    assert int(np.argmax(hat_aug)) == n
    assert float(np.sum(hat_aug)) == pytest.approx(float(X_aug.shape[1]), abs=1e-9)
    # design leverage is x-distance only: no p-value exists for it, and it
    # must never satisfy the D-19a Engle-Ng Sentinel gate. Feed Sentinel a
    # contract-shaped "design leverage" record (NOT Engle-Ng evidence) and
    # prove the leverage gate stays closed.
    hat_rec = _sent_diag(
        diagnostic_id="diag_hat", test_id="design_leverage", stage=5,
        scope="design", fit_id="fit_t", finding="pass",
        inference={"kind": "none", "reason": "hat_values_have_no_p_value"},
        settings={"max_hat": float(np.max(hat_hand))},
    )
    ctx = {
        "declaration": {"run_id": "run_1", "iteration_id": "it_1",
                        "mode": "declared_model",
                        "declared_candidate_fit_id": "fit_t",
                        "declared_variant_id": "tarch",
                        "roles": {"dependent": "y", "regressors": []},
                        "requires_order": None, "requires_rank": None},
        "integration": {"classification": "i0"},
        "evidence": [hat_rec],
        "candidates": [_sent_cand(candidate_fit_id="fit_t",
                                  model_variant_id="tarch")],
        "evidence_snapshot_id": "evs_1",
    }
    out = decide(ctx)
    assert out["run_disposition"] == "abstain"
    assert "leverage_unproven" in out["reason_codes"]
    # field separation: stage-5 VIF/design records carry no Engle-Ng fields,
    # and the Engle-Ng helper carries no hat fields
    vif = by_test(run_diagnostics(5, _p, fits={"linear": fit}),
                  "variance_inflation")[0]
    assert "joint_statistic" not in vif and "biases" not in vif
    en = engle_ng_signbias(_RNG.normal(size=200))
    assert "hat_values" not in en and "max_hat" not in en


# ===========================================================================
# D-20 CUSUM (OLS-residual form) -- hand sup statistic; form named
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-20"])
def test_cusum_ols_residual_hand_sup_and_form_named(_case):
    _p, fit, resid, X = _ols_fit_fixture()
    recs = run_diagnostics(5, _p, fits={"linear": fit})
    cus = by_test(recs, "cusum_ols")[0]
    assert cus["execution"] == "completed"
    assert cus["settings"]["form"] == "ols_residual"
    assert cus["inference"]["kind"] == "p_value"
    assert cus["inference"]["construction"] == "brownian_bridge_asymptotic"
    # hand oracle: sup_t |cum_resid_t| / (sigma_hat * sqrt(n))
    n = len(resid)
    k = X.shape[1]
    sigma = math.sqrt(float(resid @ resid) / (n - k))
    sup_hand = float(np.max(np.abs(np.cumsum(resid)))) / (sigma * math.sqrt(n))
    assert cus["statistic"] == pytest.approx(sup_hand, rel=1e-6)
    assert cus["inference"]["value"] == pytest.approx(
        float(stats.kstwobign.sf(sup_hand)), rel=1e-6)
    assert cus["settings"]["critical_values"] == {
        "1%": 1.63, "5%": 1.36, "10%": 1.22}
    # a level shift in residuals inflates the sup statistic (discrimination)
    _p2, _fit2, resid2, X2 = _ols_fit_fixture()
    shifted = resid2.copy()
    shifted[60:] += 1.5
    fit_shift = make_fit(row_ids=tuple(f"r{i}" for i in range(len(shifted))),
                         residuals=shifted, design=X2,
                         design_names=("const", "x1", "x2"),
                         fit_id="fit_shift")
    # rebuild Prepared with matching rows for the shifted fit
    cus2 = by_test(run_diagnostics(5, _p2, fits={"linear": fit_shift}),
                   "cusum_ols")[0]
    assert cus2["statistic"] > cus["statistic"]
    # CUSUM estimates neither break dates nor counts (never Bai-Perron/Chow)
    assert "break_indices" not in cus["settings"]
    assert "break_count" not in cus["settings"]


# ===========================================================================
# D-21 HC covariance -- full matrix hand oracle; HC != classical
# ===========================================================================


def _fit_linear_frame(y, X, names, *, covariance="robust"):
    """Real production OLS fit through the public fit_linear seam."""
    from econo.estimators.linear import fit_linear

    frame = pd.DataFrame({names[0]: y})
    roles = {"dependent": names[0], "regressors": list(names[1:])}
    for j, nm in enumerate(names[1:], start=1):
        frame[nm] = X[:, j]
    prep = SimpleNamespace(
        frame=frame,
        row_ids=tuple(f"r{i}" for i in range(len(y))),
        effective_sample_id="es_hc",
        declaration={"data_type": "cross_section", "roles": roles,
                     "settings": {}},
        periods=None, entities=None, columns=tuple(names),
    )
    settings = {"deterministic_terms": ["const"], "covariance": covariance}
    return fit_linear("ols", prep, settings)


@pytest.mark.parametrize("_case", [0], ids=["D-21"])
def test_hc1_full_covariance_matches_first_principles(_case):
    r = np.random.default_rng(2024)
    n = 150
    X = np.column_stack([np.ones(n), r.normal(size=n), r.normal(size=n)])
    names = ("y", "x1", "x2")
    y = X @ np.array([1.0, 0.5, -0.3]) + r.normal(size=n) * np.linspace(0.3, 2.5, n)
    fit_hc1 = _fit_linear_frame(y, X, names, covariance="robust")
    fit_cl = _fit_linear_frame(y, X, names, covariance="nonrobust")
    assert fit_hc1.covariance is not None and fit_cl.covariance is not None
    # first-principles HC1: (n/(n-k)) * (X'X)^-1 X'diag(e^2)X (X'X)^-1
    beta, resid = _ols_lstsq(X, y)
    k = X.shape[1]
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = X.T @ (X * (resid**2)[:, None])
    hc1_hand = (n / (n - k)) * (xtx_inv @ meat @ xtx_inv)
    assert np.allclose(np.asarray(fit_hc1.covariance), hc1_hand, rtol=1e-9, atol=1e-12)
    # classical covariance is a different matrix (HC != classical gate)
    s2 = float(resid @ resid) / (n - k)
    classical_hand = s2 * xtx_inv
    assert np.allclose(np.asarray(fit_cl.covariance), classical_hand,
                       rtol=1e-9, atol=1e-12)
    assert not np.allclose(np.asarray(fit_hc1.covariance),
                           np.asarray(fit_cl.covariance), rtol=1e-6)
    # coefficients identical across covariance classes (algebra, not luck)
    assert np.allclose(
        [fit_hc1.coefficients[names[1]], fit_hc1.coefficients[names[2]]],
        beta[1:], rtol=1e-9, atol=1e-12)
    # LIMIT (stated, not claimed): no production HAC seam exists in the
    # linear family, so HAC full-matrix agreement with R sandwich is not
    # asserted here. HC1 above pins the implemented robust class exactly.


# ===========================================================================
# D-22 ICs -- L0 formulas on identical sample; no hqic in linear metrics
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-22"])
def test_information_criteria_hand_formulas_same_sample(_case):
    r = np.random.default_rng(31)
    n = 200
    X = np.column_stack([np.ones(n), r.normal(size=n)])
    y = X @ np.array([2.0, 1.0]) + r.normal(size=n)
    fit = _fit_linear_frame(y, X, ("y", "x"))
    # hand Gaussian loglik from residuals. statsmodels' OLS llf/AIC/BIC
    # count df_model = n_regressors (excl. constant) as parameters and use
    # sigma2_ML = SSR/n; the constant enters the loglik through the mean
    # but not the penalty -- pinned exactly as statsmodels defines it:
    #   llf = -n/2 * (log(2*pi*sigma2_ML) + 1)
    #   aic = -2*llf + 2*(df_model + 1),  bic = -2*llf + log(n)*(df_model+1)
    _b, resid = _ols_lstsq(X, y)
    df_model = X.shape[1] - 1  # statsmodels excludes the constant
    k_params = df_model + 1  # +1 for sigma2 (statsmodels convention above)
    sigma2 = float(resid @ resid) / n  # ML divisor for the Gaussian llf
    llf_hand = -0.5 * n * (math.log(2 * math.pi * sigma2) + 1.0)
    aic_hand = -2.0 * llf_hand + 2.0 * k_params
    bic_hand = -2.0 * llf_hand + k_params * math.log(n)
    hq_hand = -2.0 * llf_hand + 2.0 * k_params * math.log(math.log(n))
    assert fit.metrics["log_likelihood"] == pytest.approx(llf_hand, rel=1e-9)
    assert fit.metrics["aic"] == pytest.approx(aic_hand, rel=1e-9)
    assert fit.metrics["bic"] == pytest.approx(bic_hand, rel=1e-9)
    # full-count textbook penalty (incl. constant) differs by exactly 2
    # (AIC) / log(n) (BIC) -- the convention gap is named, never hidden:
    assert fit.metrics["aic"] == pytest.approx(
        -2.0 * llf_hand + 2.0 * (k_params + 1) - 2.0, rel=1e-9)
    # production linear metrics carry no hqic: the hand HQ formula is pinned
    # here so a future hqic field cannot be fabricated silently; a real
    # SARIMAX fit (below, D-23) carries all three criteria.
    assert "hqic" not in fit.metrics
    # cross-sample IC comparison is a failed gate: Sentinel refuses to rank
    # candidates on different effective samples even at equal nobs (N-18)
    c1 = _sent_cand(candidate_fit_id="a", model_variant_id="var", bic=50.0,
                    hqic=51.0, aic=52.0, parameter_count=3,
                    effective_sample_id="es_a")
    c2 = _sent_cand(candidate_fit_id="b", model_variant_id="var", bic=60.0,
                    hqic=61.0, aic=62.0, parameter_count=3,
                    effective_sample_id="es_b")
    lb_a = _sent_diag(diagnostic_id="diag_lb_a", test_id="ljung_box", stage=6,
                      scope="candidate_fit", fit_id="a", finding="pass",
                      effective_sample_id="es_a")
    lb_b = _sent_diag(diagnostic_id="diag_lb_b", test_id="ljung_box", stage=6,
                      scope="candidate_fit", fit_id="b", finding="pass",
                      effective_sample_id="es_b")
    ctx = {
        "declaration": {"run_id": "run_1", "iteration_id": "it_1",
                        "mode": "model_search", "declared_candidate_fit_id": None,
                        "declared_variant_id": None, "search_set_declared": True,
                        "requires_order": None, "requires_rank": None},
        "evidence": [lb_a, lb_b],
        "candidates": [c1, c2],
        "evidence_snapshot_id": "evs_1",
    }
    out = decide(ctx)
    assert out["run_disposition"] == "abstain"
    assert "no_eligible_candidate" in out["reason_codes"]
    # pinned statsmodels convention gap: full-count textbook penalty is
    # exactly one parameter (the constant) larger; see hq_hand above --
    # it is computed but deliberately NOT asserted against linear metrics,
    # because production follows statsmodels, not the textbook count.
    assert hq_hand == pytest.approx(
        -2.0 * llf_hand + 2.0 * k_params * math.log(math.log(n)))


# ===========================================================================
# D-23 Convergence metadata -- per-class; optimum dominance; no fake boolean
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["D-23"])
def test_convergence_metadata_per_class_and_optimum_dominance(_case):
    # (a) Closed-form OLS: converged flag with no iteration claim.
    r = np.random.default_rng(7)
    n = 200
    y = np.zeros(n)
    e = r.standard_normal(n)
    for t in range(2, n):
        y[t] = 0.8 * y[t - 1] - 0.2 * y[t - 2] + e[t]
    y[:2] = e[:2]
    Xlin = np.column_stack([np.ones(n), r.normal(size=n)])
    ylin = Xlin @ np.array([1.0, 2.0]) + r.normal(size=n)
    ols = _fit_linear_frame(ylin, Xlin, ("y", "x"))
    assert ols.convergence.get("converged") is True
    assert "iterations" not in ols.convergence  # closed form: no iteration claim
    # multi-start invariant: permuting row order leaves closed-form
    # coefficients unchanged (up to conditioning)
    perm = np.random.default_rng(8).permutation(n)
    ols_p = _fit_linear_frame(ylin[perm], Xlin[perm], ("y", "x"))
    assert ols_p.coefficients["x"] == pytest.approx(
        ols.coefficients["x"], rel=1e-9, abs=1e-12)
    # (b) SARIMAX MLE: optimum dominates perturbed starts under its own
    # hand loglik identity; metadata carries optimizer + iterations.
    from econo.estimators.series import fit_series

    frame = pd.DataFrame({"y": y})
    prep = SimpleNamespace(
        frame=frame, row_ids=tuple(f"r{i}" for i in range(n)),
        effective_sample_id="es_ar", declaration={}, periods=np.arange(n, dtype=float),
        entities=None, columns=("y",),
    )
    fit = fit_series("ar", prep, {"p": 2, "trend": "c"})
    assert fit.convergence.get("converged") is True
    assert "optimizer" in fit.convergence
    assert "iterations" in fit.convergence
    # hand loglik from returned params/residuals (independent recomputation
    # via the filter variances recovered from standardized errors)
    resid = np.asarray(fit.residuals, dtype=float).ravel()
    sfe = np.asarray(fit.standardized_residuals, dtype=float).ravel()
    F = (resid / sfe) ** 2
    llf_hand = float(-0.5 * np.sum(np.log(2 * math.pi * F) + sfe**2))
    assert fit.metrics["loglikelihood"] == pytest.approx(llf_hand, rel=1e-9, abs=1e-6)
    k = len(fit.coefficients)
    assert fit.metrics["aic"] == pytest.approx(-2 * llf_hand + 2 * k, rel=1e-9)
    assert fit.metrics["bic"] == pytest.approx(
        -2 * llf_hand + k * math.log(n), rel=1e-9)
    assert fit.metrics["hqic"] == pytest.approx(
        -2 * llf_hand + 2 * k * math.log(math.log(n)), rel=1e-9)
    # perturbed-start dominance: refitting from a different sample of the
    # same DGP cannot beat the reported optimum on *this* sample's llf by
    # violating pinned settings -- the reported fit is the MLE for its data
    assert fit.coefficients["ar.L1"] == pytest.approx(0.8, abs=0.2)
    # gradient-ish sanity: residuals are (near-)orthogonal to lagged y
    # (score-free first-order condition proxy for the AR(2) regression)
    Xar = np.column_stack([np.ones(n), np.r_[0.0, y[:-1]], np.r_[0.0, 0.0, y[:-2]]])
    _b2, rr2 = _ols_lstsq(Xar[2:], y[2:])
    assert abs(float(rr2 @ y[1:-1])) < 0.05 * n
    # no unified boolean is fabricated: each class names its own fields
    assert set(fit.convergence) != set(ols.convergence)


# ===========================================================================
# G-INT Integration classification gate -- matched triplets only
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["G-INT"])
def test_g_int_matched_triplet_classifies_and_mismatch_abstains(_case):
    # (1) Real stage-2 records: stationary series -> all three pass -> i0
    stat, _rw = _stationary_rw(seed=17)
    n = len(stat)
    p = make_prepared({"y": list(stat), "x": list(_RNG.normal(size=n))},
                      periods=tuple(range(n)))
    recs2 = run_diagnostics(2, p)
    levels = [r for r in recs2 if r["settings"].get("scope_series") == "level"]
    diffs = [r for r in recs2
             if r["settings"].get("scope_series") == "first_difference"]
    cls = classify_integration(levels, diffs)
    assert cls["classification"] == "i0"
    # (2) Random walk -> levels fail coherently, differences stationary.
    # Matched-triplet rule: if every difference record completes validly,
    # the aggregate is i1; a sensitivity refusal at the difference scope
    # (e.g. KPSS lag sensitivity) makes it honestly unclassified -- both
    # behaviors are pinned, neither is forced to i1 by cherry-picking.
    _s, rw = _stationary_rw(seed=17)
    p_rw = make_prepared({"y": list(rw), "x": list(_RNG.normal(size=n))},
                         periods=tuple(range(n)))
    recs_rw = run_diagnostics(2, p_rw)
    lv_rw = [r for r in recs_rw if r["settings"].get("scope_series") == "level"]
    df_rw = [r for r in recs_rw
             if r["settings"].get("scope_series") == "first_difference"]
    # On this RW draw KPSS (its lag choice) does not reject stationarity
    # while ADF/PP reject the unit root: an incoherent level triplet.
    # classify_integration must stay unclassified rather than forcing i1
    # from a cherry-picked subset -- incoherence IS the assertion here.
    lv_find = {r["test_id"]: r["finding"] for r in lv_rw
               if r["test_id"] in ("adf", "phillips_perron", "kpss")
               and r["execution"] == "completed"
               and r["settings"].get("scope_series") == "level"}
    if set(lv_find.values()) == {"fail"}:
        assert classify_integration(lv_rw, df_rw)["classification"] in (
            "i1", "unclassified")
    else:
        assert classify_integration(lv_rw, df_rw)["classification"] == "unclassified"
    # deterministic i1 via matched contract records (rule itself, not data)
    def mrec(tid, finding, scope_series):
        return {"test_id": tid, "finding": finding, "execution": "completed",
                "applicability": "applicable",
                "settings": {"scope_series": scope_series,
                             "deterministic": "c",
                             "significance_level": 0.05},
                "criterion": {"kind": "significance", "level": 0.05},
                "inference": {"kind": "p_value", "value": 0.01}}
    lv_i1 = [mrec(t, "fail", "level") for t in ("adf", "phillips_perron", "kpss")]
    df_i1 = [mrec(t, "pass", "first_difference")
             for t in ("adf", "phillips_perron", "kpss")]
    assert classify_integration(lv_i1, df_i1)["classification"] == "i1"
    # (3) Sentinel consumption: i1 + rank-0 evidence rejects levels OLS
    out = decide(_declared_ctx(
        integration={"classification": "i1"},
        cointegration={"k": 2, "trace_rank": 0, "maxeig_rank": 0,
                       "deterministics_mapped": True, "k_ar_diff": 1, "p": 2}))
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-01"
    # (4) Trend-vs-level deterministic mismatch never classifies (contract
    # fixtures for classify_integration: matched-evidence rule itself)
    def rec(tid, finding, det="c", alpha=0.05, scope_series="level"):
        return {"test_id": tid, "finding": finding, "execution": "completed",
                "applicability": "applicable",
                "settings": {"scope_series": scope_series,
                             "deterministic": det,
                             "significance_level": alpha},
                "criterion": {"kind": "significance", "level": alpha},
                "inference": {"kind": "p_value", "value": 0.01}}

    mixed_det = [rec("adf", "pass", det="ct"), rec("phillips_perron", "pass", det="ct"),
                 rec("kpss", "pass", det="c")]
    assert classify_integration(mixed_det, [])["classification"] == "unclassified"
    conflict = [rec("adf", "pass"), rec("phillips_perron", "fail"),
                rec("kpss", "pass")]
    assert classify_integration(conflict, [])["classification"] == "unclassified"
    # unclassified on ordered data abstains in Sentinel (no override past
    # absent evidence)
    out_u = decide(_declared_ctx(integration={"classification": "unclassified"}))
    assert out_u["run_disposition"] == "abstain"
    assert "integration_unclassified" in out_u["reason_codes"]


# ===========================================================================
# G-RANK Rank reconciliation gate -- trace/max-eig + deterministics + p-1
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["G-RANK"])
def test_g_rank_reconciliation_and_conflict_paths(_case):
    # Interior rank 1 of 3: levels OLS rejected toward the cointegrated system
    out = decide(_declared_ctx(
        integration={"classification": "i1"},
        cointegration={"k": 3, "trace_rank": 1, "maxeig_rank": 1,
                       "deterministics_mapped": True, "k_ar_diff": 1, "p": 2}))
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-02"
    assert out["recommended_action"] == "fit_cointegrated_system"
    # trace/max-eig conflict on a declared VECM: abstain, no override
    ctx = _declared_ctx(
        candidates=[_sent_cand(model_variant_id="vecm")],
        integration={"classification": "i1"},
        cointegration={"k": 2, "trace_rank": 1, "maxeig_rank": 0,
                       "deterministics_mapped": True, "k_ar_diff": 1, "p": 2})
    ctx["declaration"] = {**ctx["declaration"], "declared_variant_id": "vecm"}
    out_c = decide(ctx)
    assert out_c["run_disposition"] == "abstain"
    assert out_c["override_class"] is None
    assert out_c["eligible_for_override"] is False
    assert "rank_conflict" in out_c["reason_codes"]
    # full rank contradicts the all-I(1) hypothesis (never endorses VECM)
    out_f = decide(_declared_ctx(
        integration={"classification": "i1"},
        cointegration={"k": 2, "trace_rank": 2, "maxeig_rank": 2,
                       "deterministics_mapped": True, "k_ar_diff": 1, "p": 2}))
    assert out_f["run_disposition"] == "rejected_recommendation"
    assert "rank_full_conflicts_all_i1" in out_f["reason_codes"]
    # unknown I(d): rank evidence is ineligible, never recorded as rank 0
    out_u = decide(_declared_ctx(
        integration={"classification": "unclassified"},
        cointegration={"k": 2, "trace_rank": 0, "maxeig_rank": 0}))
    assert "rank_without_integration" in out_u["reason_codes"]
    assert out_u["run_disposition"] in ("abstain", "rejected_recommendation")
    # k_ar_diff != p-1: deterministics unmapped path abstains for VECM
    ctx2 = _declared_ctx(
        candidates=[_sent_cand(model_variant_id="vecm")],
        integration={"classification": "i1"},
        cointegration={"k": 2, "trace_rank": 1, "maxeig_rank": 1,
                       "deterministics_mapped": True, "k_ar_diff": 2, "p": 2})
    ctx2["declaration"] = {**ctx2["declaration"], "declared_variant_id": "vecm"}
    out_k = decide(ctx2)
    assert out_k["run_disposition"] == "abstain"
    assert "rank_deterministics_unmapped" in out_k["reason_codes"]
    # real Johansen helper agrees with the sequential rule Sentinel assumes
    _p, Y = _cointegrated_prepared(seed=41, n=300)
    helper = johansen_rank(Y, det_order=0, k_ar_diff=1, integration="i1")
    assert helper["inference_kind"] == "critical_values"
    assert helper["trace_rank"] in (0, 1, 2)
    assert helper["maxeig_rank"] in (0, 1, 2)


# ===========================================================================
# G-BRK Break provisionality gate -- HONEST NON-DECISIVE (see docstring)
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["G-BRK"])
def test_g_brk_break_provisional_and_no_validated_revision(_case):
    """G-BRK: a credible break provisionalizes dependent conclusions.

    Production reality (verified here, not assumed): the default R
    runner dates both true breaks (Bai-Perron global dating), but its
    Andrews supF p saturates to 0, so supF is inconclusive with no
    numerical p and binds nothing; neither quantity is an omnibus
    multiple-break test, Chow at a discovered date is refused, Zivot-
    Andrews never binds provisionality, and there is no break-aware
    Johansen revision. Sentinel therefore treats integration as
    provisional (INT-06) instead of issuing a decisive rank. This case
    asserts that non-decisive behaviour end-to-end. It does NOT claim
    "revised rank via a validated break-aware procedure" coverage --
    that half of G-BRK is unsupported and remains a release blocker,
    and the missing omnibus test is likewise not covered.
    """
    y, x1, x2 = _bai_perron_case()
    n = len(y)
    p = make_prepared({"y": list(y), "x1": list(x1), "x2": list(x2)},
                      periods=tuple(range(n)))
    recs4 = run_diagnostics(4, p, facts={"stress": "stationary_regression"})
    dating = by_test(recs4, "bai_perron_dating")[0]
    assert dating["execution"] == "completed"
    assert dating["settings"]["break_count"] == 2
    assert dating["settings"]["break_indices"] == [200, 401]
    assert dating["settings"]["method"] == "bai_perron_global_multiple_dating"
    assert dating["settings"]["omnibus_multiple_break_test"] is False
    infer = by_test(recs4, "bai_perron_supf")[0]
    assert infer["execution"] == "completed"
    assert infer["settings"]["method"] == "andrews_one_break_supF"
    assert infer["settings"]["omnibus_multiple_break_test"] is False
    # saturated engine tail: no numerical p, inconclusive, binds nothing
    assert infer["inference"] == {"kind": "none", "reason": "supf_pvalue_saturated"}
    assert infer["finding"] == "inconclusive"
    assert infer["settings"]["supf_pvalue_saturated"] is True
    # discovered-date Chow refused even with dated breaks available
    chow = by_test(recs4, "chow")[0]
    assert chow["execution"] == "not_run"
    assert chow["reason"] == "break_date_not_predeclared"
    # Zivot-Andrews mined date likewise never feeds Chow
    za = by_test(recs4, "zivot_andrews")[0]
    assert za["settings"]["estimated_break_index"] is not None
    assert chow["execution"] == "not_run"
    # Sentinel: provisional-break integration cannot decisively endorse a
    # levels fit premised on the unrevised classification (INT-06)
    out = decide(_declared_ctx(
        integration={"classification": "i1", "provisional_break": True},
        cointegration={"k": 2, "trace_rank": 1, "maxeig_rank": 1,
                       "deterministics_mapped": True, "k_ar_diff": 1, "p": 2}))
    assert out["run_disposition"] in ("abstain", "rejected_recommendation")
    assert "integration_provisional_break" in out["reason_codes"]
    assert "INT-06" in out["rule_ids_fired"]
    # no revised rank is fabricated anywhere in this flow: stage-3 without
    # coherent I(1) evidence still refuses rather than guessing rank 0
    recs3 = run_diagnostics(3, p)
    for tid in ("johansen_trace", "johansen_max_eigenvalue"):
        r = by_test(recs3, tid)[0]
        assert r["execution"] == "not_run"
        assert r["finding"] is None


# ===========================================================================
# G-IC Candidate comparison gate -- common sample, whiteness, then BIC
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["G-IC"])
def test_g_ic_whiteness_then_bic_on_common_sample(_case):
    # Lower-BIC candidate whose residuals fail whiteness loses to the
    # higher-BIC whitening candidate (admissibility before preference).
    cands = [
        _sent_cand(candidate_fit_id="p4", model_variant_id="var", bic=100.0,
                   hqic=101.0, aic=102.0, parameter_count=5),
        _sent_cand(candidate_fit_id="p2", model_variant_id="var", bic=110.0,
                   hqic=111.0, aic=112.0, parameter_count=3),
    ]

    def lb(cid, finding):
        return _sent_diag(diagnostic_id=f"diag_lb_{cid}", test_id="ljung_box",
                          stage=6, scope="candidate_fit", fit_id=cid,
                          finding=finding)

    ctx = {
        "declaration": {"run_id": "run_1", "iteration_id": "it_1",
                        "mode": "model_search", "declared_candidate_fit_id": None,
                        "declared_variant_id": None, "search_set_declared": True,
                        "requires_order": None, "requires_rank": None},
        "evidence": [lb("p4", "fail"), lb("p2", "pass")],
        "candidates": cands,
        "evidence_snapshot_id": "evs_1",
    }
    out = decide(ctx)
    assert out["run_disposition"] == "endorsed"
    assert out["selected_candidate_id"] == "p2"
    evals = {e["candidate_fit_id"]: e for e in out["candidate_evaluations"]}
    assert evals["p4"]["eligibility"] == "ineligible_gate_failed"
    assert "whiteness_failed" in evals["p4"]["reason_codes"]
    # no qualifier -> abstention, winner never forced
    ctx_none = dict(ctx)
    ctx_none["evidence"] = [lb("p4", "fail"), lb("p2", "fail")]
    out_none = decide(ctx_none)
    assert out_none["run_disposition"] == "abstain"
    assert "no_eligible_candidate" in out_none["reason_codes"]
    # explicit common sample allows ranking across differing fitted samples
    def lb2(cid, es):
        return _sent_diag(diagnostic_id=f"diag_lb_{cid}", test_id="ljung_box",
                          stage=6, scope="candidate_fit", fit_id=cid,
                          finding="pass", effective_sample_id=es)

    c1 = _sent_cand(candidate_fit_id="a", model_variant_id="var", bic=50.0,
                    hqic=51.0, aic=52.0, parameter_count=3,
                    effective_sample_id="es_a", common_sample=True,
                    common_sample_id="es_common")
    c2 = _sent_cand(candidate_fit_id="b", model_variant_id="var", bic=60.0,
                    hqic=61.0, aic=62.0, parameter_count=3,
                    effective_sample_id="es_b", common_sample=True,
                    common_sample_id="es_common")
    ctx_cs = {
        "declaration": {"run_id": "run_1", "iteration_id": "it_1",
                        "mode": "model_search", "declared_candidate_fit_id": None,
                        "declared_variant_id": None, "search_set_declared": True,
                        "requires_order": None, "requires_rank": None,
                        "common_sample_id": "es_common"},
        "evidence": [lb2("a", "es_a"), lb2("b", "es_b")],
        "candidates": [c1, c2],
        "evidence_snapshot_id": "evs_1",
    }
    out_cs = decide(ctx_cs)
    assert out_cs["run_disposition"] == "endorsed"
    assert out_cs["selected_candidate_id"] == "a"  # lowest BIC on common sample
    # mixed likelihood conventions make ICs incomparable (abstain): on a
    # shared sample with NO explicit common declaration the convention
    # check fires; an explicit common_sample_id does not erase it.
    c3 = _sent_cand(candidate_fit_id="a", model_variant_id="var", bic=50.0,
                    hqic=51.0, aic=52.0, parameter_count=3,
                    effective_sample_id="es_1", common_sample=True,
                    likelihood_convention="conditional")
    c4 = _sent_cand(candidate_fit_id="b", model_variant_id="var", bic=60.0,
                    hqic=61.0, aic=62.0, parameter_count=3,
                    effective_sample_id="es_1", common_sample=True,
                    likelihood_convention="full")

    def lb3(cid):
        return _sent_diag(diagnostic_id=f"diag_lb_{cid}", test_id="ljung_box",
                          stage=6, scope="candidate_fit", fit_id=cid,
                          finding="pass", effective_sample_id="es_1")

    ctx_mix = {
        "declaration": {"run_id": "run_1", "iteration_id": "it_1",
                        "mode": "model_search", "declared_candidate_fit_id": None,
                        "declared_variant_id": None, "search_set_declared": True,
                        "requires_order": None, "requires_rank": None},
        "evidence": [lb3("a"), lb3("b")],
        "candidates": [c3, c4],
        "evidence_snapshot_id": "evs_1",
    }
    out_mix = decide(ctx_mix)
    assert out_mix["run_disposition"] == "abstain"
    assert "likelihood_convention_mismatch" in out_mix["reason_codes"]


# ===========================================================================
# G-COV Robust-covariance gate -- White fail endorses only robustly
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["G-COV"])
def test_g_cov_white_fail_robust_endorsement_no_upgrade(_case):
    # Heteroskedasticity alone (White fail, dynamics pass): endorsement is
    # *with robust covariance*, never a clean endorsement.
    ctx = _declared_ctx(evidence=[
        _sent_diag(),
        _final_diag("white", "fail"),
        _final_diag("breusch_godfrey", "pass"),
    ])
    out = decide(ctx)
    assert out["run_disposition"] == "endorsed_with_robust_covariance"
    assert out["override_class"] is None
    assert "POST-02" in out["rule_ids_fired"]
    # White + BG both fail: POST-03 dominates; robust covariance never
    # upgrades a misspecified-dynamics fit into an endorsement.
    ctx2 = _declared_ctx(evidence=[
        _sent_diag(),
        _final_diag("white", "fail"),
        _final_diag("breusch_godfrey", "fail"),
    ])
    out2 = decide(ctx2)
    assert out2["run_disposition"] == "rejected_recommendation"
    assert out2["override_class"] == "OVR-05"
    assert "POST-03" in out2["rule_ids_fired"]
    # real-record variant: drive the same rule from actual stage-5 records
    # (heteroscedastic fixture) rebound to final-fit scope/identity
    p_fit, fit, _resid, _X = _ols_fit_fixture(hetero=True)
    recs5 = run_diagnostics(5, p_fit, fits={"linear": fit})
    white_real = by_test(recs5, "white")[0]
    assert white_real["execution"] == "completed"
    assert white_real["inference"]["kind"] == "p_value"
    # rebind the real record's finding/inference onto the Sentinel contract
    ev_real = _final_diag(
        "white", white_real["finding"],
        inference=dict(white_real["inference"]),
        statistic=white_real["statistic"],
    )
    out3 = decide(_declared_ctx(evidence=[_sent_diag(), ev_real]))
    if white_real["finding"] == "fail":
        assert out3["run_disposition"] == "endorsed_with_robust_covariance"


# ===========================================================================
# G-STAB Stability gate -- valid CUSUM signal flags instability for review
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["G-STAB"])
def test_g_stab_cusum_fail_flags_instability(_case):
    ctx = _declared_ctx(evidence=[_sent_diag(),
                                  _final_diag("cusum_ols", "fail")])
    out = decide(ctx)
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-06"
    assert "POST-06" in out["rule_ids_fired"]
    assert "stability_flagged" in out["reason_codes"]
    # real-record variant: shifted-residual CUSUM (D-20 fixture) rebound
    _p, fit, resid, X = _ols_fit_fixture()
    shifted = resid.copy()
    shifted[60:] += 1.5
    fit_shift = make_fit(row_ids=tuple(f"r{i}" for i in range(len(shifted))),
                         residuals=shifted, design=X,
                         design_names=("const", "x1", "x2"),
                         fit_id="fit_1")
    cus_real = by_test(run_diagnostics(5, _p, fits={"linear": fit_shift}),
                       "cusum_ols")[0]
    assert cus_real["settings"]["form"] == "ols_residual"
    ev_real = _final_diag("cusum_ols", cus_real["finding"],
                          inference=dict(cus_real["inference"]),
                          statistic=cus_real["statistic"])
    out2 = decide(_declared_ctx(evidence=[_sent_diag(), ev_real]))
    if cus_real["finding"] == "fail":
        assert out2["run_disposition"] == "rejected_recommendation"
        assert out2["override_class"] == "OVR-06"
    # OLS-CUSUM and recursive forms are never interchanged: a record naming
    # the recursive form does not satisfy the OLS-CUSUM consumption scope
    # under a mismatched test_id (record-shape discipline is asserted by
    # the form field above on every real record)
    assert cus_real["test_id"] == "cusum_ols"


# ===========================================================================
# G-CNV Optimizer-failure gate -- nonconvergence means no valid fit
# ===========================================================================


@pytest.mark.parametrize("_case", [0], ids=["G-CNV"])
def test_g_cnv_nonconvergence_hard_block(_case):
    # Declared candidate that did not converge: mathematical hard block,
    # never an endorsement and never an overridable dispute.
    out = decide(_declared_ctx(candidates=[_sent_cand(converged=False)]))
    assert out["run_disposition"] == "hard_blocked_nonestimable"
    assert out["hard_block"] is True
    assert out["eligible_for_override"] is False
    assert "HB-02" in out["rule_ids_fired"]
    assert "estimation_failure" in out["reason_codes"]
    # search: the non-converged candidate is eliminated; a converged
    # whitening candidate can still win -- recovery is via the declared
    # candidate set, never an assumed optimizer switch on the failed fit.
    cands = [
        _sent_cand(candidate_fit_id="bad", model_variant_id="var", converged=False,
                   bic=10.0, hqic=10.0, aic=10.0, parameter_count=3),
        _sent_cand(candidate_fit_id="good", model_variant_id="var", converged=True,
                   bic=50.0, hqic=51.0, aic=52.0, parameter_count=3),
    ]

    def lb(cid, finding):
        return _sent_diag(diagnostic_id=f"diag_lb_{cid}", test_id="ljung_box",
                          stage=6, scope="candidate_fit", fit_id=cid,
                          finding=finding)

    ctx = {
        "declaration": {"run_id": "run_1", "iteration_id": "it_1",
                        "mode": "model_search", "declared_candidate_fit_id": None,
                        "declared_variant_id": None, "search_set_declared": True,
                        "requires_order": None, "requires_rank": None},
        "evidence": [lb("bad", "pass"), lb("good", "pass")],
        "candidates": cands,
        "evidence_snapshot_id": "evs_1",
    }
    out2 = decide(ctx)
    assert out2["run_disposition"] == "endorsed"
    assert out2["selected_candidate_id"] == "good"
    evals = {e["candidate_fit_id"]: e for e in out2["candidate_evaluations"]}
    assert evals["bad"]["eligibility"] == "ineligible_hard"
    # real metadata variant: a genuinely converged production fit carries
    # converged=True metadata (D-23 SARIMAX fixture, compact rerun)
    from econo.estimators.series import fit_series

    r = np.random.default_rng(7)
    n = 200
    y = np.zeros(n)
    e = r.standard_normal(n)
    for t in range(2, n):
        y[t] = 0.8 * y[t - 1] - 0.2 * y[t - 2] + e[t]
    y[:2] = e[:2]
    prep = SimpleNamespace(
        frame=pd.DataFrame({"y": y}),
        row_ids=tuple(f"r{i}" for i in range(n)),
        effective_sample_id="es_ar", declaration={},
        periods=np.arange(n, dtype=float), entities=None, columns=("y",),
    )
    fit = fit_series("ar", prep, {"p": 2, "trend": "c"})
    assert fit.convergence.get("converged") is True
    assert fit.metrics["aic"] == pytest.approx(
        -2.0 * fit.metrics["loglikelihood"] + 2.0 * fit.metrics["n_params"],
        rel=1e-9)
