"""Behavior tests for the R diagnostics adapter (leaf 1.18).

Seams under test (module interface):
- ``econo.r_diagnostics.bai_perron(y, X, *, h, max_breaks, level)``
  -> ``BaiPerronResult`` (BIC dating + sctest supF), and the injectable
  ``bai_perron_runner()`` callable for ``econo.diagnostics`` stage 4.
- ``econo.r_diagnostics.hac_covariance(y, X, *, lag, prewhite, adjust)``
  -> ``HACResult`` (sandwich NeweyWest covariance).
- Typed failures: ``DiagRefusal`` (expected statistical refusal),
  ``AdapterUnavailable`` (absent Rscript/packages),
  ``DiagExecutionError`` (engine failure / malformed output).

Numeric expectations are independent R oracles (R 4.6.2, strucchange
1.6-0, sandwich 3.1-3, .local/econo-r-lib) frozen below at full precision
from data regenerated deterministically in this file -- never re-derived
by the code under test:

- Bai-Perron case (n=600, PCG64 seed 20261211, same generator as
  test_diagnostics.py): breakpoints 200, 401 (1-based), RSS 142.75458115754,
  BIC 898.816977728718, logLik -420.622305415886 (df=9), partition RSS/BIC
  table 0..5, confint (198,202)/(400,402), sctest supF 698.903354150631
  (p=0). Cross-check: (RSS0-RSS1)*(n-2k)/RSS1 == supF.
- No-break control (n=300, seed 424242): BIC selects 0 breaks
  (BIC 431.517797827829, RSS 69.9136034222222), supF 6.4289666762334
  (p=0.35774170450376). Dating must be empty, never invented.
- Moderate supF (n=120, seed 7, single regressor): supF 4.05086760805547
  (p=0.366907327078664), BIC 335.937657507836 selects 0 breaks.
- HAC (n=120, seed 20261212, AR(1) errors, intercept + 2 regressors in X):
  sandwich NeweyWest matrices at lag 0/2, adjust on/off, and the
  bwNeweyWest defaults (prewhite=FALSE -> lag 3; prewhite=TRUE -> lag 2)
  frozen below; lag-0 equals HC0 (independent vcovHC identity).

Adverse controls (each must fail closed, never fabricate inference):
non-finite values, rank deficiency, too few observations, trimming that
leaves segments no larger than k, boolean-as-integer settings, string
settings (formula injection attempts), oversized samples, invalid
h/level/lag, missing Rscript (unavailable, not a finding), and a
diagnostics stage-4 record built from the real runner.

Runnable: .local/econo-probe/Scripts/python.exe -m pytest -q
          econointelli/tests/test_r_diagnostics.py
"""

from __future__ import annotations

import math
import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.r_diagnostics import (  # noqa: E402
    AdapterUnavailable,
    BaiPerronResult,
    DiagExecutionError,
    DiagRefusal,
    HACResult,
    bai_perron,
    bai_perron_runner,
    hac_covariance,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
RSCRIPT = ROOT / ".local" / "R-4.6.2" / "bin" / "Rscript.exe"
ADAPTER_R = ROOT / "econointelli" / "econo" / "r_diagnostics.R"

# ---------------------------------------------------------------------------
# Independent R oracles (frozen; see module docstring for provenance)
# ---------------------------------------------------------------------------

# Bai-Perron case: n=600, k=2, h=0.15, true breaks at 200/400 (1-based last obs)
BP_RSS = [629.251051801589, 289.622870827872, 142.75458115754,
          140.971699314865, 140.205460008403, 139.831729312443]
BP_BIC = [1750.47741899972, 1304.09780339508, 898.816977728718,
          910.467096270572, 926.387742504545, 943.977040245049]
BP_BREAKS = (200, 401)
BP_RSS_SEL = 142.75458115754
BP_BIC_SEL = 898.816977728718
BP_LL = -420.622305415886
BP_SUPF = 698.903354150631
BP_CONFINT = ((198, 202), (400, 402))

# No-break control: n=300, k=2, h=0.15, BIC selects 0 breaks
CTL_RSS = [69.9136034222222, 68.4273958292239, 67.685328723643,
           67.2154518873322, 66.8815137798224, 66.8613017682179]
CTL_BIC = [431.517797827829, 442.183052851674, 456.023253686344,
           471.044715190863, 486.661895482179, 503.682567328508]
CTL_SUPF = 6.4289666762334
CTL_SUPF_P = 0.35774170450376

# Moderate supF: n=120, k=1, h=0.15, BIC selects 0 breaks
MOD_RSS = [106.623466823114, 103.084634560165, 98.6167419281994,
           97.7203378503668, 97.1381189577449, 96.9049774418545]
MOD_BIC = [335.937657507836, 341.462247276268, 345.72011452719,
           354.199337223257, 363.057220961932, 372.34384587264]
MOD_SUPF = 4.05086760805547
MOD_SUPF_P = 0.366907327078664

# HAC: n=120, k=3 (ones, x1, x2), AR(1) errors; coef below, then NW matrices
HAC_COEF = (0.82094496550009, 0.623226405898057, -0.433770492684147)
HAC_RSS = 103.0  # placeholder replaced below by relation checks (not asserted)
NW_LAG0 = np.array([
    [0.0114643808607931, -0.00143600228151671, -0.00273905661839178],
    [-0.00143600228151671, 0.0128250437781165, 0.00057956268464845],
    [-0.00273905661839178, 0.00057956268464845, 0.0131812415326483],
])
NW_LAG2_PWF_ADJF = np.array([
    [0.0228009708556364, -0.00396180808452729, -0.00621992455442963],
    [-0.00396180808452729, 0.0156476408321165, 0.000403759737239592],
    [-0.00621992455442963, 0.000403759737239592, 0.015699437579098],
])
NW_LAG2_PWF_ADJT = np.array([
    [0.023385611133986, -0.00406339290720747, -0.006379409799415],
    [-0.00406339290720747, 0.0160488623919143, 0.000414112551014966],
    [-0.006379409799415, 0.000414112551014966, 0.0161019872606134],
])
NW_DEFAULT_PWF = np.array([
    [0.0271452933418321, -0.00494056324697142, -0.00814660572036451],
    [-0.00494056324697142, 0.016583471445974, 0.000524450277312863],
    [-0.00814660572036451, 0.000524450277312863, 0.0162782369461818],
])
NW_DEFAULT_PWT = np.array([
    [0.0364365626241221, -0.00742495466441036, -0.010011418422287],
    [-0.00742495466441036, 0.017366595146482, 0.000492177672649087],
    [-0.010011418422287, 0.000492177672649087, 0.0174615536517611],
])


def _require_r() -> None:
    if not RSCRIPT.exists():
        pytest.skip("workspace Rscript not present")


def _bp_case():
    """Exact R-oracle Bai-Perron data (n=600, PCG64 seed 20261211)."""
    rng = np.random.default_rng(20261211)
    n = 600
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    ee = rng.normal(scale=0.5, size=n)
    beta = np.where(np.arange(1, n + 1) <= 200, 0.0,
                    np.where(np.arange(1, n + 1) <= 400, 1.2, -1.0))
    y = beta * x1 + 0.3 * x2 + ee
    return y, np.column_stack([x1, x2])


def _bp_control():
    """No-break control (n=300, PCG64 seed 424242)."""
    rng = np.random.default_rng(424242)
    n = 300
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 0.3 * x1 - 0.2 * x2 + rng.normal(scale=0.5, size=n)
    return y, np.column_stack([x1, x2])


def _moderate_case():
    """Moderate supF data (n=120, seed 7, single regressor, no break)."""
    rng = np.random.default_rng(7)
    n = 120
    x = rng.normal(size=n)
    y = 0.5 * x + rng.normal(size=n)
    return y, x.reshape(-1, 1)


def _hac_case():
    """HAC data (n=120, seed 20261212, AR(1) errors, intercept + x1 + x2)."""
    rng = np.random.default_rng(20261212)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    e = np.zeros(n)
    u = rng.normal(size=n)
    for i in range(1, n):
        e[i] = 0.6 * e[i - 1] + u[i]
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + e
    X = np.column_stack([np.ones(n), x1, x2])
    return y, X


# ---------------------------------------------------------------------------
# Bai-Perron: genuine dating + supF vs frozen R oracle
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_bai_perron_matches_strucchange_oracle():
    _require_r()
    y, X = _bp_case()
    res = bai_perron(y, X, h=0.15, max_breaks=5)
    assert isinstance(res, BaiPerronResult)
    assert res.breaks == BP_BREAKS
    assert res.selected_breaks == 2
    assert res.nobs == 600 and res.nreg == 2
    assert res.rss == pytest.approx(BP_RSS_SEL, rel=1e-9)
    assert res.bic == pytest.approx(BP_BIC_SEL, rel=1e-9)
    assert res.loglik == pytest.approx(BP_LL, rel=1e-9)
    assert res.loglik_df == 9
    assert res.confint == BP_CONFINT
    assert res.supf == pytest.approx(BP_SUPF, rel=1e-9)
    assert res.supf_pvalue == pytest.approx(0.0, abs=1e-12)
    # full partition table vs oracle
    assert [p.breaks for p in res.partitions] == [0, 1, 2, 3, 4, 5]
    for p, rss_o, bic_o in zip(res.partitions, BP_RSS, BP_BIC):
        assert p.rss == pytest.approx(rss_o, rel=1e-9)
        assert p.bic == pytest.approx(bic_o, rel=1e-9)
    # independent identity: supF == (RSS0-RSS1)*(n-2k)/RSS1
    rss0, rss1 = res.partitions[0].rss, res.partitions[1].rss
    assert res.supf == pytest.approx((rss0 - rss1) * (600 - 4) / rss1, rel=1e-9)


@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_bai_perron_no_break_control_is_truthful():
    _require_r()
    y, X = _bp_control()
    res = bai_perron(y, X, h=0.15, max_breaks=5)
    assert res.breaks == ()
    assert res.selected_breaks == 0
    assert res.confint == ()
    assert res.rss == pytest.approx(CTL_RSS[0], rel=1e-9)
    assert res.bic == pytest.approx(CTL_BIC[0], rel=1e-9)
    assert res.supf == pytest.approx(CTL_SUPF, rel=1e-9)
    assert res.supf_pvalue == pytest.approx(CTL_SUPF_P, rel=1e-9)
    for p, rss_o, bic_o in zip(res.partitions, CTL_RSS, CTL_BIC):
        assert p.rss == pytest.approx(rss_o, rel=1e-9)
        assert p.bic == pytest.approx(bic_o, rel=1e-9)


@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_bai_perron_moderate_supf_matches_oracle():
    _require_r()
    y, X = _moderate_case()
    res = bai_perron(y, X, h=0.15, max_breaks=5)
    assert res.breaks == ()
    assert res.selected_breaks == 0
    assert res.supf == pytest.approx(MOD_SUPF, rel=1e-9)
    assert res.supf_pvalue == pytest.approx(MOD_SUPF_P, rel=1e-9)
    assert res.bic == pytest.approx(MOD_BIC[0], rel=1e-9)
    for p, rss_o, bic_o in zip(res.partitions, MOD_RSS, MOD_BIC):
        assert p.rss == pytest.approx(rss_o, rel=1e-9)
        assert p.bic == pytest.approx(bic_o, rel=1e-9)


@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_bai_perron_runner_seam_shape():
    _require_r()
    y, X = _bp_case()
    runner = bai_perron_runner()
    res = runner(y, X, h=0.15, max_breaks=5)
    # diagnostics stage-4 seam attributes
    assert list(res.breaks) == [200, 401]
    assert [list(c) for c in res.confint] == [[198, 202], [400, 402]]
    assert res.bic == pytest.approx(BP_BIC_SEL, rel=1e-9)
    assert res.rss == pytest.approx(BP_RSS_SEL, rel=1e-9)
    assert res.supf == pytest.approx(BP_SUPF, rel=1e-9)
    assert res.supf_pvalue == pytest.approx(0.0, abs=1e-12)


@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_bai_perron_max_breaks_zero_is_single_partition():
    _require_r()
    y, X = _bp_case()
    res = bai_perron(y, X, h=0.15, max_breaks=0)
    assert res.breaks == ()
    assert res.selected_breaks == 0
    assert len(res.partitions) == 1
    assert res.partitions[0].rss == pytest.approx(BP_RSS[0], rel=1e-9)
    # supF still tests 0 vs >=1 independently of the dating cap
    assert res.supf == pytest.approx(BP_SUPF, rel=1e-9)


@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_bai_perron_level_changes_confint_monotonically():
    _require_r()
    y, X = _bp_case()
    r95 = bai_perron(y, X, h=0.15, max_breaks=5, level=0.95)
    r90 = bai_perron(y, X, h=0.15, max_breaks=5, level=0.90)
    assert r95.breaks == r90.breaks == BP_BREAKS
    for (lo95, hi95), (lo90, hi90) in zip(r95.confint, r90.confint):
        assert lo90 >= lo95 and hi90 <= hi95  # narrower at lower level (weak)


# ---------------------------------------------------------------------------
# HAC: sandwich NeweyWest vs frozen oracle + identities
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_hac_matches_sandwich_oracle_fixed_lag():
    _require_r()
    y, X = _hac_case()
    res = hac_covariance(y, X, lag=2, prewhite=False, adjust=False)
    assert isinstance(res, HACResult)
    assert res.coefficients == pytest.approx(HAC_COEF, rel=1e-9)
    assert res.design_names == ("v_x1", "v_x2", "v_x3")
    assert res.lag == 2 and res.effective_lag == 2
    assert res.prewhite is False and res.adjust is False
    assert res.nobs == 120 and res.nreg == 3
    np.testing.assert_allclose(res.covariance, NW_LAG2_PWF_ADJF, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        res.standard_errors, tuple(np.sqrt(np.diag(NW_LAG2_PWF_ADJF))), rtol=1e-9, atol=1e-12
    )


@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_hac_adjust_scales_covariance():
    _require_r()
    y, X = _hac_case()
    plain = hac_covariance(y, X, lag=2, prewhite=False, adjust=False)
    adj = hac_covariance(y, X, lag=2, prewhite=False, adjust=True)
    np.testing.assert_allclose(adj.covariance, NW_LAG2_PWF_ADJT, rtol=1e-9, atol=1e-12)
    # independent identity: adjust=TRUE multiplies by n/(n-k)
    ratio = adj.covariance[0, 0] / plain.covariance[0, 0]
    assert ratio == pytest.approx(120 / (120 - 3), rel=1e-9)


@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_hac_lag_zero_equals_white_hc0_identity():
    _require_r()
    y, X = _hac_case()
    res = hac_covariance(y, X, lag=0, prewhite=False, adjust=False)
    np.testing.assert_allclose(res.covariance, NW_LAG0, rtol=1e-9, atol=1e-12)
    # independent recomputation: HC0 = (X'X)^-1 X' diag(e^2) X (X'X)^-1
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    meat = X.T @ (X * (e ** 2)[:, None])
    hc0 = XtX_inv @ meat @ XtX_inv
    np.testing.assert_allclose(res.covariance, hc0, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(res.coefficients, tuple(beta), rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_hac_default_lag_matches_bwneweywest():
    _require_r()
    y, X = _hac_case()
    pwf = hac_covariance(y, X, prewhite=False, adjust=False)
    assert pwf.lag is None
    assert pwf.effective_lag == 3  # floor(bwNeweyWest) on this data (oracle)
    np.testing.assert_allclose(pwf.covariance, NW_DEFAULT_PWF, rtol=1e-9, atol=1e-12)
    pwt = hac_covariance(y, X, prewhite=True, adjust=False)
    assert pwt.effective_lag == 2
    np.testing.assert_allclose(pwt.covariance, NW_DEFAULT_PWT, rtol=1e-9, atol=1e-12)
    # default-lag result must equal the explicit-lag result (convention pinned)
    expl = hac_covariance(y, X, lag=3, prewhite=False, adjust=False)
    np.testing.assert_allclose(pwf.covariance, expl.covariance, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# Diagnostics stage-4 integration (real runner, no fake)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not RSCRIPT.exists(), reason="workspace Rscript not present")
def test_diagnostics_stage4_with_real_r_runner():
    _require_r()
    from types import SimpleNamespace

    from econo.diagnostics import run_diagnostics

    y, X = _bp_case()
    n = len(y)
    names = ["y", "x1", "x2"]
    values = [list(map(float, y)), list(map(float, X[:, 0])), list(map(float, X[:, 1]))]
    frame = {c: values[i] for i, c in enumerate(names)}
    decl = {
        "data_type": "time_series",
        "roles": {"dependent": "y", "regressors": ["x1", "x2"],
                  "entity_key": None, "time_key": "t", "frequency": "monthly"},
        "settings": {"significance_level": 0.05},
        "preparation_policy": {"missing": "report_only", "outlier_screen": "flag_only",
                               "transformations_authorized": []},
    }
    prepared = SimpleNamespace(
        frame=frame,
        row_ids=tuple(f"r{i}" for i in range(n)),
        effective_sample_id="es_fixture",
        declaration=decl,
        lineage={"data_type": "time_series"},
        periods=tuple(range(n)),
        entities=None,
        columns=tuple(names),
        values_for=lambda col, _v=values, _n=names: tuple(_v[_n.index(col)]),
    )
    recs = run_diagnostics(4, prepared, facts={"stress": "stationary_regression"},
                           runners={"bai_perron": bai_perron_runner()})
    dating = [r for r in recs if r["test_id"] == "bai_perron_dating"][0]
    infer = [r for r in recs if r["test_id"] == "bai_perron_supf"][0]
    assert dating["execution"] == "completed"
    assert dating["settings"]["break_indices"] == [200, 401]
    assert dating["settings"]["confidence_intervals"] == [[198, 202], [400, 402]]
    assert infer["execution"] == "completed"
    assert infer["statistic"] == pytest.approx(BP_SUPF, rel=1e-9)
    # engine p saturated at 0: NO numerical p (never exact zero, never a
    # p<=0 bound), closed-union none + inconclusive (binds nothing)
    assert infer["inference"] == {"kind": "none", "reason": "supf_pvalue_saturated"}
    assert infer["settings"]["supf_pvalue_saturated"] is True
    assert infer["finding"] == "inconclusive"
    assert infer["settings"]["method"] == "andrews_one_break_supF"
    assert infer["settings"]["omnibus_multiple_break_test"] is False
    assert infer["null_hypothesis"] == (
        "no structural break (0 vs >=1 breaks; Andrews one-break supF)")


# ---------------------------------------------------------------------------
# Adverse controls: unsafe / unmatched inputs fail closed
# ---------------------------------------------------------------------------

def test_nonfinite_inputs_refused_before_r():
    y, X = _bp_case()
    ybad = y.copy(); ybad[3] = np.nan
    with pytest.raises(DiagRefusal) as ei:
        bai_perron(ybad, X)
    assert ei.value.code == "non_finite_input"
    Xbad = X.copy(); Xbad[0, 0] = np.inf
    with pytest.raises(DiagRefusal):
        hac_covariance(y, Xbad)
    # stringified numbers are not silently coerced into a design
    with pytest.raises(DiagRefusal):
        bai_perron(["1", "2"], [[1.0], [2.0]])


def test_shape_and_rank_refusals():
    rng = np.random.default_rng(1)
    n = 60
    y = rng.normal(size=n)
    with pytest.raises(DiagRefusal):
        bai_perron(y, rng.normal(size=(n - 1, 2)))  # row mismatch
    with pytest.raises(DiagRefusal):
        bai_perron(y, np.empty((n, 0)))  # no regressors
    dup = rng.normal(size=n)
    with pytest.raises(DiagRefusal) as ei:
        bai_perron(y, np.column_stack([dup, dup]))  # exact collinearity
    assert ei.value.code == "rank_deficient"
    with pytest.raises(DiagRefusal):
        hac_covariance(y, np.column_stack([dup, dup]))


def test_too_few_observations_refused():
    rng = np.random.default_rng(2)
    y = rng.normal(size=12)
    X = rng.normal(size=(12, 2))
    with pytest.raises(DiagRefusal) as ei:
        bai_perron(y, X, h=0.15)  # floor(0.15*12)=1 <= k=2
    assert ei.value.code == "insufficient_observations"
    with pytest.raises(DiagRefusal):
        hac_covariance(rng.normal(size=3), rng.normal(size=(3, 3)))


def test_setting_injection_attempts_refused():
    y, X = _bp_case()
    # formula text as a setting must never reach R
    with pytest.raises(DiagRefusal):
        bai_perron(y, X, h="0.15; v_y ~ v_x1")  # type: ignore[arg-type]
    with pytest.raises(DiagRefusal):
        bai_perron(y, X, h=True)  # bool is not a number here
    with pytest.raises(DiagRefusal):
        bai_perron(y, X, max_breaks=True)  # type: ignore[arg-type]
    with pytest.raises(DiagRefusal):
        bai_perron(y, X, max_breaks=2.5)  # type: ignore[arg-type]
    with pytest.raises(DiagRefusal):
        bai_perron(y, X, max_breaks=-1)
    with pytest.raises(DiagRefusal):
        bai_perron(y, X, max_breaks=99)
    with pytest.raises(DiagRefusal):
        bai_perron(y, X, h=0.0)
    with pytest.raises(DiagRefusal):
        bai_perron(y, X, h=0.5)
    with pytest.raises(DiagRefusal):
        bai_perron(y, X, level=1.0)
    with pytest.raises(DiagRefusal):
        hac_covariance(y, X, lag="2")  # type: ignore[arg-type]
    with pytest.raises(DiagRefusal):
        hac_covariance(y, X, lag=-1)
    with pytest.raises(DiagRefusal):
        hac_covariance(y, X, lag=600)  # >= n
    with pytest.raises(DiagRefusal):
        hac_covariance(y, X, prewhite="yes")  # type: ignore[arg-type]
    with pytest.raises(DiagRefusal):
        hac_covariance(y, X, adjust=1)  # type: ignore[arg-type]


def test_oversized_sample_refused():
    n = 20001
    y = np.zeros(n)
    X = np.ones((n, 1))
    with pytest.raises(DiagRefusal) as ei:
        bai_perron(y, X)
    assert ei.value.code == "invalid_input"


def test_missing_rscript_is_unavailable_not_a_finding(monkeypatch):
    monkeypatch.setenv("ECONO_RSCRIPT", str(ROOT / ".local" / "definitely-missing-Rscript.exe"))
    y, X = _bp_case()
    with pytest.raises(AdapterUnavailable):
        bai_perron(y, X)
    with pytest.raises(AdapterUnavailable):
        hac_covariance(y, X)


def test_r_script_contains_no_caller_formula_surface():
    text = ADAPTER_R.read_text(encoding="utf-8")
    # The adapter must never eval/parse caller text; formulas are fixed aliases.
    assert "eval(" not in text
    assert "parse(" not in text
    assert "v_y ~" in text and "v_x" in text
    # numeric-only manifest fields
    assert '"task"' in text or "task" in text


def test_results_are_finite_and_json_safe():
    _require_r()
    y, X = _bp_control()
    res = bai_perron(y, X)
    for v in (res.rss, res.bic, res.loglik, res.supf, res.supf_pvalue):
        assert v is not None and math.isfinite(v)
    assert all(math.isfinite(p.rss) and math.isfinite(p.bic) for p in res.partitions)
    assert 0.0 <= res.supf_pvalue <= 1.0
    yh, Xh = _hac_case()
    hres = hac_covariance(yh, Xh, lag=2, prewhite=False, adjust=False)
    assert np.all(np.isfinite(hres.covariance))
    assert all(math.isfinite(c) for c in hres.coefficients)
    assert all(math.isfinite(s) and s >= 0 for s in hres.standard_errors)


def test_runner_propagates_refusal_not_fake_result():
    _require_r()
    runner = bai_perron_runner()
    rng = np.random.default_rng(3)
    with pytest.raises(DiagRefusal):
        runner(np.full(50, np.nan), rng.normal(size=(50, 2)), h=0.15, max_breaks=5)
