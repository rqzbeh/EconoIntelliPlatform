"""D-19b/D-21: genuine Bartlett HAC covariance + design hat values.

Seams under test:

- ``econo.design_diagnostics``: ``hat_values`` (stable QR diagonal, rank
  reported, no p-value, no volatility fields) and the Newey-West core
  (``hac_covariance_beta`` / ``newey_west_covariance`` /
  ``bw_newey_west``), replicating R ``sandwich::NeweyWest`` (3.1-3)
  exactly under pinned options.
- ``econo.estimators.linear.fit_linear("ols", ...)`` with
  ``covariance="hac"``: OLS on a declared contiguous ordered
  ``time_series`` sample only; cross-section/panel/gap/undeclared
  calendars and invalid kernel/lag/switch types are refused, never
  silently substituted (no HC, no classical, no bridging).

Oracles (no production-code-as-its-own-oracle):

- *L0 hand sandwich*: the Bartlett meat is rebuilt here from explicit
  lag cross-products of scores and the VAR(1) recolouring is rebuilt
  from an explicit OLS score regression -- independent of
  ``design_diagnostics`` internals except for the pinned conventions
  themselves.
- *L1 frozen R oracle*: the same sandwich 3.1-3 matrices frozen in
  ``test_r_diagnostics.py`` (n=120, seed 20261212 fixture).
- *Live R*: when the workspace Rscript + sandwich library are present,
  ``NeweyWest``/``bwNeweyWest`` are invoked on held-out data through
  ``econo.r_diagnostics.hac_covariance`` (the genuine R adapter) and
  compared entrywise; skipped (not passed) when R is absent.

Runnable: .local/econo-probe/Scripts/python.exe -m pytest -q \
          econointelli/tests/test_covariance_leverage.py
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.design_diagnostics import (  # noqa: E402
    DesignDiagnosticRefusal,
    bartlett_weights,
    bw_newey_west,
    hac_covariance_beta,
    hat_values,
    newey_west_covariance,
    resolve_hac_settings,
)
from econo.estimators.fit_contract import FitRefusal  # noqa: E402
from econo.estimators.linear import fit_linear  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
RSCRIPT = ROOT / ".local" / "R-4.6.2" / "bin" / "Rscript.exe"
HAVE_R = RSCRIPT.exists()


# ---------------------------------------------------------------------------
# Fixtures (deterministic; the n=120 case is the frozen R-oracle fixture)
# ---------------------------------------------------------------------------

def _hac_case(n=120, seed=20261212):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    e = np.zeros(n)
    u = rng.normal(size=n)
    for i in range(1, n):
        e[i] = 0.6 * e[i - 1] + u[i]
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + e
    X = np.column_stack([np.ones(n), x1, x2])
    return y, X


def _prepared(frame, *, data_type="time_series", periods=None, roles=None):
    n = len(frame)
    if roles is None:
        roles = {"dependent": "y", "regressors": ["x1", "x2"]}
    return SimpleNamespace(
        frame=frame,
        row_ids=tuple(f"r{i}" for i in range(n)),
        effective_sample_id="es_covlev",
        declaration={"model_variant_id": "ols", "data_type": data_type,
                     "roles": roles, "settings": {}},
        lineage={},
        periods=periods,
        entities=None,
        columns=tuple(frame.columns),
    )


def _ols_frame(y, X):
    return pd.DataFrame({"y": y, "x1": X[:, 1], "x2": X[:, 2]})


HAC_SETTINGS = {"deterministic_terms": ["const"], "covariance": "hac"}


# Frozen R sandwich 3.1-3 oracles (identical provenance to
# tests/test_r_diagnostics.py: n=120, seed 20261212, AR(1) errors).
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
    [-0.00406339290720747, 0.0160488623919143, 0.0004141126],
    [-0.006379409799415, 0.0004141126, 0.0161019872606134],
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


# ---------------------------------------------------------------------------
# L0 hand sandwich oracle (explicit sums; conventions pinned by R source)
# ---------------------------------------------------------------------------

def _hand_nw(y, X, *, lag, prewhite, adjust):
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    U = X * e[:, None]
    n_orig = n
    if prewhite:
        Ulag = U[:-1].copy()
        Ucur = U[1:].copy()
        B = np.linalg.lstsq(Ulag, Ucur, rcond=None)[0]  # [lag, eq]
        Uw = Ucur - Ulag @ B
        m = Uw.shape[0]
        S = np.zeros((k, k))
        for j in range(lag + 1):
            wj = 1.0 - j / (lag + 1.0)
            Gj = Uw[j:].T @ Uw[: m - j] if j else Uw.T @ Uw
            S = S + wj * Gj
        S = S + S.T - (Uw.T @ Uw)  # meatHAC symmetrisation: 2*sum - G0
        D = np.linalg.inv(np.eye(k) - B.T)  # R: solve(I - apply(ar,2:3,sum))
        S = D @ S @ D.T  # R: crossprod(t(D), S) %*% t(D)
        n_eff = m
    else:
        S = np.zeros((k, k))
        for j in range(lag + 1):
            wj = 1.0 - j / (lag + 1.0)
            Gj = U[j:].T @ U[: n - j] if j else U.T @ U
            S = S + wj * Gj
        S = S + S.T - (U.T @ U)
        n_eff = n
    if adjust:
        S = (n_orig / (n_orig - k)) * S
    xtx_inv = np.linalg.inv(X.T @ X)
    return xtx_inv @ S @ xtx_inv


def _hand_bw(U, X, *, prewhite):
    """Explicit bwNeweyWest replication (intercept weight 0 via const-1 col)."""
    if prewhite:
        B = np.linalg.lstsq(U[:-1], U[1:], rcond=None)[0]
        Uw = U[1:] - U[:-1] @ B
    else:
        Uw = U
    nn = Uw.shape[0]
    m = int(math.floor((3.0 if prewhite else 4.0) * (nn / 100.0) ** (2.0 / 9.0)))
    wvec = np.ones(U.shape[1])
    const_cols = np.all(X == 1.0, axis=0)
    if np.any(const_cols) and not np.all(const_cols):
        wvec[const_cols] = 0.0
    hw = Uw @ wvec
    sigma = [float(hw[j:] @ hw[: nn - j]) / nn if j else float(hw @ hw) / nn
             for j in range(m + 1)]
    s0 = sigma[0] + 2.0 * sum(sigma[1:])
    s1 = 2.0 * sum((j + 1) * sigma[j + 1] for j in range(m))
    return 1.1447 * ((s1 / s0) ** 2) ** (1.0 / 3.0) * (nn + (1 if prewhite else 0)) ** (1.0 / 3.0)


# ---------------------------------------------------------------------------
# D-21: Bartlett HAC vs L0 hand sandwich + frozen R oracle
# ---------------------------------------------------------------------------

def test_bartlett_weights_exact():
    assert bartlett_weights(0).tolist() == [1.0]
    assert bartlett_weights(2).tolist() == pytest.approx([1.0, 2 / 3, 1 / 3])
    assert bartlett_weights(3).tolist() == pytest.approx([1.0, 0.75, 0.5, 0.25])
    with pytest.raises(DesignDiagnosticRefusal):
        bartlett_weights(-1)
    with pytest.raises(DesignDiagnosticRefusal):
        bartlett_weights(True)  # bool is not an int here


@pytest.mark.parametrize("lag,prewhite,adjust,oracle", [
    (0, False, False, NW_LAG0),
    (2, False, False, NW_LAG2_PWF_ADJF),
    (2, False, True, NW_LAG2_PWF_ADJT),
    (2, True, False, NW_DEFAULT_PWT),
    (3, False, False, NW_DEFAULT_PWF),
])
def test_hac_matches_hand_sandwich_and_frozen_r_oracle(lag, prewhite, adjust, oracle):
    y, X = _hac_case()
    out = hac_covariance_beta(y, X, np.arange(len(y)),
                              settings={"lag": lag, "prewhite": prewhite,
                                        "adjust": adjust})
    hand = _hand_nw(y, X, lag=lag, prewhite=prewhite, adjust=adjust)
    np.testing.assert_allclose(out["covariance"], hand, rtol=1e-10, atol=1e-13)
    # frozen oracle is full-precision except two thawed entries in
    # NW_LAG2_PWF_ADJT (0.0004141126 / 0.0161019872606134 carry ~1e-7
    # relative thaw error); the live-R test below re-pins adjust=TRUE
    # against R itself at full precision.
    np.testing.assert_allclose(out["covariance"], oracle, rtol=2e-7, atol=1e-12)
    assert out["effective_lag"] == lag
    assert out["coefficients"] == pytest.approx(
        (0.82094496550009, 0.623226405898057, -0.433770492684147), rel=1e-9)
    # symmetric, finite, SEs are sqrt(diag)
    cov = out["covariance"]
    assert np.allclose(cov, cov.T, rtol=0, atol=1e-15)
    np.testing.assert_allclose(out["standard_errors"],
                               tuple(np.sqrt(np.diag(oracle))), rtol=1e-9)


def test_hac_newey_west_core_from_residuals_matches():
    y, X = _hac_case()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    settings = resolve_hac_settings({"lag": 2, "prewhite": True, "adjust": False}, n=len(y))
    cov = newey_west_covariance(resid, X, settings=settings)
    np.testing.assert_allclose(cov, NW_DEFAULT_PWT, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(cov, _hand_nw(y, X, lag=2, prewhite=True, adjust=False),
                               rtol=1e-10, atol=1e-13)


def test_hac_plugin_bandwidth_matches_bwneweywest():
    y, X = _hac_case()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    U = X * (y - X @ beta)[:, None]
    for prewhite, eff_expected in [(False, 3), (True, 2)]:
        hand_bw = _hand_bw(U, X, prewhite=prewhite)
        assert int(math.floor(hand_bw)) == eff_expected
        out = hac_covariance_beta(y, X, np.arange(len(y)),
                                  settings={"prewhite": prewhite, "adjust": False})
        assert out["effective_lag"] == eff_expected
        assert out["settings"]["lag_rule"] == "bwNeweyWest_plugin_floor"
        assert out["settings"]["requested_lag"] is None
        # unfloored helper agrees with the hand plug-in
        wvec = np.ones(X.shape[1]); wvec[0] = 0.0
        assert bw_newey_west(U, prewhite=prewhite, weights=wvec) == pytest.approx(hand_bw, rel=1e-12)


def test_hac_lag0_is_white_hc0_and_adjust_scales():
    y, X = _hac_case()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    hc0 = xtx_inv @ (X.T @ (X * (e ** 2)[:, None])) @ xtx_inv
    out0 = hac_covariance_beta(y, X, np.arange(len(y)),
                               settings={"lag": 0, "prewhite": False, "adjust": False})
    np.testing.assert_allclose(out0["covariance"], hc0, rtol=1e-12, atol=1e-15)
    out_adj = hac_covariance_beta(y, X, np.arange(len(y)),
                                  settings={"lag": 2, "prewhite": False, "adjust": True})
    out_plain = hac_covariance_beta(y, X, np.arange(len(y)),
                                    settings={"lag": 2, "prewhite": False, "adjust": False})
    ratio = out_adj["covariance"][0, 0] / out_plain["covariance"][0, 0]
    assert ratio == pytest.approx(len(y) / (len(y) - 3), rel=1e-12)


def test_hac_differs_from_hc1_and_classical_on_autocorrelated_errors():
    y, X = _hac_case()
    frame = _ols_frame(y, X)
    per = tuple(range(len(y)))
    hac = fit_linear("ols", _prepared(frame, periods=per),
                     {**HAC_SETTINGS, "hac_lag": 2, "hac_prewhite": False})
    hc1 = fit_linear("ols", _prepared(frame, periods=per),
                     {"deterministic_terms": ["const"], "covariance": "robust"})
    cl = fit_linear("ols", _prepared(frame, periods=per),
                    {"deterministic_terms": ["const"], "covariance": "nonrobust"})
    assert not np.allclose(hac.covariance, hc1.covariance, rtol=1e-6)
    assert not np.allclose(hac.covariance, cl.covariance, rtol=1e-6)
    # coefficients identical across covariance classes (algebra, not luck)
    for name in ("const", "x1", "x2"):
        assert hac.coefficients[name] == pytest.approx(hc1.coefficients[name], rel=1e-12)
        assert hac.coefficients[name] == pytest.approx(cl.coefficients[name], rel=1e-12)
    assert hac.metrics["covariance_type"] == "hac"
    assert hac.metrics["hac_kernel"] == "bartlett"
    assert hac.metrics["hac_lag"] == 2 and hac.metrics["hac_lag_requested"] == 2
    assert hac.metrics["hac_prewhite"] is False
    assert hac.metrics["hac_adjust"] is False
    # SEs in the public summary are the HAC SEs
    for name in ("const", "x1", "x2"):
        assert hac.summary()["standard_errors"][name] == pytest.approx(
            math.sqrt(hac.covariance[list(hac.coefficients).index(name),
                                     list(hac.coefficients).index(name)]), rel=1e-12)


# ---------------------------------------------------------------------------
# D-21 eligibility: refusals, never substitution
# ---------------------------------------------------------------------------

def test_hac_refusals_never_substitute():
    y, X = _hac_case()
    n = len(y)
    frame = _ols_frame(y, X)
    good_per = tuple(range(n))

    def code_of(prepared, settings, variant="ols"):
        with pytest.raises(FitRefusal) as ei:
            fit_linear(variant, prepared, settings)
        return ei.value.code

    # cross-section declaration
    assert code_of(_prepared(frame, data_type="cross_section", periods=good_per),
                   {**HAC_SETTINGS, "hac_lag": 2}) == "hac_not_time_series"
    # panel declaration
    assert code_of(_prepared(frame, data_type="panel", periods=good_per),
                   {**HAC_SETTINGS, "hac_lag": 2}) == "hac_not_time_series"
    # entity_key role on a time-series declaration (stacked panel)
    roles = {"dependent": "y", "regressors": ["x1", "x2"], "entity_key": "ent"}
    frame_e = frame.copy(); frame_e["ent"] = "a"
    assert code_of(_prepared(frame_e, periods=good_per, roles=roles),
                   {**HAC_SETTINGS, "hac_lag": 2}) == "hac_requires_single_series"
    # undeclared calendar
    assert code_of(_prepared(frame, periods=None),
                   {**HAC_SETTINGS, "hac_lag": 2}) == "hac_calendar_undeclared"
    # gapped calendar (missing period in the middle)
    gap_per = tuple(list(range(60)) + list(range(61, n + 1)))
    assert code_of(_prepared(frame, periods=gap_per),
                   {**HAC_SETTINGS, "hac_lag": 2}) == "hac_calendar_not_contiguous"
    # duplicated period
    dup_per = tuple(list(range(n - 1)) + [n - 2])
    assert code_of(_prepared(frame, periods=dup_per),
                   {**HAC_SETTINGS, "hac_lag": 2}) == "hac_calendar_not_contiguous"
    # reversed order
    assert code_of(_prepared(frame, periods=tuple(range(n - 1, -1, -1))),
                   {**HAC_SETTINGS, "hac_lag": 2}) == "hac_calendar_not_contiguous"
    # wrong kernel name: refused, never substituted
    assert code_of(_prepared(frame, periods=good_per),
                   {**HAC_SETTINGS, "hac_kernel": "parzen", "hac_lag": 2}) == "invalid_settings"
    assert code_of(_prepared(frame, periods=good_per),
                   {**HAC_SETTINGS, "hac_kernel": "Bartlett", "hac_lag": 2}) == "invalid_settings"
    # lag domain: string / bool / float / negative / >= n
    for bad in ["2", True, 2.0, -1, n]:
        assert code_of(_prepared(frame, periods=good_per),
                       {**HAC_SETTINGS, "hac_lag": bad}) == "invalid_settings", bad
    # non-bool switches
    for key in ("hac_prewhite", "hac_adjust"):
        assert code_of(_prepared(frame, periods=good_per),
                       {**HAC_SETTINGS, key: "yes"}) == "invalid_settings"
    # HAC options under a non-HAC covariance: refused, not ignored
    assert code_of(_prepared(frame, periods=good_per),
                   {"deterministic_terms": ["const"], "covariance": "robust",
                    "hac_lag": 2}) == "invalid_settings"
    # HAC on a non-OLS variant: refused at the settings gate
    assert code_of(_prepared(frame, periods=good_per),
                   {**HAC_SETTINGS, "hac_lag": 2}, variant="wls") == "invalid_settings"
    # unknown covariance names stay refused
    assert code_of(_prepared(frame, periods=good_per),
                   {"deterministic_terms": ["const"], "covariance": "newey"}) == "invalid_settings"


def test_hac_full_rank_and_size_gates():
    rng = np.random.default_rng(4)
    n = 60
    x = rng.normal(size=n)
    y = 1.0 + x + rng.normal(size=n)
    frame = pd.DataFrame({"y": y, "x": x, "xdup": x})
    prep = _prepared(frame, periods=tuple(range(n)),
                     roles={"dependent": "y", "regressors": ["x", "xdup"]})
    with pytest.raises(FitRefusal) as ei:
        fit_linear("ols", prep, {**HAC_SETTINGS, "hac_lag": 1})
    assert ei.value.code == "rank_deficient"
    # too few rows: n <= k + 5 gate from the OLS adapter fires first
    small_frame = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [0.1, 0.2, 0.3],
                                "x2": [0.3, 0.2, 0.1]})
    with pytest.raises(FitRefusal):
        fit_linear("ols", _prepared(small_frame, periods=(0, 1, 2)),
                   {**HAC_SETTINGS, "hac_lag": 1})
    # module-level: non-finite y refused before any calendar question
    ybad = y.copy(); ybad[0] = np.nan
    with pytest.raises(DesignDiagnosticRefusal) as ei2:
        hac_covariance_beta(ybad, np.column_stack([np.ones(n), x]),
                            np.arange(n), settings={"lag": 1})
    assert ei2.value.code == "non_finite_input"


def test_hac_module_settings_strictness():
    with pytest.raises(DesignDiagnosticRefusal) as ei:
        resolve_hac_settings({"kernel": "quadratic"}, n=100)
    assert ei.value.code == "invalid_settings"
    with pytest.raises(DesignDiagnosticRefusal):
        resolve_hac_settings({"lag": 1.5}, n=100)
    with pytest.raises(DesignDiagnosticRefusal):
        resolve_hac_settings({"bogus": 1}, n=100)
    # aliases agree/disagree handling
    s = resolve_hac_settings({"hac_kernel": "bartlett", "kernel": "bartlett",
                              "hac_lag": 3, "lag": 3}, n=100)
    assert s.lag == 3 and s.kernel == "bartlett"
    with pytest.raises(DesignDiagnosticRefusal):
        resolve_hac_settings({"hac_lag": 3, "lag": 4}, n=100)


# ---------------------------------------------------------------------------
# D-19b: hat values -- stable QR, rank reported, x-distance only
# ---------------------------------------------------------------------------

def test_hat_values_match_hand_diagonal_and_trace_identity():
    y, X = _hac_case()
    hat = hat_values(X)
    xtx_inv = np.linalg.inv(X.T @ X)
    hand = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    np.testing.assert_allclose(hat.values, hand, rtol=1e-10, atol=1e-12)
    assert hat.rank == X.shape[1] == 3
    assert hat.nobs == X.shape[0] and hat.nreg == 3
    assert hat.sum_hat == pytest.approx(3.0, abs=1e-9)  # trace(H) = rank
    assert np.all(hat.values >= 0.0) and np.all(hat.values <= 1.0)
    assert hat.max_hat == pytest.approx(float(np.max(hand)), rel=1e-12)


def test_hat_high_leverage_point_is_argmax():
    rng = np.random.default_rng(17)
    n = 80
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    X_aug = np.vstack([X, [1.0, 8.0, -6.0]])
    hat = hat_values(X_aug)
    assert int(np.argmax(hat.values)) == n
    hand = np.einsum("ij,jk,ik->i", X_aug, np.linalg.inv(X_aug.T @ X_aug), X_aug)
    np.testing.assert_allclose(hat.values, hand, rtol=1e-10, atol=1e-12)
    assert hat.sum_hat == pytest.approx(3.0, abs=1e-9)


def test_hat_values_carry_no_pvalue_and_no_volatility_fields():
    y, X = _hac_case()
    hat = hat_values(X)
    # x-distance only: the public object exposes exactly the named fields
    public = {name for name in dir(hat) if not name.startswith("_")}
    for forbidden in ("pvalue", "p_value", "statistic", "significance",
                      "leverage_effect", "engle_ng", "signbias", "news_impact",
                      "asymmetry", "volatility"):
        assert forbidden not in public
    payload = {"values": hat.values.tolist(), "rank": hat.rank,
               "nobs": hat.nobs, "nreg": hat.nreg,
               "max_hat": hat.max_hat, "sum_hat": hat.sum_hat}
    text = json.dumps(payload, allow_nan=False)
    for forbidden in ("p_value", "pvalue", "signbias", "volatility"):
        assert forbidden not in text
    # and it can never be read as D-19a evidence: no joint statistic / biases
    assert "joint_statistic" not in payload and "biases" not in payload


def test_hat_values_refuse_rank_deficient_and_nonfinite():
    with pytest.raises(DesignDiagnosticRefusal) as ei:
        hat_values(np.column_stack([[1.0, 1, 1], [2.0, 2, 2]]))
    assert ei.value.code == "rank_deficient"
    Xbad = np.ones((10, 2)); Xbad[3, 1] = np.nan
    with pytest.raises(DesignDiagnosticRefusal) as ei2:
        hat_values(Xbad)
    assert ei2.value.code == "non_finite_input"
    # 1-D input is a single regressor column, still well-defined
    h1 = hat_values(np.array([[1.0], [2.0], [3.0], [4.0]]))
    assert h1.rank == 1 and h1.sum_hat == pytest.approx(1.0, abs=1e-12)


def test_hat_values_invariant_to_column_scaling_and_permutation():
    y, X = _hac_case()
    base = hat_values(X)
    scaled = hat_values(X * np.array([1.0, 1000.0, 0.001]))
    np.testing.assert_allclose(scaled.values, base.values, rtol=1e-8, atol=1e-10)
    perm = np.random.default_rng(0).permutation(len(X))
    permed = hat_values(X[perm])
    np.testing.assert_allclose(permed.values, base.values[perm], rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# Live R comparison (sandwich 3.1-3 via the genuine adapter)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAVE_R, reason="workspace Rscript not present")
def test_hac_matches_live_r_sandwich_on_heldout_data():
    from econo.r_diagnostics import hac_covariance as r_hac

    rng = np.random.default_rng(777)
    n = 200
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    e = np.zeros(n)
    u = rng.normal(size=n)
    for i in range(1, n):
        e[i] = 0.5 * e[i - 1] + u[i]
    y = 0.5 - 1.0 * x1 + 0.8 * x2 + e * np.linspace(0.7, 1.4, n)
    X = np.column_stack([np.ones(n), x1, x2])
    periods = np.arange(500, 500 + n)

    for lag, prewhite, adjust in [(0, False, False), (1, False, True),
                                  (4, False, False), (3, True, False),
                                  (2, True, True)]:
        ours = hac_covariance_beta(y, X, periods,
                                   settings={"lag": lag, "prewhite": prewhite,
                                             "adjust": adjust})
        rres = r_hac(y, X, lag=lag, prewhite=prewhite, adjust=adjust)
        assert rres.effective_lag == lag == ours["effective_lag"]
        np.testing.assert_allclose(ours["covariance"], rres.covariance,
                                   rtol=1e-8, atol=1e-11)
        np.testing.assert_allclose(ours["coefficients"], rres.coefficients,
                                   rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(ours["standard_errors"], rres.standard_errors,
                                   rtol=1e-8, atol=1e-11)

    # plug-in bandwidth parity (bwNeweyWest), both prewhite modes
    for prewhite in (False, True):
        ours = hac_covariance_beta(y, X, periods,
                                   settings={"prewhite": prewhite, "adjust": False})
        rres = r_hac(y, X, prewhite=prewhite, adjust=False)
        assert ours["effective_lag"] == rres.effective_lag
        np.testing.assert_allclose(ours["covariance"], rres.covariance,
                                   rtol=1e-8, atol=1e-11)


@pytest.mark.skipif(not HAVE_R, reason="workspace Rscript not present")
def test_hat_values_match_r_lm_hatvalues_on_heldout_design():
    """R's lm hatvalues as an independent L1 check on the QR diagonal."""
    import subprocess
    import tempfile

    y, X = _hac_case(n=90, seed=4242)
    with tempfile.TemporaryDirectory(prefix="hat-") as td:
        td = pathlib.Path(td)
        data = td / "data.json"
        outp = td / "hat.json"
        data.write_text(json.dumps(
            {"data": [[float(y[i])] + [float(v) for v in X[i]] for i in range(len(y))]}),
            encoding="utf-8")
        script = td / "hat.R"
        script.write_text(
            "d <- jsonlite::fromJSON(commandArgs(trailingOnly=TRUE)[1])\n"
            "m <- as.matrix(d$data)\n"
            "df <- data.frame(v_y=m[,1], v_x1=m[,2], v_x2=m[,3], v_x3=m[,4])\n"
            "fit <- lm(v_y ~ v_x1 + v_x2 + v_x3 - 1, data=df)\n"
            "hv <- hatvalues(fit)\n"
            "jsonlite::write_json(list(hat=as.list(as.numeric(hv)), rank=fit$rank),"
            " commandArgs(trailingOnly=TRUE)[2], auto_unbox=TRUE, digits=NA)\n",
            encoding="utf-8")
        env = {"PATH": "C:\\Windows\\System32", "R_LIBS_USER": str(ROOT / ".local" / "econo-r-lib")}
        proc = subprocess.run([str(RSCRIPT), "--vanilla", str(script), str(data), str(outp)],
                              capture_output=True, timeout=120, env=env)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[:500]
        rec = json.loads(outp.read_text(encoding="utf-8"))
    ours = hat_values(X)
    np.testing.assert_allclose(ours.values, np.asarray(rec["hat"], dtype=float),
                               rtol=1e-9, atol=1e-12)
    assert ours.rank == int(rec["rank"]) == 3


def test_fit_linear_hac_public_summary_is_finite_and_jsonsafe():
    y, X = _hac_case()
    frame = _ols_frame(y, X)
    fit = fit_linear("ols", _prepared(frame, periods=tuple(range(len(y)))),
                     {**HAC_SETTINGS, "hac_lag": 2, "hac_prewhite": True})
    summary = fit.summary()
    text = json.dumps(summary, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text
    assert summary["metrics"]["covariance_type"] == "hac"
    assert summary["metrics"]["hac_kernel"] == "bartlett"
    assert all(math.isfinite(v) for v in summary["standard_errors"].values())
    # diagnostics stage-5 builder consumes this fit exactly as before:
    # residuals/design aligned to row_ids (the HAC fit changes only the
    # covariance, never the sample or the point estimates).
    from econo.diagnostics import run_diagnostics

    pdiag = SimpleNamespace(
        frame={"y": y.tolist(), "x1": X[:, 1].tolist(), "x2": X[:, 2].tolist()},
        row_ids=tuple(f"r{i}" for i in range(len(y))),
        effective_sample_id="es_covlev",
        declaration={"data_type": "time_series",
                     "roles": {"dependent": "y", "regressors": ["x1", "x2"],
                               "entity_key": None, "time_key": "t",
                               "frequency": "monthly"},
                     "settings": {"significance_level": 0.05}},
        lineage={},
        periods=tuple(range(len(y))),
        entities=None,
        columns=("y", "x1", "x2"),
        values_for=lambda col: tuple(frame[col]),
    )
    recs = run_diagnostics(5, pdiag, fits={"linear": fit})
    vif = [r for r in recs if r["test_id"] == "variance_inflation"][0]
    assert vif["execution"] == "completed"
    assert "hat" not in json.dumps(vif).lower().replace("threshold", "")
