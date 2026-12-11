"""Behavior tests for the R-backed estimators seam (leaf 1.7).

Seams under test (module-interfaces.md, confirmed in PLAN wave 2):
- ``econo.estimators.r_bridge.fit_r(variant_id, prepared, settings=None)``
  -> ``FitResult`` for the four R-family variants ``tobit``,
  ``structural_vecm``, ``panel_var``, ``panel_logit_dynamic_cre``.
- Exceptions from ``econo.estimators.fit_contract``: ``FitRefusal``
  (expected statistical refusal), ``AdapterUnavailable`` (absent
  Rscript/packages), ``FitExecutionError`` (unexpected engine failure).

Numeric expectations are independent: analytic Tobit MLE values computed
in Python (normal-CDF likelihood via scipy-independent quadrature of the
closed-form density), reduced-form Sigma reconstruction identities for
SVEC (SR %*% t(SR) == Sigma), and DGP-recovery bounds. Wiring asserts
(aliases, row IDs, shapes) are additional, never the sole evidence.

Runnable: .local/econo-probe/Scripts/python.exe -m pytest -q
          econointelli/tests/test_r_bridge.py
(with PYTHONPATH=<workspace>/econointelli, or from workspace root.)
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.estimators.fit_contract import (  # noqa: E402
    AdapterUnavailable,
    FitExecutionError,
    FitRefusal,
    FitResult,
)
from econo.estimators.r_bridge import fit_r  # noqa: E402

from reference_runtime import find_rscript

ROOT = pathlib.Path(__file__).resolve().parents[2]
RSCRIPT = find_rscript(ROOT)
RLIB = ROOT / ".local" / "econo-r-lib"
ADAPTER_R = ROOT / "econointelli" / "econo" / "estimators" / "r_adapter.R"

R_ALIASES = {"tobit", "structural_vecm", "panel_var", "panel_logit_dynamic_cre"}


def _require_r() -> None:
    if RSCRIPT is None:
        pytest.skip("reference Rscript not present (set ECONO_RSCRIPT)")


def _prepared(frame: pd.DataFrame, declaration: dict, *, periods=None, entities=None):
    """Structurally valid Prepared fixture (no parser dependency)."""
    from econo.inputs import Prepared

    cols = tuple(frame.columns)
    values = tuple(tuple(row) for row in frame.itertuples(index=False, name=None))
    n = len(frame)
    return Prepared(
        frame=frame,
        row_ids=tuple(f"r{i}" for i in range(n)),
        effective_sample_id="es_test_" + str(abs(hash(json.dumps(declaration, sort_keys=True, default=str))) % 10**8),
        declaration=declaration,
        lineage={"data_type": declaration.get("data_type", "cross_section")},
        periods=tuple(range(n)) if periods is None else periods,
        entities=entities,
        _values=values,
        _columns=cols,
        _numeric_columns=frozenset(cols),
    )


def _xsection_decl(dep="y", regs=("x1", "x2"), censoring=None):
    roles = {
        "dependent": dep,
        "regressors": list(regs),
        "endogenous": [],
        "included_exogenous": [],
        "excluded_instruments": [],
        "entity_key": None,
        "time_key": None,
        "frequency": None,
    }
    if censoring is not None:
        roles["censoring"] = censoring
    return {
        "data_type": "cross_section",
        "model_variant_id": "tobit",
        "roles": roles,
        "settings": {"significance_level": 0.05, "deterministic_terms": ["constant"]},
        "preparation_policy": {
            "missing": "report_only",
            "outlier_screen": "flag_only",
            "transformations_authorized": [],
        },
    }


def _ts_decl(system=("a", "b", "c")):
    return {
        "data_type": "time_series",
        "model_variant_id": "structural_vecm",
        "roles": {
            "dependent": None,
            "regressors": [],
            "endogenous": list(system),
            "included_exogenous": [],
            "excluded_instruments": [],
            "entity_key": None,
            "time_key": "t",
            "frequency": "quarterly",
        },
        "settings": {"significance_level": 0.05, "deterministic_terms": ["constant"]},
        "preparation_policy": {
            "missing": "report_only",
            "outlier_screen": "flag_only",
            "transformations_authorized": [],
        },
    }


def _panel_decl(dep="y", regs=("x1",), system=None):
    return {
        "data_type": "panel",
        "model_variant_id": "panel_logit_dynamic_cre",
        "roles": {
            "dependent": dep,
            "regressors": list(regs),
            "endogenous": list(system) if system else [],
            "included_exogenous": [],
            "excluded_instruments": [],
            "entity_key": "id",
            "time_key": "t",
            "frequency": "monthly",
        },
        "settings": {"significance_level": 0.05, "deterministic_terms": ["constant"]},
        "preparation_policy": {
            "missing": "report_only",
            "outlier_screen": "flag_only",
            "transformations_authorized": [],
        },
    }


def _cointegrated_system(n=200, seed=99):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, 3))
    z = np.cumsum(e[:, 0])
    x1 = z + 0.5 * e[:, 1]
    x2 = 0.7 * z + 0.5 * e[:, 2]
    x3 = z + 0.3 * e[:, 1] + 0.4 * e[:, 2]
    return pd.DataFrame({"a": x1, "b": x2, "c": x3, "t": np.arange(n)})


def _tobit_dgp(n=400, seed=42):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    ystar = 0.5 + 1.2 * x1 - 0.8 * x2 + rng.standard_normal(n)
    y = np.maximum(ystar, 0.0)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _tobit_loglik(y, X, beta, sigma, left=None, right=None) -> float:
    """Independent closed-form Gaussian Tobit log-likelihood."""
    from math import erf, log, pi, sqrt

    mu = X @ beta
    ll = 0.0
    for yi, mui in zip(y, mu):
        z = (yi - mui) / sigma
        if left is not None and yi <= left:
            p = 0.5 * (1.0 + erf(((left - mui) / sigma) / sqrt(2.0)))
            ll += log(max(p, 1e-300))
        elif right is not None and yi >= right:
            p = 0.5 * (1.0 - erf(((right - mui) / sigma) / sqrt(2.0)))
            ll += log(max(p, 1e-300))
        else:
            ll += -0.5 * log(2 * pi) - log(sigma) - 0.5 * z * z
    return ll


# ---------------------------------------------------------------------------
# Routing / allowlist / refusal hygiene (no R needed for pure refusals)
# ---------------------------------------------------------------------------

def test_unsupported_variant_refused_without_substitute():
    _require_r()
    frame = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [0.1, 0.2, 0.3]})
    prep = _prepared(frame, _xsection_decl())
    for bad in ("ols", "panel_ardl_pmg", "bogus_variant", "", "TOBIT"):
        with pytest.raises(FitRefusal) as exc:
            fit_r(bad, prep)
        assert exc.value.code == "unsupported_variant"


def test_missing_rscript_is_unavailable_not_refusal():
    frame = _tobit_dgp(n=30)
    prep = _prepared(frame, _xsection_decl(censoring={"lower": 0.0}))
    saved = os.environ.get("ECONO_RSCRIPT")
    os.environ["ECONO_RSCRIPT"] = str(ROOT / "no-such" / "Rscript.exe")
    try:
        with pytest.raises(AdapterUnavailable) as exc:
            fit_r("tobit", prep)
        assert exc.value.code == "r_unavailable"
    finally:
        if saved is None:
            os.environ.pop("ECONO_RSCRIPT", None)
        else:
            os.environ["ECONO_RSCRIPT"] = saved


def test_settings_reject_wrong_types_and_unknown_keys():
    _require_r()
    frame = _tobit_dgp(n=60)
    prep = _prepared(frame, _xsection_decl(censoring={"lower": 0.0}))
    with pytest.raises((FitRefusal, FitExecutionError)):
        fit_r("tobit", prep, {"lower": "0"})  # string must not coerce
    with pytest.raises((FitRefusal, FitExecutionError)):
        fit_r("tobit", prep, {"unknown_setting": 1})
    with pytest.raises((FitRefusal, FitExecutionError)):
        fit_r("tobit", prep, {"significance_level": 0.05, "maxit": -3})


def test_invalid_prepared_shapes_refused():
    _require_r()
    # dependent missing from frame
    frame = pd.DataFrame({"x1": [1.0, 2.0], "x2": [3.0, 4.0]})
    prep = _prepared(frame, _xsection_decl())
    with pytest.raises(FitRefusal):
        fit_r("tobit", prep)
    # None cell in dependent (report_only sample reaches adapter)
    frame2 = _tobit_dgp(n=40)
    frame2.loc[3, "y"] = None
    prep2 = _prepared(frame2, _xsection_decl(censoring={"lower": 0.0}))
    with pytest.raises(FitRefusal) as exc:
        fit_r("tobit", prep2)
    assert exc.value.code == "incomplete_sample"


def test_column_names_never_leak_into_coefficients_or_errors():
    _require_r()
    frame = _tobit_dgp(n=200)
    frame = frame.rename(columns={"y": "secret_dep_name", "x1": "weird name ; rm", "x2": "x2"})
    decl = _xsection_decl(dep="secret_dep_name", regs=("weird name ; rm", "x2"), censoring={"lower": 0.0})
    fit = fit_r("tobit", _prepared(frame, decl))
    assert set(fit.coefficients) == {"(Intercept)", "regressor_1", "regressor_2", "Log(scale)"}
    blob = json.dumps(fit.summary())
    assert "secret_dep_name" not in blob
    assert "weird name" not in blob
    assert all(math.isfinite(v) for v in fit.coefficients.values())


# ---------------------------------------------------------------------------
# Tobit: genuine AER censored-normal fit, independent likelihood check
# ---------------------------------------------------------------------------

def test_tobit_matches_independent_mle():
    _require_r()
    frame = _tobit_dgp(n=400, seed=42)
    prep = _prepared(frame, _xsection_decl(censoring={"lower": 0.0}))
    fit = fit_r("tobit", prep)
    assert isinstance(fit, FitResult)
    assert fit.variant_id == "tobit"
    assert fit.engine.startswith("R:")
    assert "AER" in fit.engine
    assert fit.nobs == 400
    assert fit.row_ids == prep.row_ids
    assert fit.sample_id == prep.effective_sample_id
    beta = np.array([fit.coefficients["(Intercept)"], fit.coefficients["regressor_1"], fit.coefficients["regressor_2"]])
    log_scale = fit.coefficients["Log(scale)"]
    sigma = math.exp(log_scale)
    # DGP recovery (independent truth)
    assert abs(beta[0] - 0.5) < 0.15
    assert abs(beta[1] - 1.2) < 0.15
    assert abs(beta[2] + 0.8) < 0.15
    assert abs(sigma - 1.0) < 0.15
    # Independent likelihood at reported params must not be beaten at truth
    X = np.column_stack([np.ones(len(frame)), frame["x1"].to_numpy(), frame["x2"].to_numpy()])
    ll_fit = _tobit_loglik(frame["y"].to_numpy(), X, beta, sigma, left=0.0)
    ll_true = _tobit_loglik(frame["y"].to_numpy(), X, np.array([0.5, 1.2, -0.8]), 1.0, left=0.0)
    assert ll_fit >= ll_true - 1e-6
    assert "loglik" in fit.metrics and math.isfinite(fit.metrics["loglik"])
    assert abs(fit.metrics["loglik"] - ll_fit) < 1e-4
    assert fit.convergence.get("converged") is True
    # latent residuals: y - X beta on *every* row, censored rows included
    expected_resid = frame["y"].to_numpy() - X @ beta
    assert fit.residuals is not None and fit.residuals.shape == (400,)
    assert np.max(np.abs(fit.residuals - expected_resid)) < 1e-6
    assert fit.design is not None and fit.design.shape == (400, 3)
    assert fit.design_names == ("(Intercept)", "regressor_1", "regressor_2")
    assert fit.covariance is not None and fit.covariance.shape == (4, 4)
    se = math.sqrt(max(fit.covariance[1, 1], 0.0))
    assert abs(fit.standard_errors["regressor_1"] - se) < 1e-6
    assert all(math.isfinite(v) for v in fit.standard_errors.values())
    cens = frame["y"].to_numpy() <= 0.0
    assert cens.any() and (~cens).any()
    # finite JSON summary, no raw payloads
    s = fit.summary()
    json.dumps(s)
    assert s["model_variant_id"] == "tobit"
    assert s["nobs"] == 400


def test_tobit_two_sided_bounds_at_boundary_are_censored():
    _require_r()
    rng = np.random.default_rng(7)
    n = 300
    x1 = rng.standard_normal(n)
    ystar = 0.3 + 0.9 * x1 + rng.standard_normal(n)
    y = np.clip(ystar, 0.0, 2.0)
    frame = pd.DataFrame({"y": y, "x1": x1})
    decl = _xsection_decl(regs=("x1",), censoring={"lower": 0.0, "upper": 2.0})
    fit = fit_r("tobit", _prepared(frame, decl))
    beta = np.array([fit.coefficients["(Intercept)"], fit.coefficients["regressor_1"]])
    sigma = math.exp(fit.coefficients["Log(scale)"])
    X = np.column_stack([np.ones(n), x1])
    ll_fit = _tobit_loglik(y, X, beta, sigma, left=0.0, right=2.0)
    ll_true = _tobit_loglik(y, X, np.array([0.3, 0.9]), 1.0, left=0.0, right=2.0)
    assert ll_fit >= ll_true - 1e-6
    assert abs(fit.metrics["loglik"] - ll_fit) < 1e-4


def test_tobit_all_censored_is_refusal_not_substitute():
    _require_r()
    frame = pd.DataFrame({"y": np.zeros(50), "x1": np.random.default_rng(1).standard_normal(50)})
    prep = _prepared(frame, _xsection_decl(regs=("x1",), censoring={"lower": 0.0}))
    with pytest.raises(FitRefusal) as exc:
        fit_r("tobit", prep)
    assert exc.value.code in ("non_estimable", "censoring_degenerate")


def test_tobit_rank_deficient_refused():
    _require_r()
    rng = np.random.default_rng(5)
    n = 80
    x1 = rng.standard_normal(n)
    frame = pd.DataFrame({"y": np.maximum(0.5 + x1 + rng.standard_normal(n), 0.0), "x1": x1, "x2": 2.0 * x1})
    prep = _prepared(frame, _xsection_decl(censoring={"lower": 0.0}))
    with pytest.raises(FitRefusal):
        fit_r("tobit", prep)


def test_tobit_requires_declared_censoring():
    _require_r()
    frame = _tobit_dgp(n=80)
    prep = _prepared(frame, _xsection_decl())  # no censoring role
    with pytest.raises(FitRefusal):
        fit_r("tobit", prep)


# ---------------------------------------------------------------------------
# Structural VECM: vars::SVEC on urca ca.jo, seed-deterministic
# ---------------------------------------------------------------------------

def _svec_settings(**kw):
    base = {
        "lag_order": 2,
        "cointegration_rank": 1,
        "deterministic": "const",
        "sr_restrictions": [[1, 1, 1], [0, 1, 1], [0, 0, 1]],  # upper-triangular B (zeros below diag)
    }
    base.update(kw)
    return base


def test_structural_vecm_just_identified_recovers_sigma():
    _require_r()
    frame = _cointegrated_system()
    prep = _prepared(frame, _ts_decl(), periods=tuple(range(len(frame))))
    fit = fit_r("structural_vecm", prep, _svec_settings())
    assert fit.variant_id == "structural_vecm"
    assert "vars" in fit.engine and "urca" in fit.engine
    # fitted rows: levels t = K .. T-1 (0-based), K=2 -> rows 2..199
    assert fit.nobs == 198
    assert fit.row_ids == tuple(f"r{i}" for i in range(2, 200))
    assert fit.residuals is not None and fit.residuals.shape == (198, 3)
    assert np.all(np.isfinite(fit.residuals))
    # SR block: coefficient names sr_{i}{j}, restrictions are exact zeros
    assert fit.coefficients["sr_21"] == 0.0 and fit.coefficients["sr_31"] == 0.0 and fit.coefficients["sr_32"] == 0.0
    sr = np.array([[fit.coefficients[f"sr_{i}{j}"] for j in range(1, 4)] for i in range(1, 4)])
    sigma = fit.metrics["sigma_u"]
    sigma_arr = np.array(sigma)
    assert sigma_arr.shape == (3, 3)
    # independent identity: Sigma = SR SR' (B-model, A = I)
    assert np.max(np.abs(sigma_arr - sr @ sr.T)) < 1e-8
    # LR = Xi SR has rank <= K - r = 2 (singular), and respects structure
    lr = np.array(fit.metrics["lr_impact"])
    assert lr.shape == (3, 3)
    assert abs(np.linalg.det(lr)) < 1e-8
    assert fit.convergence.get("converged") is True
    assert fit.metrics.get("cointegration_rank") == 1
    assert fit.metrics.get("lag_order") == 2
    assert fit.metrics.get("deterministic") == "const"
    assert fit.metrics.get("identification") in ("just_identified", "over_identified")
    json.dumps(fit.summary())


def test_structural_vecm_seed_deterministic():
    _require_r()
    frame = _cointegrated_system()
    prep = _prepared(frame, _ts_decl(), periods=tuple(range(len(frame))))
    f1 = fit_r("structural_vecm", prep, _svec_settings(seed=1234))
    f2 = fit_r("structural_vecm", prep, _svec_settings(seed=1234))
    for k in f1.coefficients:
        assert f1.coefficients[k] == f2.coefficients[k]
    assert np.array_equal(np.array(f1.metrics["sigma_u"]), np.array(f2.metrics["sigma_u"]))


def test_structural_vecm_rank_zero_and_full_refused():
    _require_r()
    frame = _cointegrated_system()
    prep = _prepared(frame, _ts_decl(), periods=tuple(range(len(frame))))
    for rank in (0, 3):
        with pytest.raises(FitRefusal) as exc:
            fit_r("structural_vecm", prep, _svec_settings(cointegration_rank=rank))
        assert exc.value.code == "invalid_rank"


def test_structural_vecm_underidentified_refused():
    _require_r()
    frame = _cointegrated_system()
    prep = _prepared(frame, _ts_decl(), periods=tuple(range(len(frame))))
    # no restrictions at all: SVEC refuses identification
    with pytest.raises(FitRefusal):
        fit_r("structural_vecm", prep, _svec_settings(sr_restrictions=[[1, 1, 1]] * 3))


def test_structural_vecm_requires_consecutive_periods():
    _require_r()
    frame = _cointegrated_system(n=60)
    periods = list(range(60))
    periods[30] = 999  # gap: not consecutive
    prep = _prepared(frame, _ts_decl(), periods=tuple(periods))
    with pytest.raises(FitRefusal):
        fit_r("structural_vecm", prep, _svec_settings())


# ---------------------------------------------------------------------------
# Panel VAR: panelvar difference GMM, gap-aware fitted rows
# ---------------------------------------------------------------------------

def _panel_dgp(n_unit=40, T=12, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_unit):
        mu = rng.standard_normal(2)
        p1 = p2 = 0.0
        for t in range(T):
            e1, e2 = rng.standard_normal(2)
            y1 = mu[0] + 0.4 * p1 + 0.1 * p2 + e1
            y2 = mu[1] + 0.1 * p1 + 0.3 * p2 + e2
            rows.append({"id": f"u{i}", "t": t, "y1": y1, "y2": y2})
            p1, p2 = y1, y2
    return pd.DataFrame(rows)


def _pvar_decl(system=("y1", "y2")):
    decl = _panel_decl()
    decl["model_variant_id"] = "panel_var"
    decl["roles"]["endogenous"] = list(system)
    decl["roles"]["dependent"] = None
    decl["roles"]["regressors"] = []
    return decl


def _pvar_settings(**kw):
    base = {"lag_order": 1, "steps": "twostep", "collapse": True}
    base.update(kw)
    return base


def test_panel_var_balanced_recovers_persistence():
    _require_r()
    frame = _panel_dgp()
    periods = tuple(frame["t"].tolist())
    entities = tuple(frame["id"].tolist())
    prep = _prepared(frame, _pvar_decl(), periods=periods, entities=entities)
    fit = fit_r("panel_var", prep, _pvar_settings())
    assert fit.variant_id == "panel_var"
    assert "panelvar" in fit.engine
    # FD-GMM usable rows: t >= lag+1 = 2 within each unit
    expected = tuple(
        f"r{i}" for i in range(len(frame)) if frame["t"].iloc[i] >= 2
    )
    assert fit.row_ids == expected
    assert fit.nobs == len(expected)
    assert fit.residuals is not None and fit.residuals.shape == (fit.nobs, 2)
    assert np.all(np.isfinite(fit.residuals))
    # lag coefficient signs approximate DGP (0.4 / 0.3 diagonals)
    assert fit.coefficients["lag1_endogenous_1_to_endogenous_1"] > 0.0
    assert fit.coefficients["lag1_endogenous_2_to_endogenous_2"] > 0.0
    assert all(math.isfinite(v) for v in fit.coefficients.values())
    assert all(math.isfinite(v) for v in fit.standard_errors.values())
    assert fit.metrics.get("transformation") == "fd"
    assert fit.metrics.get("system_gmm") is False
    assert fit.metrics.get("n_instruments", 0) > 0
    assert fit.metrics.get("n_groups") == 40
    json.dumps(fit.summary())


def test_panel_var_gap_rows_excluded_exactly():
    _require_r()
    frame = _panel_dgp(n_unit=10, T=10, seed=3)
    keep_mask = ~(
        ((frame["id"] == "u0") & (frame["t"] == 4))
        | ((frame["id"] == "u1") & (frame["t"].isin([3, 4])))
    )
    frame = frame.loc[keep_mask].reset_index(drop=True)
    # recompute expected fitted rows by hand: within unit, consecutive triples (t-2,t-1,t)
    expected_idx = []
    by_id = {}
    for pos, (idx, row) in enumerate(frame.iterrows()):
        by_id.setdefault(row["id"], []).append((row["t"], pos))
    for _, lst in by_id.items():
        ts = [t for t, _ in lst]
        for j in range(2, len(ts)):
            if ts[j] - ts[j - 1] == 1 and ts[j - 1] - ts[j - 2] == 1:
                expected_idx.append(lst[j][1])
    expected = tuple(f"r{i}" for i in sorted(expected_idx))
    prep = _prepared(frame, _pvar_decl(), periods=tuple(frame["t"].tolist()), entities=tuple(frame["id"].tolist()))
    fit = fit_r("panel_var", prep, _pvar_settings())
    assert fit.row_ids == expected
    assert fit.residuals.shape == (len(expected), 2)
    assert np.all(np.isfinite(fit.residuals))


def test_panel_var_system_gmm_setting_refused():
    _require_r()
    frame = _panel_dgp(n_unit=8, T=8, seed=2)
    prep = _prepared(frame, _pvar_decl(), periods=tuple(frame["t"].tolist()), entities=tuple(frame["id"].tolist()))
    with pytest.raises(FitRefusal):
        fit_r("panel_var", prep, _pvar_settings(system_instruments=True))


# ---------------------------------------------------------------------------
# Dynamic CRE logit: lme4 glmer primitive, Wooldridge conditioning
# ---------------------------------------------------------------------------

def _cre_dgp(n_unit=80, T=8, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_unit):
        u = rng.normal(0, 0.7)
        x = rng.standard_normal(T)
        prev = int(rng.random() < 0.5)
        y0 = prev
        for t in range(T):
            eta = -0.3 + 0.6 * prev + 0.5 * x[t] + u
            p = 1.0 / (1.0 + math.exp(-eta))
            cur = int(rng.random() < p)
            rows.append({"id": f"u{i}", "t": t, "y": float(cur), "x1": float(x[t])})
            prev = cur
        # attach y0 + xbar via group values below (computed next)
    frame = pd.DataFrame(rows)
    frame["y0"] = frame.groupby("id")["y"].transform(lambda s: s.iloc[0]).astype(float)
    frame["xbar"] = frame.groupby("id")["x1"].transform("mean")
    return frame


def _cre_decl(regs=("x1",), dep="y"):
    decl = _panel_decl(dep=dep, regs=regs)
    decl["model_variant_id"] = "panel_logit_dynamic_cre"
    return decl


def test_panel_logit_cre_recovers_state_dependence():
    _require_r()
    frame = _cre_dgp()
    prep = _prepared(frame, _cre_decl(), periods=tuple(frame["t"].tolist()), entities=tuple(frame["id"].tolist()))
    fit = fit_r("panel_logit_dynamic_cre", prep)
    assert fit.variant_id == "panel_logit_dynamic_cre"
    assert "lme4" in fit.engine
    # fitted rows: t >= 1 (lagged outcome required), all units complete
    expected = tuple(f"r{i}" for i in range(len(frame)) if frame["t"].iloc[i] >= 1)
    assert fit.row_ids == expected
    assert fit.nobs == len(expected)
    assert fit.residuals is not None and fit.residuals.shape == (fit.nobs,)
    assert fit.standardized_residuals is not None
    assert fit.standardized_residuals.shape == (fit.nobs,)
    # true state dependence 0.6, covariate 0.5
    assert 0.2 < fit.coefficients["lagged_dependent"] < 1.1
    assert 0.2 < fit.coefficients["regressor_1"] < 0.9
    var_re = fit.metrics.get("random_intercept_variance")
    assert var_re is not None and 0.0 < var_re < 4.0
    assert fit.convergence.get("converged") is True
    assert "loglik" in fit.metrics and math.isfinite(fit.metrics["loglik"])
    s = fit.summary()
    json.dumps(s)
    # no column leakage
    blob = json.dumps(s)
    assert '"y0"' not in blob and "xbar" not in blob


def test_panel_logit_cre_requires_binary_outcome():
    _require_r()
    frame = _cre_dgp(n_unit=20, T=6, seed=4)
    frame.loc[frame.index[10], "y"] = 2.0
    prep = _prepared(frame, _cre_decl(), periods=tuple(frame["t"].tolist()), entities=tuple(frame["id"].tolist()))
    with pytest.raises(FitRefusal):
        fit_r("panel_logit_dynamic_cre", prep)


def test_panel_logit_cre_unbalanced_refused():
    _require_r()
    frame = _cre_dgp(n_unit=20, T=6, seed=4)
    frame = frame.loc[frame["id"] != "u3"].reset_index(drop=True)  # drop a whole unit -> unbalanced T
    frame = frame.loc[~((frame["id"] == "u5") & (frame["t"] == 2))].reset_index(drop=True)
    prep = _prepared(frame, _cre_decl(), periods=tuple(frame["t"].tolist()), entities=tuple(frame["id"].tolist()))
    with pytest.raises(FitRefusal):
        fit_r("panel_logit_dynamic_cre", prep)


def test_panel_logit_boundary_variance_refused():
    _require_r()
    # iid outcomes: no unit heterogeneity -> RE variance at boundary 0
    rng = np.random.default_rng(9)
    rows = []
    for i in range(30):
        for t in range(6):
            rows.append({"id": f"u{i}", "t": t, "y": float(rng.random() < 0.5), "x1": float(rng.standard_normal())})
    frame = pd.DataFrame(rows)
    prep = _prepared(frame, _cre_decl(), periods=tuple(frame["t"].tolist()), entities=tuple(frame["id"].tolist()))
    with pytest.raises(FitRefusal):
        fit_r("panel_logit_dynamic_cre", prep)


# ---------------------------------------------------------------------------
# Subprocess hygiene: fixed script, closed allowlist, env scrub, timeouts
# ---------------------------------------------------------------------------

def test_adapter_script_is_fixed_and_has_no_dynamic_eval_surfaces():
    src = ADAPTER_R.read_text(encoding="utf-8")
    for forbidden in ("eval(", "parse(text", "system(", "system2(", "shell(", "source(", "load("):
        assert forbidden not in src, f"dynamic surface present: {forbidden}"


def test_bridge_runs_only_allowlisted_script_and_scrubs_env(monkeypatch):
    _require_r()
    calls = {}

    class FakeProc:
        returncode = 0
        stdout = json.dumps({
            "status": "ok", "variant_id": "tobit",
            "coefficients": {"(Intercept)": 0.1, "regressor_1": 0.2, "Log(scale)": -0.1},
            "standard_errors": {"(Intercept)": 0.01, "regressor_1": 0.02, "Log(scale)": 0.03},
            "row_ids": [], "residuals": [], "design": [], "design_names": [],
            "covariance": [], "metrics": {"loglik": -1.0}, "convergence": {"converged": True},
            "warnings": [], "estimate_row_ids": [],
        }).encode()
        stderr = b""

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        calls["env"] = kwargs.get("env") or {}
        calls["timeout"] = kwargs.get("timeout")
        return FakeProc()

    import econo.estimators.r_bridge as rb

    monkeypatch.setattr(rb.subprocess, "run", fake_run)
    frame = _tobit_dgp(n=20)
    prep = _prepared(frame, _xsection_decl(censoring={"lower": 0.0}))
    with pytest.raises((FitExecutionError, FitRefusal)):
        # fake output has empty row_ids -> strict shape validation must refuse
        fit_r("tobit", prep)
    cmd = calls["cmd"]
    assert str(ADAPTER_R) in cmd
    assert any(str(RSCRIPT) in part for part in cmd)
    env = calls["env"]
    assert env.get("LC_ALL") == "C"
    assert "ECONO_RSCRIPT" not in env or env.get("ECONO_RSCRIPT")
    assert not any("KEY" in k or "TOKEN" in k for k in env)
    assert calls["timeout"] is not None and calls["timeout"] > 0


def test_engine_failure_maps_to_execution_error_without_leaking_stderr(monkeypatch):
    _require_r()

    class BadProc:
        returncode = 1
        stdout = b""
        stderr = b"Error in secret_column_name : boom /home/private/path"

    def fake_run(cmd, **kwargs):
        return BadProc()

    import econo.estimators.r_bridge as rb

    monkeypatch.setattr(rb.subprocess, "run", fake_run)
    frame = _tobit_dgp(n=20)
    prep = _prepared(frame, _xsection_decl(censoring={"lower": 0.0}))
    with pytest.raises(FitExecutionError) as exc:
        fit_r("tobit", prep)
    msg = str(exc.value)
    assert "secret_column_name" not in msg
    assert "private/path" not in msg


def test_timeout_maps_to_execution_error(monkeypatch):
    _require_r()

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))

    import econo.estimators.r_bridge as rb

    monkeypatch.setattr(rb.subprocess, "run", fake_run)
    frame = _tobit_dgp(n=20)
    prep = _prepared(frame, _xsection_decl(censoring={"lower": 0.0}))
    with pytest.raises(FitExecutionError) as exc:
        fit_r("tobit", prep)
    assert exc.value.code == "r_timeout"
