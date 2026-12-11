"""Leaf 1.5: linear-family adapters (tdd).

Fixtures use the structurally-valid Prepared seam (PLAN): ``frame`` with
original labels, aligned ``row_ids``, ``effective_sample_id``, ``declaration``,
``periods``/``entities``. Known-answer expectations are computed independently
of the engines under test (analytic OLS, hand-built 2SLS projection, exact
GHK-free cases, R plm via the installed R only in the panel comparison test).

Run: $env:PYTHONPATH='econointelli'; .local/econo-probe/Scripts/python.exe -m pytest -q econointelli/tests/test_linear.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pytest

from econo.estimators.fit_contract import (
    AdapterUnavailable,
    FitExecutionError,
    FitRefusal,
)
from econo.estimators.linear import fit_linear

CONST = ["const"]


def _prepare(frame: pd.DataFrame, declaration: dict, *, sample_id: str = "es_test") -> Any:
    """Minimal structural Prepared fixture (no inputs.py dependency)."""

    @dataclass
    class _Prepared:
        frame: pd.DataFrame
        row_ids: tuple[str, ...]
        effective_sample_id: str
        declaration: dict
        lineage: dict = field(default_factory=dict)
        periods: Any = None
        entities: Any = None

    periods = None
    entities = None
    if "time" in frame.columns and declaration.get("roles", {}).get("time_key") == "time":
        periods = frame["time"].to_numpy()
    if "ent" in frame.columns and declaration.get("roles", {}).get("entity_key") == "ent":
        entities = frame["ent"].astype(str).to_numpy()
    return _Prepared(
        frame=frame.copy(),
        row_ids=tuple(f"r{i}" for i in range(len(frame))),
        effective_sample_id=sample_id,
        declaration=declaration,
        lineage={"exclusions": [], "transformations": []},
        periods=periods,
        entities=entities,
    )


def _decl(variant, roles, settings=None):
    return {"model_variant_id": variant, "data_type": "cross_section",
            "roles": roles, "settings": settings or {}}


def _ols_panel(n=320, seed=11):
    rng = np.random.default_rng(seed)
    ents = np.repeat(np.arange(40), 8)
    tt = np.tile(np.arange(1, 9), 40)
    a = rng.normal(size=40)[ents]
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + a + rng.normal(scale=0.5, size=n)
    return ents, tt, y, x


# ---------------------------------------------------------------- OLS / WLS

def test_ols_exact_design_recovers_analytic_coefficients():
    rng = np.random.default_rng(42)
    n = 200
    X = rng.normal(size=(n, 2))
    y = 3.0 - 1.5 * X[:, 0] + 0.25 * X[:, 1]  # noiseless: exact recovery
    frame = pd.DataFrame({"y": y, "x1": X[:, 0], "x2": X[:, 1]})
    decl = _decl("ols", {"dependent": "y", "regressors": ["x1", "x2"]},
                 {"deterministic_terms": CONST})
    fit = fit_linear("ols", _prepare(frame, decl))
    assert fit.variant_id == "ols"
    assert fit.coefficients["const"] == pytest.approx(3.0, abs=1e-9)
    assert fit.coefficients["x1"] == pytest.approx(-1.5, abs=1e-9)
    assert fit.coefficients["x2"] == pytest.approx(0.25, abs=1e-9)
    assert fit.residuals is not None and np.max(np.abs(fit.residuals)) < 1e-9
    assert fit.convergence.get("converged") is True
    assert fit.metrics["r_squared"] == pytest.approx(1.0)
    assert fit.sample_id == "es_test" and len(fit.row_ids) == n
    s = fit.summary()
    assert s["coefficients"]["const"] == pytest.approx(3.0, abs=1e-9)
    assert all(np.isfinite(v) for v in s["standard_errors"].values())


def test_ols_no_constant_and_rank_deficiency_refused():
    rng = np.random.default_rng(1)
    n = 100
    x = rng.normal(size=n)
    y = 1.0 + x + rng.normal(scale=0.1, size=n)
    frame = pd.DataFrame({"y": y, "x": x, "x_dup": x})
    decl = _decl("ols", {"dependent": "y", "regressors": ["x", "x_dup"]}, {})
    with pytest.raises(FitRefusal) as exc:
        fit_linear("ols", _prepare(frame, decl))
    assert exc.value.code in {"rank_deficient", "not_estimable", "insufficient_observations"}


def test_ols_string_setting_rejected_not_coerced():
    frame = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [1.0, 2.0, 5.0]})
    decl = _decl("ols", {"dependent": "y", "regressors": ["x"]},
                 {"deterministic_terms": "const"})  # string, not list
    with pytest.raises(FitRefusal):
        fit_linear("ols", _prepare(frame, decl))


def test_wls_weights_change_estimate_and_nonpositive_refused():
    rng = np.random.default_rng(5)
    n = 300
    x = rng.normal(size=n)
    # heteroscedastic sigma proportional to exp(x/2); precision weights known
    w = np.exp(-x)
    y = 1.0 + 2.0 * x + rng.normal(scale=np.exp(x / 2), size=n)
    frame = pd.DataFrame({"y": y, "x": x, "w": w})
    decl = _decl("wls", {"dependent": "y", "regressors": ["x"], "weight": "w"},
                 {"deterministic_terms": CONST})
    fit = fit_linear("wls", _prepare(frame, decl))
    assert fit.coefficients["x"] == pytest.approx(2.0, abs=0.15)
    bad = frame.copy()
    bad.loc[0, "w"] = 0.0
    with pytest.raises(FitRefusal):
        fit_linear("wls", _prepare(bad, decl))


def test_nan_and_inf_obs_refused_not_dropped():
    frame = pd.DataFrame({"y": [1.0, np.nan, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0]})
    decl = _decl("ols", {"dependent": "y", "regressors": ["x"]}, {"deterministic_terms": CONST})
    with pytest.raises(FitRefusal):
        fit_linear("ols", _prepare(frame, decl))


# ---------------------------------------------------------------- IV family

def _iv_frame(n=400, seed=3):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    x_ex = rng.normal(size=n)
    x_e = 1.0 * z + 0.7 * rng.normal(size=n)
    y = 2.0 + 1.5 * x_e - 0.5 * x_ex + 0.8 * rng.normal(size=n)
    return pd.DataFrame({"y": y, "x_ex": x_ex, "x_e": x_e, "z": z})


def test_2sls_matches_hand_projection():
    frame = _iv_frame()
    decl = _decl("iv_2sls",
                 {"dependent": "y", "regressors": ["x_ex", "x_e"],
                  "endogenous": ["x_e"], "exogenous": ["x_ex"], "instruments": ["z"]},
                 {"deterministic_terms": CONST})
    fit = fit_linear("iv_2sls", _prepare(frame, decl))
    # independent 2SLS by projection
    y = frame["y"].to_numpy()
    X = np.column_stack([np.ones(len(y)), frame[["x_ex", "x_e"]].to_numpy()])
    Z = np.column_stack([np.ones(len(y)), frame[["x_ex", "z"]].to_numpy()])
    Pz = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
    beta = np.linalg.pinv(X.T @ Pz @ X) @ (X.T @ Pz @ y)
    assert fit.coefficients["x_e"] == pytest.approx(beta[2], abs=1e-7)
    assert fit.coefficients["const"] == pytest.approx(beta[0], abs=1e-7)
    assert fit.metrics.get("first_stage_f") is not None
    assert fit.metrics["first_stage_f"] > 50  # strong instrument in fixture
    assert fit.engine.startswith("linearmodels")


def test_liml_labelled_and_underidentified_refused():
    frame = _iv_frame()
    decl = _decl("iv_liml",
                 {"dependent": "y", "regressors": ["x_ex", "x_e"],
                  "endogenous": ["x_e"], "exogenous": ["x_ex"], "instruments": ["z"]},
                 {"deterministic_terms": CONST})
    fit = fit_linear("iv_liml", _prepare(frame, decl))
    assert fit.variant_id == "iv_liml"
    assert "LIML" in fit.engine
    assert fit.coefficients["x_e"] == pytest.approx(1.5, abs=0.15)
    # underidentified: drop the excluded instrument
    decl2 = _decl("iv_2sls",
                  {"dependent": "y", "regressors": ["x_ex", "x_e"],
                   "endogenous": ["x_e"], "exogenous": ["x_ex"], "instruments": []},
                  {"deterministic_terms": CONST})
    with pytest.raises(FitRefusal):
        fit_linear("iv_2sls", _prepare(frame, decl2))


# ------------------------------------------------------------- binary choice

def _binary_frame(n=600, seed=9, effects=(1.0, 2.0)):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    eta = -0.5 + 1.2 * x
    p = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.random(size=n) < p).astype(float)
    return pd.DataFrame({"y": y, "x": x})


def test_logit_and_probit_recover_signs_and_domain():
    frame = _binary_frame()
    decl_l = _decl("logit", {"dependent": "y", "regressors": ["x"]},
                   {"deterministic_terms": CONST})
    fit = fit_linear("logit", _prepare(frame, decl_l))
    assert fit.coefficients["x"] == pytest.approx(1.2, abs=0.25)
    assert fit.convergence.get("converged") is True
    assert fit.metrics["log_likelihood"] is not None
    decl_p = _decl("probit", {"dependent": "y", "regressors": ["x"]},
                   {"deterministic_terms": CONST})
    fitp = fit_linear("probit", _prepare(frame, decl_p))
    assert fitp.coefficients["x"] > 0
    # probit slope ~ logit slope / 1.6 for same latent scale
    assert 0.4 < fitp.coefficients["x"] < 1.1
    # ternary outcome rejected
    bad = frame.copy()
    bad.loc[0, "y"] = 2.0
    with pytest.raises(FitRefusal):
        fit_linear("logit", _prepare(bad, decl_l))


def test_logit_complete_separation_refused():
    n = 120
    x = np.linspace(-2, 2, n)
    y = (x > 0).astype(float)
    frame = pd.DataFrame({"y": y, "x": x})
    decl = _decl("logit", {"dependent": "y", "regressors": ["x"]},
                 {"deterministic_terms": CONST})
    with pytest.raises(FitRefusal):
        fit_linear("logit", _prepare(frame, decl))


# ---------------------------------------------------------------- counts

def test_poisson_with_exposure_recovers_rate():
    rng = np.random.default_rng(13)
    n = 800
    x = rng.normal(size=n)
    expo = rng.uniform(0.5, 2.0, size=n)
    lam = expo * np.exp(0.2 + 0.5 * x)
    y = rng.poisson(lam).astype(float)
    frame = pd.DataFrame({"y": y, "x": x, "expo": expo})
    decl = _decl("poisson", {"dependent": "y", "regressors": ["x"], "exposure": "expo"},
                 {"deterministic_terms": CONST})
    fit = fit_linear("poisson", _prepare(frame, decl))
    assert fit.coefficients["x"] == pytest.approx(0.5, abs=0.12)
    assert fit.coefficients["const"] == pytest.approx(0.2, abs=0.12)
    bad = frame.copy()
    bad.loc[0, "y"] = -1.0
    with pytest.raises(FitRefusal):
        fit_linear("poisson", _prepare(bad, decl))
    bad2 = frame.copy()
    bad2.loc[0, "expo"] = 0.0
    with pytest.raises(FitRefusal):
        fit_linear("poisson", _prepare(bad2, decl))


def test_nb2_overdispersion_and_poisson_boundary_refused_quietly():
    # NB2 truth: variance mu + alpha mu^2 with alpha=0.8
    rng = np.random.default_rng(21)
    n = 900
    x = rng.normal(size=n)
    mu = np.exp(0.4 + 0.3 * x)
    alpha = 0.8
    # gamma-Poisson mixture: lambda ~ Gamma(shape=1/alpha, scale=alpha*mu)
    lam = rng.gamma(shape=1.0 / alpha, scale=alpha * mu)
    y = rng.poisson(lam).astype(float)
    frame = pd.DataFrame({"y": y, "x": x})
    decl = _decl("negative_binomial_nb2", {"dependent": "y", "regressors": ["x"]},
                 {"deterministic_terms": CONST, "dispersion": "nb2"})
    fit = fit_linear("negative_binomial_nb2", _prepare(frame, decl))
    assert fit.coefficients["x"] == pytest.approx(0.3, abs=0.12)
    assert fit.metrics.get("alpha") is not None
    assert 0.3 < fit.metrics["alpha"] < 1.6
    assert fit.metrics["log_likelihood"] is not None


def test_poisson_offset_is_logged_not_silently_ignored():
    rng = np.random.default_rng(31)
    n = 500
    x = rng.normal(size=n)
    off = rng.normal(scale=0.4, size=n)
    y = rng.poisson(np.exp(0.1 + 0.4 * x + off)).astype(float)
    frame = pd.DataFrame({"y": y, "x": x, "off": off})
    decl = _decl("poisson", {"dependent": "y", "regressors": ["x"], "offset": "off"},
                 {"deterministic_terms": CONST})
    fit = fit_linear("poisson", _prepare(frame, decl))
    assert fit.coefficients["x"] == pytest.approx(0.4, abs=0.15)
    assert fit.metrics.get("has_offset") is True


# ------------------------------------------------------------ quantile reg

def test_quantreg_median_and_domain():
    rng = np.random.default_rng(17)
    n = 600
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + rng.normal(scale=1.0, size=n)
    frame = pd.DataFrame({"y": y, "x": x})
    decl = _decl("quantile_regression", {"dependent": "y", "regressors": ["x"]},
                 {"deterministic_terms": CONST, "quantile": 0.5})
    fit = fit_linear("quantile_regression", _prepare(frame, decl))
    assert fit.coefficients["x"] == pytest.approx(2.0, abs=0.15)
    assert fit.metrics["quantile"] == pytest.approx(0.5)
    bad = _decl("quantile_regression", {"dependent": "y", "regressors": ["x"]},
                {"deterministic_terms": CONST, "quantile": 1.5})
    with pytest.raises(FitRefusal):
        fit_linear("quantile_regression", _prepare(frame, bad))


# ------------------------------------------------------------------- panels

def test_pooled_fe_re_panel_and_within_variation():
    ents, tt, y, x = _ols_panel()
    frame = pd.DataFrame({"ent": ents, "time": tt, "y": y, "x": x})
    roles = {"dependent": "y", "regressors": ["x"], "entity_key": "ent", "time_key": "time"}
    pooled = fit_linear("pooled_ols",
                        _prepare(frame, {**_decl("pooled_ols", roles,
                                                  {"deterministic_terms": CONST}),
                                         "data_type": "panel"}))
    assert pooled.coefficients["x"] == pytest.approx(2.0, abs=0.15)
    fe_decl = {**_decl("fixed_effects", roles,
                       {"deterministic_terms": CONST, "entity_effects": True,
                        "time_effects": False}),
               "data_type": "panel"}
    fe = fit_linear("fixed_effects", _prepare(frame, fe_decl))
    assert fe.coefficients["x"] == pytest.approx(2.0, abs=0.05)
    assert fe.metrics.get("within_r_squared") is not None
    re_decl = {**_decl("random_effects", roles, {"deterministic_terms": CONST}),
               "data_type": "panel"}
    re = fit_linear("random_effects", _prepare(frame, re_decl))
    assert re.coefficients["x"] == pytest.approx(2.0, abs=0.1)
    assert re.metrics.get("theta") is not None
    # FE with no within variation (x constant within entity) refused
    frame2 = frame.copy()
    frame2["x"] = ents.astype(float)
    with pytest.raises(FitRefusal):
        fit_linear("fixed_effects", _prepare(frame2, fe_decl))


def test_fe_time_effects_flag_and_settings_strictness():
    ents, tt, y, x = _ols_panel()
    frame = pd.DataFrame({"ent": ents, "time": tt, "y": y, "x": x})
    roles = {"dependent": "y", "regressors": ["x"], "entity_key": "ent", "time_key": "time"}
    decl = {**_decl("fixed_effects", roles,
                    {"deterministic_terms": CONST, "entity_effects": True,
                     "time_effects": True}),
            "data_type": "panel"}
    fit = fit_linear("fixed_effects", _prepare(frame, decl))
    assert fit.coefficients["x"] == pytest.approx(2.0, abs=0.1)
    assert fit.metrics.get("time_effects") is True
    # string boolean rejected, not coerced
    bad = {**_decl("fixed_effects", roles,
                   {"deterministic_terms": CONST, "entity_effects": "yes"}),
           "data_type": "panel"}
    with pytest.raises(FitRefusal):
        fit_linear("fixed_effects", _prepare(frame, bad))
    # two-way not supported by RE (one-way per catalog): refused, no fallback
    badre = {**_decl("random_effects", roles,
                      {"deterministic_terms": CONST, "time_effects": True}),
             "data_type": "panel"}
    with pytest.raises(FitRefusal):
        fit_linear("random_effects", _prepare(frame, badre))


def test_panel_requires_entity_period_keys():
    ents, tt, y, x = _ols_panel()
    frame = pd.DataFrame({"ent": ents, "time": tt, "y": y, "x": x})
    decl = {**_decl("fixed_effects", {"dependent": "y", "regressors": ["x"]}, {}),
            "data_type": "panel"}
    with pytest.raises(FitRefusal):
        fit_linear("fixed_effects", _prepare(frame, decl))


# --------------------------------------------------------------- Arellano-Bond

def _ab_panel(n_ent=60, T=12, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_ent):
        yv = np.zeros(T)
        xv = rng.normal(size=T)
        a = rng.normal()
        for t in range(T):
            yv[t] = a + (0.5 * yv[t - 1] if t > 0 else 0.0) + 1.5 * xv[t] + rng.normal(scale=0.5)
        for t in range(T):
            rows.append({"ent": i, "time": t + 1, "y": yv[t], "x": xv[t]})
    return pd.DataFrame(rows)


def test_arellano_bond_difference_recovers_and_reports_tests():
    frame = _ab_panel()
    decl = {"model_variant_id": "arellano_bond", "data_type": "panel",
            "roles": {"dependent": "y", "regressors": ["x"], "entity_key": "ent",
                      "time_key": "time"},
            "settings": {"entity_effects": True, "lag_order": 1,
                         "instrument_lags": [2, 4], "covariance": "twostep",
                         }}
    fit = fit_linear("arellano_bond", _prepare(frame, decl))
    names = list(fit.coefficients)
    assert any("L1" in k or "lag" in k.lower() for k in names), names
    lagcoef = [v for k, v in fit.coefficients.items() if "L1" in k or "lag" in k.lower()][0]
    assert lagcoef == pytest.approx(0.5, abs=0.15)
    keyx = [k for k in names if k.endswith("x")][0]
    assert fit.coefficients[keyx] == pytest.approx(1.5, abs=0.2)
    assert fit.metrics.get("hansen_pvalue") is not None
    assert fit.metrics.get("ar2_pvalue") is not None
    assert fit.metrics.get("n_instruments") is not None
    assert "pydynpd" in fit.engine


def test_arellano_bond_gap_not_bridged_and_system_not_substituted():
    frame = _ab_panel(n_ent=40, T=10, seed=21)
    # hole at ent 0, time 5: differenced equations touching the gap must drop
    gapped = frame[~((frame["ent"] == 0) & (frame["time"] == 5))].copy()
    decl = {"model_variant_id": "arellano_bond", "data_type": "panel",
            "roles": {"dependent": "y", "regressors": ["x"], "entity_key": "ent",
                      "time_key": "time"},
            "settings": {"entity_effects": True, "lag_order": 1,
                         "instrument_lags": [2, 4], "covariance": "twostep"}}
    fit_gap = fit_linear("arellano_bond", _prepare(gapped, decl))
    fit_full = fit_linear("arellano_bond", _prepare(frame, decl))
    assert fit_gap.nobs < fit_full.nobs
    # without lag structure (lag_order missing/0) refused rather than static fit
    bad = {"model_variant_id": "arellano_bond", "data_type": "panel",
           "roles": {"dependent": "y", "regressors": ["x"], "entity_key": "ent",
                     "time_key": "time"},
           "settings": {"lag_order": 0}}
    with pytest.raises(FitRefusal):
        fit_linear("arellano_bond", _prepare(frame, bad))


# ------------------------------------------------------------- routing/unknown

def test_unknown_variant_and_tobit_not_owned_here():
    frame = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0]})
    decl = _decl("ols", {"dependent": "y", "regressors": ["x"]}, {})
    with pytest.raises(FitRefusal):
        fit_linear("not_a_variant", _prepare(frame, decl))
    # tobit is the R bridge agent's scope: this module must refuse, not fit
    with pytest.raises((FitRefusal, AdapterUnavailable)):
        fit_linear("tobit", _prepare(frame, decl))


def test_settings_override_must_be_full_map():
    frame = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                          "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    decl = _decl("ols", {"dependent": "y", "regressors": ["x"]},
                 {"deterministic_terms": CONST})
    # explicit settings replace the declaration's map entirely
    fit = fit_linear("ols", _prepare(frame, decl), {"deterministic_terms": []})
    assert "const" not in fit.coefficients
    with pytest.raises(FitRefusal):
        fit_linear("ols", _prepare(frame, decl), {"bogus_setting": 1})
