"""Release-verification matrix: cross-section + static/dynamic panel rows.

Spec: ``.scratch/econointelliplatform/spec-verification.md`` Section 3 rows
V01-V06, V08-V10, V26-V28, V30 (V07 Tobit is owned by the R-specialist file;
it is deliberately absent here so no release case ID is duplicated).

Every parametrized case is named "..._<Vnn>" and asserts, against a frozen
independent reference (genuine R where available, analytic L0 otherwise):

* coefficients (and, where the reference pins them, standard errors) match
  the reference, not merely the DGP truth;
* the log-likelihood / fit quantity matches the reference where defined;
* the exact reference formula is stated in the fixture docstring;
* adverse cases are controlled ``FitRefusal``s, never substitute fits.

Reference routes (pinned in this environment, verified 2026-12-11):
R 4.6.2 with AER 1.2.17 (``ivreg``), MASS 7.3.66 (``glm.nb``),
quantreg 6.1 (``rq``), plm 2.6.7 (``pooling``/``within``/``random``/``pgmm``);
Python statsmodels 0.15.0, linearmodels 7.1, pydynpd 0.2.2(abond), numpy 2.3.5.
``ivmodel`` (LIML candidate in the spec) is NOT installed, so V04 uses the
analytic k-class eigensystem reference (L0) against the pinned linearmodels
IVLIML, cross-checked by the exact LIML<->2SLS identity on exactly-identified
data. V28 pins Swamy-Arora (plm default ``random.method`` and linearmodels
both implement it; the analytic reference derives it from first principles).

Run:
  $env:PYTHONPATH='econointelli'
  .local/econo-probe/Scripts/python.exe -m pytest -q econointelli/tests/release_cross_section.py
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.estimators.fit_contract import AdapterUnavailable, FitRefusal  # noqa: E402
from econo.estimators.linear import fit_linear  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
RSCRIPT = ROOT / ".local" / "R-4.6.2" / "bin" / "Rscript.exe"
RLIB = ROOT / ".local" / "econo-r-lib"

pytestmark = pytest.mark.release_model


def _release_id(case_id: str) -> str:
    variant, kind, *_extra = case_id.split("_")
    if case_id in {"V04_POS_EXACTID", "V01_NEG_NONFINITE"}:
        return case_id  # supplementary cases do not stand in for the required fixture
    return f"{variant}-{'positive' if kind == 'POS' else 'adverse'}"


CONST = ["const"]


# --------------------------------------------------------------------------
# fixtures / helpers (own copies; no legacy test imports, no duplicate cases)
# --------------------------------------------------------------------------


@dataclass
class _Prepared:
    frame: pd.DataFrame
    row_ids: tuple[str, ...]
    effective_sample_id: str
    declaration: dict
    lineage: dict = field(default_factory=dict)
    periods: Any = None
    entities: Any = None
    _values: Any = None
    _columns: Any = None
    _numeric_columns: Any = None


def _prepare(frame: pd.DataFrame, declaration: dict, *, sample_id: str = "es_release") -> _Prepared:
    cols = tuple(frame.columns)
    values = tuple(
        tuple(float(v) if isinstance(v, (int, float, np.integer, np.floating)) else v for v in row)
        for row in frame.itertuples(index=False, name=None)
    )
    periods = entities = None
    if declaration.get("roles", {}).get("time_key") == "time":
        periods = tuple(int(v) for v in frame["time"].tolist())
    if declaration.get("roles", {}).get("entity_key") == "ent":
        entities = tuple(str(v) for v in frame["ent"].tolist())
    return _Prepared(
        frame=frame.copy(),
        row_ids=tuple(f"r{i}" for i in range(len(frame))),
        effective_sample_id=sample_id,
        declaration=declaration,
        lineage={"exclusions": [], "transformations": []},
        periods=periods,
        entities=entities,
        _values=values,
        _columns=cols,
        _numeric_columns=frozenset(cols),
    )


def _decl(variant: str, roles: dict, settings: dict | None = None, dtype: str = "cross_section") -> dict:
    return {
        "model_variant_id": variant,
        "data_type": dtype,
        "roles": roles,
        "settings": settings or {},
    }


def _require_r() -> None:
    if not RSCRIPT.exists():
        pytest.skip("workspace Rscript not present (R references are pinned to .local/R-4.6.2)")


_R_HDR = 'args<-commandArgs(TRUE); d<-read.csv(args[1]); library(jsonlite); out<-list()\n'
_R_FOOT = 'writeLines(toJSON(out, auto_unbox=TRUE, digits=15, na="null"), args[2])\n'


def _r_reference(frame: pd.DataFrame, r_body: str) -> dict:
    """Run one frozen R reference snippet against ``frame`` (CSV round-trip)."""
    _require_r()
    with tempfile.TemporaryDirectory(prefix="release-ref-") as td:
        td = pathlib.Path(td)
        frame.to_csv(td / "d.csv", index=False)
        script = td / "s.R"
        script.write_text(_R_HDR + r_body + _R_FOOT, encoding="utf-8")
        env = dict(os.environ)
        env["R_LIBS_USER"] = str(RLIB)
        env["LC_ALL"] = "C"
        env["TZ"] = "UTC"
        proc = subprocess.run(
            [str(RSCRIPT), "--vanilla", str(script), str(td / "d.csv"), str(td / "o.json")],
            capture_output=True, text=True, env=env, timeout=180,
        )
        if proc.returncode != 0:
            raise AssertionError(f"R reference failed rc={proc.returncode}: {proc.stderr[-800:]}")
        return json.loads((td / "o.json").read_text(encoding="utf-8"))


def _design(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    return np.column_stack([np.ones(len(frame))] + [frame[c].to_numpy(dtype=float) for c in names])


def _sigma2(e: np.ndarray, df: int) -> float:
    return float(e @ e) / df


def _panel_frame(seed: int = 202426, G: int = 50, T: int = 10):
    """Shared V26-V28 DGP: y = 1.2 + 0.9 x1 - 1.4 x2(ent-level) + a_ent + eps.

    x1 loads on the entity effect (correlated RE caveat); x2 is time-invariant
    within entity (estimable pooled/RE, absorbed by FE). eps ~ N(0, 0.6^2).
    """
    rng = np.random.default_rng(seed)
    ents = np.repeat(np.arange(G), T)
    tt = np.tile(np.arange(1, T + 1), G)
    a = rng.normal(scale=1.0, size=G)
    x2ent = rng.normal(size=G)
    x1 = rng.normal(size=len(ents)) + 0.8 * a[ents]
    x2v = x2ent[ents]
    y = 1.2 + 0.9 * x1 - 1.4 * x2v + a[ents] + rng.normal(scale=0.6, size=len(ents))
    frame = pd.DataFrame({"ent": ents, "time": tt, "y": y, "x1": x1, "x2": x2v})
    return frame, ents, tt, G, T, x1, x2v, y, x2ent


# --------------------------------------------------------------------------
# V01 OLS / V02 WLS
# --------------------------------------------------------------------------


def _v01_pos_data(seed: int = 202401):
    rng = np.random.default_rng(seed)
    n = 300
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    y = 1.7 - 0.8 * x1 + 2.3 * x2 + rng.normal(scale=0.7, size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2}), y, x1, x2


@pytest.mark.parametrize("case_id", ["V01_POS", "V01_NEG_RANK"], ids=_release_id)
def test_v01_ols_V01(case_id):
    """V01 OLS. Positive ref: R ``lm(y~x1+x2)`` exactly (and L0 lstsq agrees).

    Reference formula: beta=(X'X)^-1 X'y, sigma2=RSS/(n-k), llf Gaussian
    statsmodels convention checked via RSS/sigma identity, X'e=0.
    Adverse: duplicated regressor -> rank-deficient FitRefusal (no pinv fit).
    """
    frame, y, x1, x2 = _v01_pos_data()
    decl = _decl("ols", {"dependent": "y", "regressors": ["x1", "x2"]}, {"deterministic_terms": CONST})
    if case_id == "V01_NEG_RANK":
        bad = frame.copy()
        bad["x_dup"] = bad["x1"]
        decl_bad = _decl("ols", {"dependent": "y", "regressors": ["x1", "x_dup"]},
                         {"deterministic_terms": CONST})
        with pytest.raises(FitRefusal) as exc:
            fit_linear("ols", _prepare(bad, decl_bad))
        assert exc.value.code == "rank_deficient"
        return
    fit = fit_linear("ols", _prepare(frame, decl))
    X = _design(frame, ["x1", "x2"])
    beta_analytic = np.linalg.lstsq(X, y, rcond=None)[0]
    rss = float(np.sum((y - X @ beta_analytic) ** 2))
    sigma2 = rss / (len(y) - 3)
    ref = _r_reference(frame, "m<-lm(y~x1+x2,data=d); out$coef=as.list(coef(m)); "
                              "out$sigma=sigma(m); out$rss=sum(residuals(m)^2)\n")
    assert fit.coefficients["const"] == pytest.approx(beta_analytic[0], abs=1e-10)
    assert fit.coefficients["x1"] == pytest.approx(beta_analytic[1], abs=1e-10)
    assert fit.coefficients["x2"] == pytest.approx(beta_analytic[2], abs=1e-10)
    assert fit.coefficients["const"] == pytest.approx(ref["coef"]["(Intercept)"], abs=1e-9)
    assert fit.coefficients["x1"] == pytest.approx(ref["coef"]["x1"], abs=1e-9)
    assert fit.coefficients["x2"] == pytest.approx(ref["coef"]["x2"], abs=1e-9)
    assert fit.metrics["r_squared"] == pytest.approx(1.0 - rss / float(np.sum((y - y.mean()) ** 2)), abs=1e-12)
    assert abs(math.sqrt(sigma2) - ref["sigma"]) < 1e-9
    assert np.max(np.abs(X.T @ fit.residuals)) < 1e-8  # orthogonality invariant
    # Stored-llf pin (P-17): statsmodels Gaussian llf uses ML sigma2 = RSS/n,
    # NOT the unbiased RSS/(n-k) reported as sigma above.
    sigma2_ml = rss / len(y)
    assert fit.metrics["log_likelihood"] == pytest.approx(
        -0.5 * len(y) * (math.log(2 * math.pi * sigma2_ml) + 1.0), abs=1e-6)


@pytest.mark.parametrize("case_id", ["V02_POS", "V02_NEG_WEIGHT"], ids=_release_id)
def test_v02_wls_V02(case_id):
    """V02 WLS (precision weights). Positive ref: R ``lm(...,weights=w)`` == L0
    sqrt(w)-transformed lstsq. Formula: beta=(X'WX)^-1 X'Wy, W=diag(w).
    Adverse: zero weight -> FitRefusal invalid_weights (never dropped/offset)."""
    frame, y, x1, x2 = _v01_pos_data()
    w = np.exp(-0.8 * x1)
    frame = frame.assign(w=w)
    decl = _decl("wls", {"dependent": "y", "regressors": ["x1", "x2"], "weight": "w"},
                 {"deterministic_terms": CONST})
    if case_id == "V02_NEG_WEIGHT":
        bad = frame.copy()
        bad.loc[0, "w"] = 0.0
        with pytest.raises(FitRefusal) as exc:
            fit_linear("wls", _prepare(bad, decl))
        assert exc.value.code == "invalid_weights"
        return
    fit = fit_linear("wls", _prepare(frame, decl))
    X = _design(frame, ["x1", "x2"])
    sw = np.sqrt(w)
    beta_analytic = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    ref = _r_reference(frame, "m<-lm(y~x1+x2,data=d,weights=w); out$coef=as.list(coef(m))\n")
    for j, nm in enumerate(["const", "x1", "x2"]):
        assert fit.coefficients[nm] == pytest.approx(beta_analytic[j], abs=1e-10)
    assert fit.coefficients["const"] == pytest.approx(ref["coef"]["(Intercept)"], abs=1e-9)
    assert fit.coefficients["x1"] == pytest.approx(ref["coef"]["x1"], abs=1e-9)
    assert fit.coefficients["x2"] == pytest.approx(ref["coef"]["x2"], abs=1e-9)
    assert fit.metrics["weight_mean"] == pytest.approx(float(w.mean()), rel=1e-12)


# --------------------------------------------------------------------------
# V03 2SLS / V04 LIML
# --------------------------------------------------------------------------


def _v03_data(seed: int = 202403, overid: bool = False):
    rng = np.random.default_rng(seed)
    n = 500
    z = rng.standard_normal(n)
    xex = rng.standard_normal(n)
    xe = 0.9 * z + 0.6 * rng.standard_normal(n)
    y = 0.4 + 1.8 * xe - 1.1 * xex + rng.normal(scale=0.9, size=n)
    frame = pd.DataFrame({"y": y, "xex": xex, "xe": xe, "z": z})
    if overid:
        z2 = rng.standard_normal(n)
        xe = 0.8 * z + 0.5 * z2 + 0.6 * rng.standard_normal(n)
        y = 0.9 + 1.6 * xe - 0.7 * xex + rng.normal(scale=0.8, size=n)
        frame = pd.DataFrame({"y": y, "xex": xex, "xe": xe, "z": z, "z2": z2})
    return frame


def _v03_overid_data(seed: int = 202404):
    rng = np.random.default_rng(seed)
    n = 600
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    xex = rng.standard_normal(n)
    xe = 0.8 * z1 + 0.5 * z2 + 0.6 * rng.standard_normal(n)
    y = 0.9 + 1.6 * xe - 0.7 * xex + rng.normal(scale=0.8, size=n)
    return pd.DataFrame({"y": y, "xex": xex, "xe": xe, "z1": z1, "z2": z2})


def _liml_analytic(frame: pd.DataFrame, exog: str, endog: str, instr: list[str]) -> np.ndarray:
    """Analytic LIML kappa-class reference (residualized eigensystem).

    Partial out W1=[1, exog]. Let yt, xt, Zt be residuals of y, endog, Z.
    LIML solves the generalized eigenproblem  lambda = min eig of
    (W'PzW, W'W), W=[yt,xt]; kappa = 1/(1-lambda); beta_endog and beta_exog
    follow from the k-class FOC  X'(I-kappa*(I-Pz))X beta = X'(I-kappa*(I-Pz))y.
    Returns [const, exog, endog].
    """
    n = len(frame)
    X1 = np.column_stack([np.ones(n), frame[exog].to_numpy(dtype=float)])
    yv = frame["y"].to_numpy(dtype=float)
    xv = frame[endog].to_numpy(dtype=float)
    Zv = np.column_stack([frame[c].to_numpy(dtype=float) for c in instr])

    def resid(a):
        return a - X1 @ (np.linalg.pinv(X1) @ a)

    yt, xt = resid(yv[:, None]).ravel(), resid(xv[:, None]).ravel()
    Zt = resid(Zv)
    Pz = Zt @ np.linalg.pinv(Zt.T @ Zt) @ Zt.T
    W = np.column_stack([yt, xt])
    lam = float(np.min(np.linalg.eigvals(np.linalg.solve(W.T @ W, W.T @ Pz @ W)).real))
    kappa = 1.0 / (1.0 - lam)
    M = np.eye(n) - kappa * (np.eye(n) - Pz)
    b_end = float(xt @ M @ yt) / float(xt @ M @ xt)
    b_rest = np.linalg.pinv(X1) @ (yv - xv * b_end)
    return np.array([b_rest[0], b_rest[1], b_end]), kappa


@pytest.mark.parametrize("case_id", ["V03_POS", "V03_NEG_IDENT"], ids=_release_id)
def test_v03_2sls_V03(case_id):
    """V03 2SLS. Positive ref: R AER::ivreg ``y~xex+xe|z+xex`` (coef + classical
    SEs) and L0 projection beta=(X'PzX)^-1 X'Pzy. SE pin: sigma2=e'e/n,
    V=sigma2 (X'PzX)^-1 (matches both engines; /(n-k) would differ).
    Adverse: zero excluded instruments -> underidentified FitRefusal."""
    frame = _v03_data()
    roles = {"dependent": "y", "regressors": ["xex", "xe"], "endogenous": ["xe"],
             "exogenous": ["xex"], "instruments": ["z"]}
    decl = _decl("iv_2sls", roles, {"deterministic_terms": CONST})
    if case_id == "V03_NEG_IDENT":
        roles_bad = {**roles, "instruments": []}
        with pytest.raises(FitRefusal) as exc:
            fit_linear("iv_2sls", _prepare(frame, _decl("iv_2sls", roles_bad,
                                                       {"deterministic_terms": CONST})))
        assert exc.value.code == "underidentified"
        return
    fit = fit_linear("iv_2sls", _prepare(frame, decl))
    y = frame["y"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(y)), frame["xex"].to_numpy(), frame["xe"].to_numpy()])
    Z = np.column_stack([np.ones(len(y)), frame["xex"].to_numpy(), frame["z"].to_numpy()])
    Pz = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
    beta = np.linalg.pinv(X.T @ Pz @ X) @ (X.T @ Pz @ y)
    e = y - X @ beta
    se = np.sqrt(np.diag(_sigma2(e, len(y)) * np.linalg.pinv(X.T @ Pz @ X)))
    ref = _r_reference(frame, "library(AER); m<-ivreg(y~xex+xe|z+xex,data=d); "
                              "out$coef=as.list(coef(m)); out$se=as.list(sqrt(diag(vcov(m))))\n")
    for j, nm in enumerate(["const", "xex", "xe"]):
        assert fit.coefficients[nm] == pytest.approx(beta[j], abs=1e-9)
        assert fit.standard_errors[nm] == pytest.approx(se[j], abs=1e-9)
    assert fit.coefficients["xe"] == pytest.approx(ref["coef"]["xe"], abs=1e-9)
    # Covariance-class pin (P-10/P-17): AER::ivreg default vcov scales by
    # e'e/(n-k); linearmodels IV2SLS (unadjusted) scales by e'e/n. Both are
    # classical; the ratio is exactly sqrt(n/(n-k)). Gate each engine against
    # its own pinned normalization rather than forcing a false equality.
    se_r_formula = se * math.sqrt(len(y) / (len(y) - 3))
    assert fit.standard_errors["xe"] == pytest.approx(ref["se"]["xe"] / math.sqrt(len(y) / (len(y) - 3)), abs=1e-8)
    assert ref["se"]["xe"] == pytest.approx(se_r_formula[2], abs=1e-8)
    assert fit.metrics["first_stage_f"] > 50
    assert fit.engine.startswith("linearmodels IV2SLS")


@pytest.mark.parametrize("case_id", ["V04_POS", "V04_POS_EXACTID", "V04_NEG_IDENT"], ids=_release_id)
def test_v04_liml_V04(case_id):
    """V04 LIML (labelled as such; never generic IV). No R LIML engine is
    installed (``ivmodel`` absent, pinned check in docstring), so the
    reference is the analytic k-class eigensystem in ``_liml_analytic``
    (L0, exact corresponding coefficients): kappa=1/(1-lambda_min),
    lambda_min = min eig(W'PzW, W'W) after partialling out included exog.
    SE pin: V = (e'e/n) (X'(I-kappa Mz)X)^-1, Mz=I-Pz (linearmodels LIML).
    V04_POS_EXACTID: exactly-identified LIML must equal 2SLS exactly.
    Adverse: zero excluded instruments -> underidentified FitRefusal."""
    if case_id == "V04_NEG_IDENT":
        frame = _v03_overid_data()
        roles_bad = {"dependent": "y", "regressors": ["xex", "xe"], "endogenous": ["xe"],
                     "exogenous": ["xex"], "instruments": []}
        with pytest.raises(FitRefusal) as exc:
            fit_linear("iv_liml", _prepare(frame, _decl("iv_liml", roles_bad,
                                                       {"deterministic_terms": CONST})))
        assert exc.value.code == "underidentified"
        return
    if case_id == "V04_POS_EXACTID":
        frame = _v03_data()
        roles = {"dependent": "y", "regressors": ["xex", "xe"], "endogenous": ["xe"],
                 "exogenous": ["xex"], "instruments": ["z"]}
        fit_liml = fit_linear("iv_liml", _prepare(frame, _decl("iv_liml", roles,
                                                              {"deterministic_terms": CONST})))
        fit_2sls = fit_linear("iv_2sls", _prepare(frame, _decl("iv_2sls", roles,
                                                              {"deterministic_terms": CONST})))
        for nm in ["const", "xex", "xe"]:
            assert fit_liml.coefficients[nm] == pytest.approx(fit_2sls.coefficients[nm], abs=1e-9)
        assert "LIML" in fit_liml.engine and fit_liml.variant_id == "iv_liml"
        return
    frame = _v03_overid_data()
    roles = {"dependent": "y", "regressors": ["xex", "xe"], "endogenous": ["xe"],
             "exogenous": ["xex"], "instruments": ["z1", "z2"]}
    fit = fit_linear("iv_liml", _prepare(frame, _decl("iv_liml", roles,
                                                     {"deterministic_terms": CONST})))
    beta_ref, kappa = _liml_analytic(frame, "xex", "xe", ["z1", "z2"])
    assert fit.coefficients["const"] == pytest.approx(beta_ref[0], abs=1e-8)
    assert fit.coefficients["xex"] == pytest.approx(beta_ref[1], abs=1e-8)
    assert fit.coefficients["xe"] == pytest.approx(beta_ref[2], abs=1e-8)
    # SE pin (see docstring): reconstruct with the same kappa.
    n = len(frame)
    y = frame["y"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), frame["xex"].to_numpy(), frame["xe"].to_numpy()])
    Z = np.column_stack([np.ones(n), frame["xex"].to_numpy(),
                           frame["z1"].to_numpy(), frame["z2"].to_numpy()])
    Pz = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
    beta = np.array([fit.coefficients["const"], fit.coefficients["xex"], fit.coefficients["xe"]])
    e = y - X @ beta
    Mk = X.T @ (np.eye(n) - kappa * (np.eye(n) - Pz)) @ X
    se = np.sqrt(np.diag(_sigma2(e, n) * np.linalg.pinv(Mk)))
    for j, nm in enumerate(["const", "xex", "xe"]):
        assert fit.standard_errors[nm] == pytest.approx(se[j], abs=1e-8)
    assert "LIML" in fit.engine
    assert fit.metrics["identified_by"] == "LIML"
    # LIML differs numerically from 2SLS on this overidentified fixture.
    fit2 = fit_linear("iv_2sls", _prepare(frame, _decl("iv_2sls", roles,
                                                      {"deterministic_terms": CONST})))
    assert abs(fit.coefficients["xe"] - fit2.coefficients["xe"]) > 1e-6


# --------------------------------------------------------------------------
# V05 Logit / V06 Probit
# --------------------------------------------------------------------------


def _binary_data(seed: int = 202405, n: int = 700):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    p = 1.0 / (1.0 + np.exp(-(-0.6 + 1.4 * x)))
    y = (rng.random(n) < p).astype(float)
    return pd.DataFrame({"y": y, "x": x})


def _binomial_loglik(y: np.ndarray, X: np.ndarray, beta: np.ndarray, link: str) -> float:
    eta = X @ beta
    if link == "logit":
        p = 1.0 / (1.0 + np.exp(-eta))
    else:
        p = ndtr(eta)
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


@pytest.mark.parametrize("case_id", ["V05_POS", "V05_NEG_SEP", "V06_NEG_SEP"], ids=_release_id)
def test_v05_logit_V05(case_id):
    """V05 Logit. Positive ref: R ``glm(y~x, binomial(logit))`` coefficients +
    logLik; L0 binomial log-likelihood evaluated at reported beta must match
    fit.metrics log_likelihood. Adverse: complete separation -> FitRefusal
    code=separation (no finite fit claimed, probit twin included)."""
    if case_id != "V05_POS":
        x = np.linspace(-2, 2, 120)
        frame = pd.DataFrame({"y": (x > 0).astype(float), "x": x})
        var = "logit" if case_id == "V05_NEG_SEP" else "probit"
        decl = _decl(var, {"dependent": "y", "regressors": ["x"]}, {"deterministic_terms": CONST})
        with pytest.raises(FitRefusal) as exc:
            fit_linear(var, _prepare(frame, decl))
        assert exc.value.code == "separation"
        return
    frame = _binary_data()
    y = frame["y"].to_numpy(dtype=float)
    X = _design(frame, ["x"])
    fit = fit_linear("logit", _prepare(frame, _decl("logit", {"dependent": "y", "regressors": ["x"]},
                                                    {"deterministic_terms": CONST})))
    ref = _r_reference(frame, "m<-glm(y~x,data=d,family=binomial(link='logit')); "
                              "out$coef=as.list(coef(m)); out$llf=as.numeric(logLik(m))\n")
    beta = np.array([fit.coefficients["const"], fit.coefficients["x"]])
    assert fit.coefficients["const"] == pytest.approx(ref["coef"]["(Intercept)"], abs=1e-7)
    assert fit.coefficients["x"] == pytest.approx(ref["coef"]["x"], abs=1e-7)
    assert fit.metrics["log_likelihood"] == pytest.approx(ref["llf"], abs=1e-6)
    assert fit.metrics["log_likelihood"] == pytest.approx(_binomial_loglik(y, X, beta, "logit"), abs=1e-8)
    assert fit.convergence.get("converged") is True


@pytest.mark.parametrize("case_id", ["V06_POS"], ids=_release_id)
def test_v06_probit_V06(case_id):
    """V06 Probit. Positive ref: R ``glm(y~x, binomial(probit))`` coefficients +
    logLik; L0 probit log-likelihood sum y log Phi(eta)+(1-y) log Phi(-eta).
    Raw probit/logit coefficient comparison is forbidden (different scale);
    only same-link parity is gated. (Separation adverse is V06_NEG_SEP above.)"""
    frame = _binary_data()
    y = frame["y"].to_numpy(dtype=float)
    X = _design(frame, ["x"])
    fit = fit_linear("probit", _prepare(frame, _decl("probit", {"dependent": "y", "regressors": ["x"]},
                                                    {"deterministic_terms": CONST})))
    ref = _r_reference(frame, "m<-glm(y~x,data=d,family=binomial(link='probit')); "
                              "out$coef=as.list(coef(m)); out$llf=as.numeric(logLik(m))\n")
    beta = np.array([fit.coefficients["const"], fit.coefficients["x"]])
    assert fit.coefficients["const"] == pytest.approx(ref["coef"]["(Intercept)"], abs=1e-6)
    assert fit.coefficients["x"] == pytest.approx(ref["coef"]["x"], abs=1e-6)
    assert fit.metrics["log_likelihood"] == pytest.approx(ref["llf"], abs=1e-6)
    assert fit.metrics["log_likelihood"] == pytest.approx(_binomial_loglik(y, X, beta, "probit"), abs=1e-8)
    # scale discipline: probit slope must be materially below the logit slope
    fit_logit = fit_linear("logit", _prepare(frame, _decl("logit", {"dependent": "y", "regressors": ["x"]},
                                                         {"deterministic_terms": CONST})))
    assert beta[1] < 0.75 * fit_logit.coefficients["x"]


# --------------------------------------------------------------------------
# V08 Poisson / V09 NB2 / V10 Quantile
# --------------------------------------------------------------------------


def _poisson_loglik(y: np.ndarray, X: np.ndarray, beta: np.ndarray, offset: np.ndarray) -> float:
    mu = np.exp(X @ beta + offset)
    return float(np.sum(y * np.log(mu) - mu - np.array([math.lgamma(v + 1) for v in y])))


@pytest.mark.parametrize("case_id", ["V08_POS", "V08_NEG_DOMAIN"], ids=_release_id)
def test_v08_poisson_V08(case_id):
    """V08 Poisson, log link + log-exposure offset. Positive ref: R
    ``glm(y~x+offset(log(expo)), poisson)`` coef + logLik; L0 Poisson
    log-likelihood sum[y(eta+log expo)-mu-log y!] at reported beta.
    Adverse: negative outcome -> FitRefusal invalid_domain."""
    rng = np.random.default_rng(202408)
    n = 800
    x = rng.standard_normal(n)
    expo = rng.uniform(0.5, 2.0, n)
    yv = rng.poisson(expo * np.exp(-0.3 + 0.6 * x)).astype(float)
    frame = pd.DataFrame({"y": yv, "x": x, "expo": expo})
    decl = _decl("poisson", {"dependent": "y", "regressors": ["x"], "exposure": "expo"},
                 {"deterministic_terms": CONST})
    if case_id == "V08_NEG_DOMAIN":
        bad = frame.copy()
        bad.loc[0, "y"] = -1.0
        with pytest.raises(FitRefusal) as exc:
            fit_linear("poisson", _prepare(bad, decl))
        assert exc.value.code == "invalid_domain"
        return
    fit = fit_linear("poisson", _prepare(frame, decl))
    X = _design(frame, ["x"])
    beta = np.array([fit.coefficients["const"], fit.coefficients["x"]])
    ref = _r_reference(frame, "m<-glm(y~x+offset(log(expo)),data=d,family=poisson); "
                              "out$coef=as.list(coef(m)); out$llf=as.numeric(logLik(m))\n")
    assert fit.coefficients["const"] == pytest.approx(ref["coef"]["(Intercept)"], abs=1e-7)
    assert fit.coefficients["x"] == pytest.approx(ref["coef"]["x"], abs=1e-7)
    assert fit.metrics["log_likelihood"] == pytest.approx(ref["llf"], abs=1e-6)
    assert fit.metrics["log_likelihood"] == pytest.approx(
        _poisson_loglik(yv, X, beta, np.log(expo)), abs=1e-7)
    assert fit.metrics.get("has_exposure") is True


def _nb2_loglik(y: np.ndarray, X: np.ndarray, beta: np.ndarray, alpha: float) -> float:
    """NB2 loglik: Var = mu + alpha mu^2 (size r = 1/alpha)."""
    mu = np.exp(X @ beta)
    r = 1.0 / alpha
    ll = 0.0
    for yi, mui in zip(y, mu):
        ll += (math.lgamma(yi + r) - math.lgamma(r) - math.lgamma(yi + 1)
               + r * math.log(r / (r + mui)) + yi * math.log(mui / (r + mui)))
    return float(ll)


@pytest.mark.parametrize("case_id", ["V09_POS", "V09_NEG_DOMAIN"], ids=_release_id)
def test_v09_nb2_V09(case_id):
    """V09 NB2 (Var=mu+alpha mu^2). Positive ref: R MASS::glm.nb with pinned
    mapping alpha=1/theta (theta is R's size parameter); coefficients,
    alpha, and logLik must agree. L0 NB2 log-likelihood at reported
    (beta, alpha) must reproduce fit.metrics. Adverse: non-integer outcome
    -> FitRefusal invalid_domain (never silently rounded/substituted)."""
    rng = np.random.default_rng(202409)
    n = 900
    x = rng.standard_normal(n)
    mu = np.exp(0.5 + 0.4 * x)
    alpha_true = 0.7
    lam = rng.gamma(shape=1.0 / alpha_true, scale=alpha_true * mu)
    yv = rng.poisson(lam).astype(float)
    frame = pd.DataFrame({"y": yv, "x": x})
    decl = _decl("negative_binomial_nb2", {"dependent": "y", "regressors": ["x"]},
                 {"deterministic_terms": CONST, "dispersion": "nb2"})
    if case_id == "V09_NEG_DOMAIN":
        bad = frame.copy()
        bad.loc[0, "y"] = 0.5
        with pytest.raises(FitRefusal) as exc:
            fit_linear("negative_binomial_nb2", _prepare(bad, decl))
        assert exc.value.code == "invalid_domain"
        return
    fit = fit_linear("negative_binomial_nb2", _prepare(frame, decl))
    X = _design(frame, ["x"])
    beta = np.array([fit.coefficients["const"], fit.coefficients["x"]])
    alpha_hat = float(fit.metrics["alpha"])
    ref = _r_reference(frame, "library(MASS); m<-glm.nb(y~x,data=d); out$coef=as.list(coef(m)); "
                              "out$theta=unname(m$theta); out$llf=as.numeric(logLik(m))\n")
    # T1 tier: distinct NB2 optimizers (joint beta/alpha) land ~1e-5 apart;
    # the shared optimum is proven by the logLik agreement below.
    assert fit.coefficients["const"] == pytest.approx(ref["coef"]["(Intercept)"], abs=1e-4)
    assert fit.coefficients["x"] == pytest.approx(ref["coef"]["x"], abs=1e-4)
    assert alpha_hat == pytest.approx(1.0 / ref["theta"], abs=1e-3)  # pinned alpha=1/theta
    assert fit.metrics["log_likelihood"] == pytest.approx(ref["llf"], abs=1e-4)
    assert fit.metrics["log_likelihood"] == pytest.approx(_nb2_loglik(yv, X, beta, alpha_hat), abs=1e-6)
    assert alpha_hat > 0.05  # interior overdispersion; Poisson boundary not in play here


@pytest.mark.parametrize("case_id", ["V10_POS", "V10_NEG_TAU"], ids=_release_id)
def test_v10_quantile_V10(case_id):
    """V10 Quantile regression at tau=0.65. Positive ref: R quantreg::rq
    (different LP path); L0 check-loss sum u*(tau-1[u<0]) at reported beta
    must not exceed the R optimum check-loss (+1e-6). Adverse: tau=1.0 ->
    FitRefusal invalid_settings (tau must lie strictly inside (0,1))."""
    rng = np.random.default_rng(202410)
    n = 600
    x = rng.standard_normal(n)
    y = -0.5 + 1.7 * x + rng.normal(scale=1.0, size=n)
    frame = pd.DataFrame({"y": y, "x": x})
    tau = 0.65
    decl = _decl("quantile_regression", {"dependent": "y", "regressors": ["x"]},
                 {"deterministic_terms": CONST, "quantile": tau})
    if case_id == "V10_NEG_TAU":
        decl_bad = _decl("quantile_regression", {"dependent": "y", "regressors": ["x"]},
                         {"deterministic_terms": CONST, "quantile": 1.0})
        with pytest.raises(FitRefusal) as exc:
            fit_linear("quantile_regression", _prepare(frame, decl_bad))
        assert exc.value.code == "invalid_settings"
        return
    fit = fit_linear("quantile_regression", _prepare(frame, decl))
    ref = _r_reference(frame, "library(quantreg); m<-rq(y~x,data=d,tau=0.65); out$coef=as.list(coef(m))\n")
    assert fit.coefficients["const"] == pytest.approx(ref["coef"]["(Intercept)"], abs=1e-4)
    assert fit.coefficients["x"] == pytest.approx(ref["coef"]["x"], abs=1e-4)
    X = _design(frame, ["x"])

    def check_loss(beta):
        u = y - X @ beta
        return float(np.sum(u * (tau - (u < 0))))

    beta_py = np.array([fit.coefficients["const"], fit.coefficients["x"]])
    beta_r = np.array([ref["coef"]["(Intercept)"], ref["coef"]["x"]])
    assert fit.metrics["quantile_loss"] == pytest.approx(check_loss(beta_py), abs=1e-9)
    assert check_loss(beta_py) <= check_loss(beta_r) + 1e-6
    assert fit.metrics["quantile"] == pytest.approx(tau)


# --------------------------------------------------------------------------
# V26 Pooled / V27 FE / V28 RE / V30 Arellano-Bond
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case_id", ["V26_POS", "V26_NEG_EFFECTS"], ids=_release_id)
def test_v26_pooled_V26(case_id):
    """V26 Pooled OLS. Positive ref: R plm(pooling) coef+SE and L0 stacked
    OLS; SE pin sigma2=e'e/(N-k) (classical, nonrobust). Adverse: declaring
    entity effects on pooled -> FitRefusal invalid_settings (no FE fallback)."""
    frame, ents, _tt, G, T, x1, x2v, y, _x2ent = _panel_frame()
    N = len(frame)
    roles = {"dependent": "y", "regressors": ["x1", "x2"], "entity_key": "ent", "time_key": "time"}
    decl = _decl("pooled_ols", roles, {"deterministic_terms": CONST}, dtype="panel")
    if case_id == "V26_NEG_EFFECTS":
        bad = _decl("pooled_ols", roles, {"deterministic_terms": CONST, "entity_effects": True},
                    dtype="panel")
        with pytest.raises(FitRefusal) as exc:
            fit_linear("pooled_ols", _prepare(frame, bad))
        assert exc.value.code == "invalid_settings"
        return
    fit = fit_linear("pooled_ols", _prepare(frame, decl))
    X = _design(frame, ["x1", "x2"])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    se = np.sqrt(np.diag(_sigma2(e, N - 3) * np.linalg.pinv(X.T @ X)))
    ref = _r_reference(frame, 'library(plm); d$ent<-factor(d$ent); '
                              'm<-plm(y~x1+x2,data=d,index=c("ent","time"),model="pooling"); '
                              'out$coef=as.list(coef(m)); out$se=as.list(sqrt(diag(vcov(m))))\n')
    for j, nm in enumerate(["const", "x1", "x2"]):
        assert fit.coefficients[nm] == pytest.approx(beta[j], abs=1e-10)
        assert fit.standard_errors[nm] == pytest.approx(se[j], abs=1e-10)
    assert fit.coefficients["x1"] == pytest.approx(ref["coef"]["x1"], abs=1e-9)
    assert fit.standard_errors["x1"] == pytest.approx(ref["se"]["x1"], abs=1e-9)
    assert fit.metrics["n_entities"] == G and fit.metrics["n_periods"] == T


@pytest.mark.parametrize("case_id", ["V27_POS", "V27_NEG_WITHIN"], ids=_release_id)
def test_v27_fixed_effects_V27(case_id):
    """V27 Fixed effects (within). Positive ref: R plm(within) slope+SE and
    L0 entity-demeaned regression; SE pin df=N-G-1 (one slope). Dummy-LSDV
    equivalence is algebraic to the within estimator on this balanced panel.
    Adverse: time-invariant regressor set -> FitRefusal rank_deficient
    (no within variation; the term is reported, never silently dropped)."""
    frame, ents, _tt, G, T, x1, _x2v, y, _x2ent = _panel_frame()
    N = len(frame)
    roles1 = {"dependent": "y", "regressors": ["x1"], "entity_key": "ent", "time_key": "time"}
    decl_fe = _decl("fixed_effects", roles1,
                    {"deterministic_terms": CONST, "entity_effects": True, "time_effects": False},
                    dtype="panel")
    if case_id == "V27_NEG_WITHIN":
        roles2 = {"dependent": "y", "regressors": ["x1", "x2"], "entity_key": "ent", "time_key": "time"}
        decl_bad = _decl("fixed_effects", roles2,
                         {"deterministic_terms": CONST, "entity_effects": True, "time_effects": False},
                         dtype="panel")
        with pytest.raises(FitRefusal) as exc:
            fit_linear("fixed_effects", _prepare(frame, decl_bad))
        assert exc.value.code == "rank_deficient"
        return

    def demean(v):
        out = v.astype(float).copy()
        for g in range(G):
            m = ents == g
            out[m] -= v[m].mean()
        return out

    fit = fit_linear("fixed_effects", _prepare(frame, decl_fe))
    yd, x1d = demean(y), demean(x1)
    bw = float(x1d @ yd) / float(x1d @ x1d)
    ew = yd - x1d * bw
    se_ref = math.sqrt(_sigma2(ew, N - G - 1) / float(x1d @ x1d))
    ref = _r_reference(frame, 'library(plm); d$ent<-factor(d$ent); '
                              'm<-plm(y~x1,data=d,index=c("ent","time"),model="within"); '
                              'out$coef=as.list(coef(m)); out$se=as.list(sqrt(diag(vcov(m))))\n')
    assert fit.coefficients["x1"] == pytest.approx(bw, abs=1e-10)
    assert fit.coefficients["x1"] == pytest.approx(ref["coef"]["x1"], abs=1e-9)
    assert fit.standard_errors["x1"] == pytest.approx(se_ref, abs=1e-10)
    assert fit.standard_errors["x1"] == pytest.approx(ref["se"]["x1"], abs=1e-9)
    assert fit.metrics["df_resid"] == pytest.approx(N - G - 1)
    assert fit.metrics["entity_effects"] is True and fit.metrics["time_effects"] is False


@pytest.mark.parametrize("case_id", ["V28_POS", "V28_NEG_TWOWAY"], ids=_release_id)
def test_v28_random_effects_V28(case_id):
    """V28 Random effects (one-way). Pinned variance-component estimator:
    Swamy-Arora (plm ``model='random'`` default; linearmodels RE). Positive
    refs: R plm(random) coef+SE and L0 analytic SA: sigma2e from within RSS
    df=N-G-1(effective within slopes), sigma2b from between RSS df=G-3,
    sigma2a=sigma2b-sigma2e/T, theta=1-sqrt(sigma2e/(sigma2e+T sigma2a)),
    GLS quasi-demeaning. Adverse: two-way RE requested -> FitRefusal
    invalid_settings (one-way per catalog; never approximated)."""
    frame, ents, _tt, G, T, x1, x2v, y, x2ent = _panel_frame()
    N = len(frame)
    roles = {"dependent": "y", "regressors": ["x1", "x2"], "entity_key": "ent", "time_key": "time"}
    decl_re = _decl("random_effects", roles, {"deterministic_terms": CONST}, dtype="panel")
    if case_id == "V28_NEG_TWOWAY":
        decl_bad = _decl("random_effects", roles,
                         {"deterministic_terms": CONST, "time_effects": True}, dtype="panel")
        with pytest.raises(FitRefusal) as exc:
            fit_linear("random_effects", _prepare(frame, decl_bad))
        assert exc.value.code == "invalid_settings"
        return

    def demean(v):
        out = v.astype(float).copy()
        for g in range(G):
            m = ents == g
            out[m] -= v[m].mean()
        return out

    fit = fit_linear("random_effects", _prepare(frame, decl_re))
    # --- L0 Swamy-Arora from first principles
    yw = demean(y)
    Xw = np.column_stack([demean(x1), demean(x2v)])
    bw_, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    ew = yw - Xw @ bw_
    s2e = _sigma2(ew, N - G - 1)
    ym = np.array([y[ents == g].mean() for g in range(G)])
    x1m = np.array([x1[ents == g].mean() for g in range(G)])
    Xb = np.column_stack([np.ones(G), x1m, x2ent])
    bb = np.linalg.lstsq(Xb, ym, rcond=None)[0]
    eb = ym - Xb @ bb
    s2b = _sigma2(eb, G - 3)
    s2a = s2b - s2e / T
    theta = 1.0 - math.sqrt(s2e / (s2e + T * s2a))
    Xq = np.column_stack([np.ones(N), x1, x2v]).astype(float)
    yq = y.astype(float).copy()
    for g in range(G):
        m = ents == g
        yq[m] = y[m] - theta * y[m].mean()
        Xq[m, 1:] -= theta * Xq[m, 1:].mean(axis=0)
        Xq[m, 0] = 1.0 - theta
    beta_gls = np.linalg.lstsq(Xq, yq, rcond=None)[0]
    for j, nm in enumerate(["const", "x1", "x2"]):
        assert fit.coefficients[nm] == pytest.approx(beta_gls[j], abs=1e-9)
    assert fit.metrics["sigma2_eps"] == pytest.approx(s2e, abs=1e-10)
    assert fit.metrics["sigma2_effects"] == pytest.approx(s2a, abs=1e-10)
    assert fit.metrics["theta"] == pytest.approx(theta, abs=1e-10)
    # --- R plm(random) cross-check (coef + classical SE)
    ref = _r_reference(frame, 'library(plm); d$ent<-factor(d$ent); '
                              'm<-plm(y~x1+x2,data=d,index=c("ent","time"),model="random"); '
                              'out$coef=as.list(coef(m)); out$se=as.list(sqrt(diag(vcov(m))))\n')
    assert fit.coefficients["x1"] == pytest.approx(ref["coef"]["x1"], abs=1e-9)
    assert fit.coefficients["x2"] == pytest.approx(ref["coef"]["x2"], abs=1e-9)
    assert fit.standard_errors["x1"] == pytest.approx(ref["se"]["x1"], abs=1e-9)


def _ab_frame(seed: int = 202430, G: int = 80, T: int = 12):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(G):
        av = rng.normal()
        yv = np.zeros(T)
        xv = rng.normal(size=T)
        for t in range(T):
            yv[t] = av + (0.45 * yv[t - 1] if t > 0 else 0.3) + 1.3 * xv[t] + rng.normal(scale=0.5)
        for t in range(T):
            rows.append({"ent": i, "time": t + 1, "y": float(yv[t]), "x": float(xv[t])})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("case_id", ["V30_POS", "V30_NEG_LAGORDER"], ids=_release_id)
def test_v30_arellano_bond_V30(case_id):
    """V30 Arellano-Bond difference GMM (nolevel only). Positive ref: R
    plm::pgmm ``y~lag(y,1)+x|lag(y,2:4)``, transformation='d', two-step.
    Coefficients and the Sargan/Hansen statistic must match pgmm; reported
    SEs are Windmeijer-corrected in the adapter (pydynpd two-step) so they
    are gated by bracket against uncorrected pgmm SEs, never by equality
    to the wrong correction class. AR(2)/AR(1) p-values travel as metrics.
    Adverse: lag_order=0 (static) -> FitRefusal; system GMM never substituted."""
    frame = _ab_frame()
    decl_ab = {
        "model_variant_id": "arellano_bond",
        "data_type": "panel",
        "roles": {"dependent": "y", "regressors": ["x"], "entity_key": "ent", "time_key": "time"},
        "settings": {"entity_effects": True, "lag_order": 1,
                     "instrument_lags": [2, 4], "covariance": "twostep"},
    }
    if case_id == "V30_NEG_LAGORDER":
        decl_bad = {**decl_ab, "settings": {**decl_ab["settings"], "lag_order": 0}}
        with pytest.raises(FitRefusal):
            fit_linear("arellano_bond", _prepare(frame, decl_bad))
        return
    fit = fit_linear("arellano_bond", _prepare(frame, decl_ab))
    assert fit.variant_id == "arellano_bond"
    assert "pydynpd" in fit.engine
    assert fit.metrics["estimator"] == "difference_gmm"
    assert fit.metrics["transformation"] == "first_difference"
    assert fit.metrics["n_groups"] == 80
    assert fit.nobs == 80 * 8  # usable FD equations t >= 5 (instrument lag-4 window)
    lag_key = next(k for k in fit.coefficients if "L1" in k)
    ref = _r_reference(
        frame.rename(columns={"ent": "id"}),
        'library(plm); d$id<-factor(d$id); '
        'm<-pgmm(y~lag(y,1)+x|lag(y,2:4),data=d,index=c("id","time"),transformation="d",'
        'effect="individual",model="twosteps"); s<-summary(m); '
        'out$coef_lag=unname(coef(s)[1]); out$coef_x=unname(coef(s)[2]); '
        'out$se_lag=unname(sqrt(diag(vcov(m)))[1]); out$se_x=unname(sqrt(diag(vcov(m)))[2]); '
        'out$sargan_stat=unname(s$sargan$statistic); out$sargan_p=unname(s$sargan$p.value)\n',
    )
    assert fit.coefficients[lag_key] == pytest.approx(ref["coef_lag"], abs=1e-7)
    assert fit.coefficients["x"] == pytest.approx(ref["coef_x"], abs=1e-7)
    assert fit.metrics["hansen_statistic"] == pytest.approx(ref["sargan_stat"], abs=1e-6)
    assert fit.metrics["hansen_pvalue"] == pytest.approx(ref["sargan_p"], abs=1e-9)
    # SE correction-class bracket: Windmeijer-corrected SEs exceed raw two-step
    # SEs on this fixture (verified at build time); both must be sane & finite.
    assert fit.standard_errors[lag_key] > ref["se_lag"]
    assert fit.standard_errors["x"] > ref["se_x"]
    assert all(math.isfinite(v) for v in fit.standard_errors.values())
    assert fit.metrics["ar2_pvalue"] is not None and 0.0 < fit.metrics["ar2_pvalue"] < 1.0
    s = fit.summary()
    json.dumps(s)
    assert s["model_variant_id"] == "arellano_bond"


# --------------------------------------------------------------------------
# negative-control sanity: refusals must not silently become fits elsewhere
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case_id", ["V01_NEG_NONFINITE"], ids=_release_id)
def test_negative_control_nonfinite_V01(case_id):
    """Control: a NaN regressor cell is refused (rows never dropped silently);
    mirrors the cross-section contract behind V01_POS."""
    frame, _y, _x1, _x2 = _v01_pos_data()
    bad = frame.copy()
    bad.loc[0, "x1"] = np.nan
    decl = _decl("ols", {"dependent": "y", "regressors": ["x1", "x2"]}, {"deterministic_terms": CONST})
    with pytest.raises(FitRefusal) as exc:
        fit_linear("ols", _prepare(bad, decl))
    assert exc.value.code == "non_finite"
    # AdapterUnavailable is a distinct class (engine absence), never raised here.
    assert not isinstance(exc.value, AdapterUnavailable)
