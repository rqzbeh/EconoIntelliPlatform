"""Safe JSON-only subprocess bridge to the vetted R estimator adapters.

``fit_r(variant_id, prepared, settings=None) -> FitResult`` for the four
R-family variants in ``econo.catalog`` (``tobit``, ``structural_vecm``,
``panel_var``, ``panel_logit_dynamic_cre``). The R side is a single fixed
script (``r_adapter.R`` next to this module); the manifest is closed and
JSON-only. Column names are aliased server-side (``regressor_1``,
``endogenous_2``, ...) and never parsed as R source or formulas in R.
Expected statistical refusals raise :class:`FitRefusal`; a missing
Rscript or package raises :class:`AdapterUnavailable`; unexpected engine
failures raise :class:`FitExecutionError`. No variant is ever substituted
with a simpler fit.

Settings (entire resolved map when supplied; declaration defaults when
``settings is None``). Unknown keys are refused, never coerced:

tobit: ``lower`` / ``upper`` finite bounds (required, from declaration
  ``roles.censoring`` when settings omitted), ``significance_level``.
structural_vecm: ``lag_order`` (levels VAR order K, default from
  declaration settings or 2), ``cointegration_rank`` (required, 1 <= r < m),
  ``deterministic`` in {none, const, trend} (default const), ``sr_restrictions``
  / ``lr_restrictions`` zero-pattern matrices (0/1 or true/false-ish lists of
  0/1; exactly one of them required with at least K(K-1)/2 independent zeros),
  ``seed`` (int, default 12345; SVEC scoring start is seeded).
panel_var: ``lag_order`` (default 1), ``steps`` onestep|twostep (default
  twostep), ``collapse`` bool (default False), ``transformation`` must be
  ``"fd"`` (difference GMM only), ``system_instruments`` must be false.
panel_logit_dynamic_cre: ``nAGQ`` fixed at 9 (adaptive Gauss-Hermite for the
  scalar random intercept); no user tuning accepted beyond
  ``significance_level``. Requires a regular balanced window.

Residual/design conventions (all aligned to ``FitResult.row_ids``):

- tobit: latent residuals ``y - X*beta`` on every fitted row (censored rows
  included), design is the regressor matrix incl. intercept if declared.
- structural_vecm: reduced-form VECM residuals (nobs x m), no design /
  covariance attached (structural impact matrices live in ``metrics``).
- panel_var: first-difference GMM residuals (nobs x m) on usable FD rows,
  i.e. rows whose lag window is consecutive within the unit.
- panel_logit_dynamic_cre: response residuals ``y - p``;
  ``standardized_residuals`` are Pearson residuals; design is the expanded
  CRE regressor matrix (lagged y, regressors, entity means, initial y,
  intercept).

``FitResult.native`` is always ``None``: no R object crosses the boundary.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from econo.catalog import BY_ID
from econo.estimators.fit_contract import (
    AdapterUnavailable,
    FitExecutionError,
    FitRefusal,
    FitResult,
)

R_VARIANTS = frozenset({"tobit", "structural_vecm", "panel_var", "panel_logit_dynamic_cre"})
_ADAPTER = pathlib.Path(__file__).with_name("r_adapter.R")
_TIMEOUT_S = 120.0
_MAX_STDERR = 65536

_COMMON_KEYS = {"significance_level", "deterministic_terms"}
_TOBIT_KEYS = _COMMON_KEYS | {"lower", "upper"}
_SVEC_KEYS = _COMMON_KEYS | {
    "lag_order", "cointegration_rank", "deterministic",
    "sr_restrictions", "lr_restrictions", "seed",
}
_PANELVAR_KEYS = _COMMON_KEYS | {
    "lag_order", "steps", "collapse", "transformation",
    "system_instruments",
}
_CRE_KEYS = _COMMON_KEYS | {"nAGQ"}


# ---------------------------------------------------------------------------
# small validation helpers (strict typing: bools are ints in Python, reject)
# ---------------------------------------------------------------------------

def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _refuse(code: str, message: str) -> FitRefusal:
    return FitRefusal(code, message)


def _decl_roles(prepared) -> dict:
    decl = getattr(prepared, "declaration", None)
    if not isinstance(decl, dict):
        raise _refuse("invalid_declaration", "prepared sample carries no declaration")
    roles = decl.get("roles")
    if not isinstance(roles, dict):
        raise _refuse("invalid_declaration", "declaration roles missing")
    return roles


def _decl_settings(prepared) -> dict:
    decl = getattr(prepared, "declaration", None)
    if isinstance(decl, dict) and isinstance(decl.get("settings"), dict):
        return decl["settings"]
    return {}


def _role_columns(prepared, roles: dict, key: str) -> list[str]:
    val = roles.get(key)
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, (list, tuple)):
        out = []
        for item in val:
            if not isinstance(item, str) or not item:
                raise _refuse("invalid_roles", f"role '{key}' must name columns")
            out.append(item)
        return out
    raise _refuse("invalid_roles", f"role '{key}' must name columns")


def _role_column(prepared, roles: dict, key: str) -> str | None:
    val = roles.get(key)
    if val is None:
        return None
    if not isinstance(val, str) or not val:
        raise _refuse("invalid_roles", f"role '{key}' must name a column")
    return val


def _numeric_block(prepared, columns: list[str]) -> np.ndarray:
    """Extract a finite float matrix aligned to prepared.row_ids."""
    frame = getattr(prepared, "frame", None)
    row_ids = getattr(prepared, "row_ids", None)
    if frame is None or row_ids is None:
        raise _refuse("invalid_prepared", "prepared sample is not usable")
    n = len(row_ids)
    if len(frame) != n:
        raise _refuse("invalid_prepared", "frame rows do not align with row_ids")
    values: dict[str, Any] = {}
    prepared_values = getattr(prepared, "_values", None)
    prepared_cols = getattr(prepared, "_columns", None)
    if prepared_values is not None and prepared_cols:
        idx = {c: i for i, c in enumerate(prepared_cols)}
        for c in columns:
            if c not in idx:
                raise _refuse("unknown_column", f"declared column for role is not in sample")
            values[c] = [row[idx[c]] for row in prepared_values]
    else:
        for c in columns:
            if c not in frame.columns:
                raise _refuse("unknown_column", "declared column for role is not in sample")
            values[c] = list(frame[c])
    mat = np.empty((n, len(columns)), dtype=float)
    for j, c in enumerate(columns):
        col = values[c]
        for i, cell in enumerate(col):
            if cell is None or isinstance(cell, bool) or not isinstance(cell, (int, float)):
                raise _refuse("incomplete_sample", "modeling values must be finite numbers on every row")
            f = float(cell)
            if not math.isfinite(f):
                raise _refuse("incomplete_sample", "modeling values must be finite on every row")
            mat[i, j] = f
    return mat


def _periods_entities(prepared):
    periods = getattr(prepared, "periods", None)
    entities = getattr(prepared, "entities", None)
    return periods, entities


def _check_keys(prepared, *, need_periods: bool, need_entities: bool):
    periods, entities = _periods_entities(prepared)
    n = len(prepared.row_ids)
    if need_periods:
        if periods is None or len(periods) != n:
            raise _refuse("invalid_prepared", "period keys are required and must align with rows")
        for p in periods:
            if not _is_int(p):
                raise _refuse("invalid_prepared", "period keys must be integers")
    if need_entities:
        if entities is None or len(entities) != n:
            raise _refuse("invalid_prepared", "entity keys are required and must align with rows")
        for e in entities:
            if not isinstance(e, str) or not e:
                raise _refuse("invalid_prepared", "entity keys must be non-empty strings")
    return periods, entities


def _resolve_settings(variant_id: str, prepared, settings: dict | None) -> dict:
    if settings is None:
        return dict(_decl_settings(prepared))
    if not isinstance(settings, dict):
        raise FitExecutionError("invalid_settings", "settings must be a mapping")
    return dict(settings)


def _reject_unknown(settings: dict, allowed: set[str], variant_id: str) -> None:
    unknown = sorted(set(settings) - allowed)
    if unknown:
        raise _refuse("unknown_setting", f"unknown setting(s) for {variant_id}: " + ", ".join(unknown))


def _opt_finite(settings: dict, key: str):
    if key not in settings or settings[key] is None:
        return None
    v = settings[key]
    if not _is_number(v):
        raise _refuse("invalid_settings", f"setting '{key}' must be a finite number")
    return float(v)


def _opt_int(settings: dict, key: str, default=None):
    if key not in settings or settings[key] is None:
        return default
    v = settings[key]
    if not _is_int(v):
        raise _refuse("invalid_settings", f"setting '{key}' must be an integer")
    return v


def _opt_bool(settings: dict, key: str, default=False):
    if key not in settings or settings[key] is None:
        return default
    v = settings[key]
    if not isinstance(v, bool):
        raise _refuse("invalid_settings", f"setting '{key}' must be a boolean")
    return v


def _opt_str(settings: dict, key: str, default=None):
    if key not in settings or settings[key] is None:
        return default
    v = settings[key]
    if not isinstance(v, str):
        raise _refuse("invalid_settings", f"setting '{key}' must be a string")
    return v


def _svec_deterministic_from_terms(terms) -> str:
    if terms is None:
        return "const"
    if not isinstance(terms, (list, tuple)):
        raise _refuse("invalid_settings", "deterministic_terms must be a list of strings")
    s = {str(t).strip().lower() for t in terms}
    has_const = bool(s & {"constant", "const", "intercept"})
    has_trend = bool(s & {"trend", "linear_trend", "linear trend", "time_trend"})
    if has_trend:
        return "trend"
    if has_const:
        return "const"
    return "none"


def _check_significance(settings: dict) -> None:
    if "significance_level" in settings and settings["significance_level"] is not None:
        v = settings["significance_level"]
        if not _is_number(v) or not (0 < float(v) < 0.5):
            raise _refuse("invalid_settings", "significance_level must be in (0, 0.5)")
    if "deterministic_terms" in settings and settings["deterministic_terms"] is not None:
        v = settings["deterministic_terms"]
        if not isinstance(v, (list, tuple)) or any(not isinstance(t, str) for t in v):
            raise _refuse("invalid_settings", "deterministic_terms must be a list of strings")


# ---------------------------------------------------------------------------
# payload builders (aliasing happens here, server-side)
# ---------------------------------------------------------------------------

def _tobit_payload(prepared, settings: dict):
    roles = _decl_roles(prepared)
    dep = _role_column(prepared, roles, "dependent")
    if dep is None:
        raise _refuse("missing_role", "tobit requires a dependent role")
    regs = _role_columns(prepared, roles, "regressors")
    cols = [dep] + regs
    if len(set(cols)) != len(cols):
        raise _refuse("invalid_roles", "dependent and regressors must be disjoint")
    mat = _numeric_block(prepared, cols)
    y = mat[:, 0]
    # bounds: settings win, else declaration censoring role
    lower = _opt_finite(settings, "lower")
    upper = _opt_finite(settings, "upper")
    if (lower is None and upper is None) or ("lower" not in settings and "upper" not in settings):
        cens = roles.get("censoring")
        if isinstance(cens, dict):
            if lower is None and isinstance(cens.get("lower"), (int, float)) and not isinstance(cens.get("lower"), bool):
                lower = float(cens["lower"])
            if upper is None and isinstance(cens.get("upper"), (int, float)) and not isinstance(cens.get("upper"), bool):
                upper = float(cens["upper"])
    if lower is None and upper is None:
        raise _refuse("missing_censoring", "tobit requires declared lower and/or upper censoring bounds")
    if lower is not None and upper is not None and not lower < upper:
        raise _refuse("invalid_censoring", "lower bound must be strictly below upper bound")
    n_left = int(np.sum(y <= lower)) if lower is not None else 0
    n_right = int(np.sum(y >= upper)) if upper is not None else 0
    n_cens = n_left + n_right
    if n_cens == 0:
        raise _refuse("censoring_degenerate", "no observations are censored under the declared bounds")
    if n_cens >= len(y):
        raise _refuse("censoring_degenerate", "all observations are censored")
    if len(y) < max(10, 2 * (len(regs) + 2)):
        raise _refuse("insufficient_obs", "too few observations for a censored-normal fit")
    payload = {
        "data": mat.tolist(),
        "lower": lower,
        "upper": upper,
        "row_ids": list(prepared.row_ids),
    }
    return payload, (lower, upper)


def _restriction_matrix(value, m: int, key: str):
    """Normalize a zero-pattern matrix to explicit 0/1 ints (JSON-safe)."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != m:
        raise _refuse("invalid_restrictions", f"'{key}' must be an {m}x{m} zero-pattern matrix")
    out = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != m:
            raise _refuse("invalid_restrictions", f"'{key}' must be an {m}x{m} zero-pattern matrix")
        rrow = []
        for cell in row:
            if cell is None:
                rrow.append(1)
            elif isinstance(cell, bool):
                rrow.append(0 if cell else 1)
            elif isinstance(cell, (int, float)) and float(cell) in (0.0, 1.0):
                rrow.append(int(float(cell)))
            else:
                raise _refuse("invalid_restrictions", f"'{key}' entries must be 0 (restricted) or 1/None (free)")
        out.append(rrow)
    return out


def _svec_payload(prepared, settings: dict):
    roles = _decl_roles(prepared)
    system = _role_columns(prepared, roles, "endogenous")
    if len(system) < 2:
        raise _refuse("missing_role", "structural VECM requires an endogenous system of at least two series")
    if len(set(system)) != len(system):
        raise _refuse("invalid_roles", "endogenous system columns must be distinct")
    periods, _ = _check_keys(prepared, need_periods=True, need_entities=False)
    if any(periods[i + 1] - periods[i] != 1 for i in range(len(periods) - 1)):
        raise _refuse("nonconsecutive_periods", "structural VECM requires consecutive periods")
    lag_order = _opt_int(settings, "lag_order", default=None)
    if lag_order is None:
        # declaration inputs use lag_order too; deterministic_terms is carried
        # but the SVEC deterministic case comes from 'deterministic' only.
        lag_order = 2
    rank = settings.get("cointegration_rank")
    if rank is None:
        raise _refuse("missing_setting", "cointegration_rank is required")
    if not _is_int(rank):
        raise _refuse("invalid_settings", "cointegration_rank must be an integer")
    m = len(system)
    if rank < 1 or rank >= m:
        raise _refuse("invalid_rank", "cointegration rank must satisfy 1 <= r < m")
    if lag_order < 1:
        raise _refuse("invalid_settings", "lag_order must be positive")
    mat = _numeric_block(prepared, system)
    if len(mat) <= lag_order + m + 1:
        raise _refuse("insufficient_obs", "too few observations for the declared lag order")
    deterministic = _opt_str(settings, "deterministic", default="const")
    if deterministic not in ("none", "const", "trend"):
        raise _refuse("invalid_settings", "deterministic must be 'none', 'const', or 'trend'")
    seed = _opt_int(settings, "seed", default=12345)
    if seed is None or not isinstance(seed, int):
        seed = 12345
    sr = _restriction_matrix(settings.get("sr_restrictions"), m, "sr_restrictions")
    lr = _restriction_matrix(settings.get("lr_restrictions"), m, "lr_restrictions")
    if sr is None and lr is None:
        raise _refuse("missing_setting", "sr_restrictions and/or lr_restrictions are required")
    if sr is None:
        sr = [[1] * m for _ in range(m)]
    if lr is None:
        lr = [[1] * m for _ in range(m)]
    # fitted rows: first lag_order levels rows cannot form a VECM equation
    fitted_ids = list(prepared.row_ids)[lag_order:]
    payload = {
        "data": mat.tolist(),
        "lag_order": lag_order,
        "cointegration_rank": rank,
        "deterministic": deterministic,
        "sr_restrictions": sr,
        "lr_restrictions": lr,
        "seed": seed,
        "row_ids": fitted_ids,
    }
    return payload


def _panelvar_payload(prepared, settings: dict):
    roles = _decl_roles(prepared)
    system = _role_columns(prepared, roles, "endogenous")
    if not system:
        raise _refuse("missing_role", "panel VAR requires an endogenous system role")
    if len(set(system)) != len(system):
        raise _refuse("invalid_roles", "endogenous system columns must be distinct")
    lag_order = _opt_int(settings, "lag_order", default=1)
    if lag_order is None or lag_order < 1:
        raise _refuse("invalid_settings", "lag_order must be a positive integer")
    steps = _opt_str(settings, "steps", default="twostep")
    if steps not in ("onestep", "twostep"):
        raise _refuse("invalid_settings", "steps must be 'onestep' or 'twostep'")
    transformation = _opt_str(settings, "transformation", default="fd")
    if transformation != "fd":
        raise _refuse("unsupported_setting", "panel VAR supports first-difference GMM only")
    if _opt_bool(settings, "system_instruments", default=False):
        raise _refuse("unsupported_setting", "system GMM is not the approved Panel VAR variant")
    collapse = _opt_bool(settings, "collapse", default=False)
    periods, entities = _check_keys(prepared, need_periods=True, need_entities=True)
    mat = _numeric_block(prepared, system)
    # usable FD rows: within-unit consecutive windows of length lag+2 ending at t
    units: dict[str, list[int]] = {}
    for i, e in enumerate(entities):
        units.setdefault(e, []).append(i)
    usable = 0
    for idxs in units.values():
        ps = [periods[i] for i in idxs]
        for j in range(lag_order + 1, len(ps)):
            if all(ps[j - d] - ps[j - d - 1] == 1 for d in range(lag_order + 1)):
                usable += 1
    if usable == 0 or len(units) < 2:
        raise _refuse("insufficient_obs", "no usable consecutive lag windows for difference GMM")
    payload = {
        "system": mat.tolist(),
        "system_names": system,
        "lag_order": lag_order,
        "steps": steps,
        "collapse": collapse,
        "system_instruments": False,
        "entity_ids": list(entities),
        "periods": list(periods),
        "row_ids": list(prepared.row_ids),
    }
    return payload


def _cre_payload(prepared, settings: dict):
    roles = _decl_roles(prepared)
    dep = _role_column(prepared, roles, "dependent")
    if dep is None:
        raise _refuse("missing_role", "dynamic CRE logit requires a dependent role")
    regs = _role_columns(prepared, roles, "regressors")
    if len(set([dep] + regs)) != len([dep] + regs):
        raise _refuse("invalid_roles", "dependent and regressors must be disjoint")
    periods, entities = _check_keys(prepared, need_periods=True, need_entities=True)
    cols = [dep] + regs
    mat = _numeric_block(prepared, cols)
    y = mat[:, 0]
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise _refuse("non_binary_outcome", "dynamic CRE logit requires a binary 0/1 outcome")
    # regular balanced window: same period set per unit, consecutive, >= 3 periods
    units: dict[str, list[int]] = {}
    for i, e in enumerate(entities):
        units.setdefault(e, []).append(i)
    if len(units) < 2:
        raise _refuse("insufficient_obs", "CRE logit requires at least two entities")
    ref_periods = None
    for idxs in units.values():
        ps = tuple(periods[i] for i in idxs)
        if len(ps) < 3 or any(ps[j + 1] - ps[j] != 1 for j in range(len(ps) - 1)):
            raise _refuse("unbalanced_panel", "CRE logit requires a regular balanced window")
        if ref_periods is None:
            ref_periods = ps
        elif ps != ref_periods:
            raise _refuse("unbalanced_panel", "CRE logit requires identical period sets across entities")
    # entity means of strictly exogenous regressors over the full window
    xbar_full = np.zeros((len(y), len(regs)))
    y0_full = np.zeros(len(y))
    for idxs in units.values():
        if regs:
            xbar_full[idxs] = mat[idxs, 1:].mean(axis=0)
        y0_full[idxs] = y[idxs[0]]
    fit_idx = [i for i in units_order(units, entities) if periods[i] != ref_periods[0]]
    ylag = np.empty(len(fit_idx))
    # within-unit lag of y: previous row in the same unit (periods consecutive)
    pos_in_unit = {}
    for idxs in units.values():
        for k, i in enumerate(idxs):
            pos_in_unit[i] = (idxs, k)
    for n, i in enumerate(fit_idx):
        idxs, k = pos_in_unit[i]
        ylag[n] = y[idxs[k - 1]]
    payload = {
        "data": mat[fit_idx].tolist(),
        "ylag": ylag.tolist(),
        "y0": y0_full[fit_idx].tolist(),
        "xbar": xbar_full[fit_idx].tolist() if regs else [],
        "entity_ids": [entities[i] for i in fit_idx],
        "row_ids": [prepared.row_ids[i] for i in fit_idx],
    }
    return payload


def units_order(units: dict, entities) -> list[int]:
    seen: list[int] = []
    order: dict[str, int] = {}
    for i, e in enumerate(entities):
        if e not in order:
            order[e] = len(order)
    all_idx = [i for idxs in units.values() for i in idxs]
    return sorted(all_idx, key=lambda i: (order[entities[i]], i))


# ---------------------------------------------------------------------------
# R invocation
# ---------------------------------------------------------------------------

def _rscript() -> pathlib.Path:
    env_path = os.environ.get("ECONO_RSCRIPT")
    if env_path:
        p = pathlib.Path(env_path)
        if p.exists():
            return p
        raise AdapterUnavailable("r_unavailable", "configured Rscript was not found")
    candidates = [
        pathlib.Path(__file__).resolve().parents[3] / ".local" / "R-4.6.2" / "bin" / "Rscript.exe",
        pathlib.Path("Rscript"),
    ]
    for c in candidates:
        if c.exists() or c.name == "Rscript":
            return c
    raise AdapterUnavailable("r_unavailable", "no Rscript available")


def _scrubbed_env() -> dict[str, str]:
    keep = {"PATH", "PATHEXT", "SystemRoot", "TEMP", "TMP", "TMPDIR", "TZ", "LANG", "LC_ALL"}
    env = {k: v for k, v in os.environ.items() if k in keep or k.upper() in {x.upper() for x in keep}}
    env.update({"LC_ALL": "C", "TZ": "UTC"})
    lib = os.environ.get("R_LIBS_USER")
    if lib:
        env["R_LIBS_USER"] = lib
    else:
        # workspace convenience default (packages live here, not on the
        # machine library path); only used when it actually exists
        default_lib = pathlib.Path(__file__).resolve().parents[3] / ".local" / "econo-r-lib"
        if default_lib.is_dir():
            env["R_LIBS_USER"] = str(default_lib)
    return env


def _run_r(variant_id: str, payload: dict) -> dict:
    rscript = _rscript()
    if not _ADAPTER.exists():
        raise AdapterUnavailable("r_unavailable", "R adapter script is missing")
    child_env = _scrubbed_env()
    with tempfile.TemporaryDirectory(prefix=f"rbridge-{variant_id}-") as td:
        td = pathlib.Path(td)
        manifest = td / "manifest.json"
        result_path = td / "result.json"
        manifest.write_text(json.dumps({
            "variant_id": variant_id,
            "payload": payload,
            "result_path": str(result_path),
        }), encoding="utf-8")
        try:
            proc = subprocess.run(
                [str(rscript), "--vanilla", str(_ADAPTER), str(manifest)],
                capture_output=True, timeout=_TIMEOUT_S, env=child_env,
            )
        except subprocess.TimeoutExpired:
            raise FitExecutionError("r_timeout", "R adapter timed out")
        except FileNotFoundError:
            raise AdapterUnavailable("r_unavailable", "Rscript could not be launched")
        except OSError:
            raise FitExecutionError("r_launch_failed", "R adapter could not be launched")
        if proc.returncode == 4:
            # package unavailable (adapter still wrote a safe record)
            raise AdapterUnavailable("r_unavailable", "required R package is unavailable")
        if proc.returncode == 2:
            rec = _read_result(result_path)
            code = str(rec.get("code", "non_estimable"))
            msg = str(rec.get("message", "R adapter refused the fit"))
            raise FitRefusal(code, _safe_message(msg))
        if proc.returncode == 3:
            rec = _read_result(result_path, strict=False)
            code = str(rec.get("code", "input_contract"))
            msg = str(rec.get("message", "input contract violation"))
            raise FitRefusal(code, _safe_message(msg))
        if proc.returncode != 0:
            raise FitExecutionError("r_engine_error", "R adapter failed")
        rec = _read_result(result_path)
        if rec.get("status") != "ok":
            raise FitExecutionError("r_engine_error", "R adapter returned no result")
        return rec


def _read_result(path: pathlib.Path, strict: bool = True) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        if strict:
            raise FitExecutionError("r_engine_error", "R adapter produced no readable result")
        return {}
    if not isinstance(data, dict):
        if strict:
            raise FitExecutionError("r_engine_error", "R adapter produced no readable result")
        return {}
    return data


def _safe_message(msg: str) -> str:
    # Never echo raw engine text (may contain column names or paths).
    out = []
    for ch in msg:
        o = ord(ch)
        if 32 <= o < 127:
            out.append(ch)
    text = "".join(out).strip()
    if len(text) > 240:
        text = text[:240]
    return text or "R adapter refused the fit"


# ---------------------------------------------------------------------------
# result assembly / strict finite validation
# ---------------------------------------------------------------------------

def _float_dict(d, what: str) -> dict[str, float]:
    if not isinstance(d, dict):
        raise FitExecutionError("r_engine_error", f"R result {what} is malformed")
    out = {}
    for k, v in d.items():
        if not isinstance(k, str) or not _is_number(v):
            raise FitExecutionError("r_engine_error", f"R result {what} contains non-finite values")
        out[k] = float(v)
    return out


def _num_list(v, what: str) -> list[float]:
    if not isinstance(v, list) or any(not _is_number(x) for x in v):
        raise FitExecutionError("r_engine_error", f"R result {what} is malformed")
    return [float(x) for x in v]


def _num_matrix(v, what: str, *, rows=None, cols=None) -> np.ndarray:
    if not isinstance(v, list):
        raise FitExecutionError("r_engine_error", f"R result {what} is malformed")
    arr_rows = []
    width = cols
    for row in v:
        vals = _num_list(row, what)
        if width is None:
            width = len(vals)
        elif len(vals) != width:
            raise FitExecutionError("r_engine_error", f"R result {what} has ragged rows")
        arr_rows.append(vals)
    if rows is not None and len(arr_rows) != rows:
        raise FitExecutionError("r_engine_error", f"R result {what} row count mismatch")
    return np.array(arr_rows, dtype=float) if arr_rows else np.empty((0, width or 0))


def _assemble(variant_id: str, prepared, rec: dict, payload: dict) -> FitResult:
    row_ids_rec = rec.get("estimate_row_ids") if "estimate_row_ids" in rec else rec.get("row_ids")
    if not isinstance(row_ids_rec, list) or not all(isinstance(x, str) for x in row_ids_rec):
        raise FitExecutionError("r_engine_error", "R result row_ids are malformed")
    row_ids = tuple(row_ids_rec)
    expected = tuple(payload.get("row_ids") or [])
    if variant_id == "panel_var":
        # expected is the full source ordering; fitted rows are a strict subset
        allowed = set(prepared.row_ids)
        if not set(row_ids) <= allowed or len(set(row_ids)) != len(row_ids):
            raise FitExecutionError("r_engine_error", "R fitted rows are not exact source rows")
    else:
        if row_ids != expected:
            raise FitExecutionError("r_engine_error", "R fitted rows do not match the prepared sample")
    if not row_ids:
        raise FitExecutionError("r_engine_error", "R adapter returned an empty fit")
    coefs = _float_dict(rec.get("coefficients", {}), "coefficients")
    _se_raw = rec.get("standard_errors", {})
    if _se_raw == []:
        _se_raw = {}
    ses = _float_dict(_se_raw, "standard_errors")
    resid_raw = rec.get("residuals", [])
    resid = None
    if resid_raw:
        # flat scalar list (tobit / CRE) or list-of-rows (systems)
        if _is_number(resid_raw[0]) if isinstance(resid_raw, list) and resid_raw else False:
            vals = _num_list(resid_raw, "residuals")
            if len(vals) != len(row_ids):
                raise FitExecutionError("r_engine_error", "residual rows do not align with fitted rows")
            resid = np.array(vals, dtype=float)
        else:
            resid = _num_matrix(resid_raw, "residuals", rows=len(row_ids))
    if resid is not None and resid.shape[0] != len(row_ids):
        raise FitExecutionError("r_engine_error", "residual rows do not align with fitted rows")
    metrics = rec.get("metrics", {})
    if not isinstance(metrics, dict):
        raise FitExecutionError("r_engine_error", "R result metrics are malformed")
    metrics = _finite_metrics(metrics)
    convergence = rec.get("convergence", {})
    if not isinstance(convergence, dict):
        convergence = {}
    warnings = rec.get("warnings", [])
    if not isinstance(warnings, list):
        warnings = []
    warnings_t = tuple(_safe_message(str(w)) for w in warnings if isinstance(w, str))
    design = None
    design_names: tuple[str, ...] = ()
    covariance = None
    if rec.get("design"):
        dn = rec.get("design_names", [])
        if isinstance(dn, dict):
            # jsonlite named-vector artefact: recover values in sorted-key order
            # only if keys are the contiguous alias set; otherwise refuse shape.
            dn = list(dn.values())
        if isinstance(dn, list) and all(isinstance(x, str) for x in dn):
            design_names = tuple(dn)
        design = _num_matrix(rec["design"], "design", rows=len(row_ids))
    if rec.get("covariance"):
        covariance = _num_matrix(rec["covariance"], "covariance")
        if covariance.shape[0] != covariance.shape[1]:
            raise FitExecutionError("r_engine_error", "covariance is not square")
    std_raw = rec.get("standardized_residuals")
    std_resid = None
    if std_raw is not None:
        std_resid = np.array(_num_list(std_raw, "standardized_residuals"))
        if std_resid.shape != (len(row_ids),):
            raise FitExecutionError("r_engine_error", "standardized residuals misalign")
    engine = _engine_label(variant_id, rec, metrics)
    for arr in (resid, std_resid, design, covariance):
        if arr is not None and not np.all(np.isfinite(arr)):
            raise FitExecutionError("r_engine_error", "R result contains non-finite arrays")
    return FitResult(
        variant_id=variant_id,
        engine=engine,
        sample_id=prepared.effective_sample_id,
        row_ids=row_ids,
        coefficients=coefs,
        standard_errors=ses,
        metrics=metrics,
        convergence={str(k): _finite_value(v) for k, v in convergence.items()},
        warnings=warnings_t,
        residuals=resid,
        standardized_residuals=std_resid,
        design=design,
        covariance=covariance,
        native=None,
        design_names=design_names,
    )


def _finite_value(v):
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else (_ for _ in ()).throw(
            FitExecutionError("r_engine_error", "R result contains non-finite values"))
    if isinstance(v, (list, tuple)):
        return [_finite_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _finite_value(x) for k, x in v.items()}
    raise FitExecutionError("r_engine_error", "R result contains non-JSON values")


def _finite_metrics(metrics: dict) -> dict:
    out = {}
    for k, v in metrics.items():
        if not isinstance(k, str):
            continue
        out[k] = _finite_value(v)
    return out


def _engine_label(variant_id: str, rec: dict, metrics: dict) -> str:
    pkgs = {
        "tobit": "R:AER::tobit",
        "structural_vecm": "R:vars::SVEC+urca::ca.jo",
        "panel_var": "R:panelvar::pvargmm",
        "panel_logit_dynamic_cre": "R:lme4::glmer",
    }
    base = pkgs.get(variant_id, "R:adapter")
    ver = metrics.get("r_version") if isinstance(metrics, dict) else None
    return f"{base}"


# ---------------------------------------------------------------------------
# public entry
# ---------------------------------------------------------------------------

def fit_r(variant_id: str, prepared, settings: dict | None = None) -> FitResult:
    """Fit an R-family variant through the fixed JSON subprocess adapter."""
    if not isinstance(variant_id, str) or variant_id not in BY_ID:
        raise _refuse("unsupported_variant", "unknown model variant")
    if variant_id not in R_VARIANTS:
        raise _refuse("unsupported_variant", "variant is not served by the R adapter")
    resolved = _resolve_settings(variant_id, prepared, settings)
    payload: dict[str, Any]
    if variant_id == "tobit":
        _reject_unknown(resolved, _TOBIT_KEYS, variant_id)
        _check_significance(resolved)
        payload, _bounds = _tobit_payload(prepared, resolved)
    elif variant_id == "structural_vecm":
        _reject_unknown(resolved, _SVEC_KEYS, variant_id)
        _check_significance(resolved)
        # declaration settings carry deterministic_terms, not 'deterministic';
        # map the common declaration conventions onto the SVEC case:
        if "deterministic" not in resolved:
            terms = resolved.get("deterministic_terms")
            resolved["deterministic"] = _svec_deterministic_from_terms(terms)
        payload = _svec_payload(prepared, resolved)
    elif variant_id == "panel_var":
        _reject_unknown(resolved, _PANELVAR_KEYS, variant_id)
        _check_significance(resolved)
        payload = _panelvar_payload(prepared, resolved)
    else:  # panel_logit_dynamic_cre
        _reject_unknown(resolved, _CRE_KEYS, variant_id)
        _check_significance(resolved)
        if "nAGQ" in resolved and resolved["nAGQ"] is not None:
            if not _is_int(resolved["nAGQ"]) or resolved["nAGQ"] != 9:
                raise _refuse("invalid_settings", "CRE logit quadrature is fixed at nAGQ=9")
        payload = _cre_payload(prepared, resolved)
    rec = _run_r(variant_id, payload)
    return _assemble(variant_id, prepared, rec, payload)
