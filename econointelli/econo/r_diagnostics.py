"""Bounded, safe R subprocess adapter for structural-break and HAC inference.

Two tasks, both served by the single fixed script ``r_diagnostics.R`` next
to this module (strucchange for breaks, sandwich for HAC):

- ``bai_perron_runner(rscript=...)`` returns the injected ``(y, X, *, h,
  max_breaks)`` callable expected by ``econo.diagnostics`` stage 4. It
  computes genuine Bai-Perron dating (BIC-selected global-SSR partition)
  *and* the ``sctest(type="supF")`` statistic/p-value (0 vs >=1 breaks,
  Andrews 1993 asymptotic distribution) in one R call.
- ``hac_covariance(y, X, *, lag=None, prewhite=True, adjust=False)`` returns
  a small typed :class:`HACResult` with the sandwich ``NeweyWest``
  covariance for the OLS fit ``y ~ X - 1`` on exactly the supplied rows.

Safety contract (no formula from untrusted names, ever):

- Inputs are validated *before* any subprocess launches: finite numeric
  arrays only, bounded sizes, strict integer/boolean typing (bool is not
  an int here), ``h`` and ``level`` strictly inside their ranges.
- The R script receives a JSON manifest of numbers only and builds every
  formula from fixed aliases (``v_y``, ``v_x1..v_xk``). No column name,
  setting string, or path from the caller crosses into R source; nothing
  is parsed as a formula on either side.
- Row-scoped: the dataclasses carry no sample id and echo no row identity;
  results describe exactly the rows handed in, in order. ``runner`` rows
  come back as ``breaks`` (0-based segment starts, equal to strucchange's
  1-based last-pre-break observation numbers) plus ``confint`` in the same
  coordinates.
- Subprocess is bounded: scrubbed child environment, fixed timeout,
  captured-and-discarded engine output (never echoed raw, so engine text
  cannot leak identifiers or paths into records).
- R discovery mirrors ``econo.estimators.r_bridge``: ``ECONO_RSCRIPT``
  env var, then the workspace ``.local/R-4.6.2`` convenience path, then
  ``Rscript`` on PATH; package library via ``R_LIBS_USER`` env or the
  workspace ``.local/econo-r-lib`` default when it exists. These are
  conveniences, not runtime requirements.

Failures are typed, never fabricated (same taxonomy as the fit bridge):

- :class:`DiagRefusal` -- the supplied sample/settings cannot support the
  task (non-finite, rank-deficient, too few observations, degenerate
  trimming, infeasible lag...). Carries a machine ``code``.
- :class:`AdapterUnavailable` -- no Rscript or required R package.
- :class:`DiagExecutionError` -- eligible input but the engine failed or
  returned malformed/non-finite output; no partial result is returned.

Results are validated finite and shape-exact on return: break indices are
sorted, inside ``[1, n-1]``, and trim-respecting; partitions cover
``0..selected`` with finite RSS/BIC; supF and its p-value are finite with
``p in [0, 1]``; the HAC covariance is square, symmetric, finite, and
aligned to the named coefficients. A ``FitResult`` is deliberately *not*
returned for diagnostics -- these are scoped inference quantities, not
fits -- except that :class:`BaiPerronResult` is duck-shape-compatible with
the diagnostics stage-4 runner seam (``breaks``, ``confint``, ``bic``,
``rss``, ``supf``, ``supf_pvalue``).
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "AdapterUnavailable",
    "BaiPerronPartition",
    "BaiPerronResult",
    "DiagExecutionError",
    "DiagFailure",
    "DiagRefusal",
    "HACResult",
    "bai_perron",
    "bai_perron_runner",
    "hac_covariance",
]

_ADAPTER = pathlib.Path(__file__).with_name("r_diagnostics.R")
_TIMEOUT_S = 120.0

# Hard input bounds (fail closed before R is even considered).
_MAX_N = 20000
_MAX_K = 50
_MAX_BREAKS = 10
_MAX_PARTITIONS = 11  # 0..10


# ---------------------------------------------------------------------------
# Typed failures (mirrors econo.estimators.fit_contract taxonomy)
# ---------------------------------------------------------------------------

class DiagFailure(ValueError):
    """Base for adapter failures; ``code`` is machine-readable."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class DiagRefusal(DiagFailure):
    """The supplied sample/settings cannot support this diagnostic."""


class AdapterUnavailable(DiagFailure):
    """No usable Rscript or required R package is available."""


class DiagExecutionError(DiagFailure):
    """Eligible input, but the engine failed or returned invalid output."""


def _refuse(code: str, message: str) -> DiagRefusal:
    return DiagRefusal(code, message)


# ---------------------------------------------------------------------------
# Result dataclasses (small, row-scoped, no FitResult)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BaiPerronPartition:
    """One fitted break count: optimal-partition RSS and BIC."""

    breaks: int
    rss: float
    bic: float


@dataclass(frozen=True)
class BaiPerronResult:
    """Bai-Perron dating + supF inference for one supplied (y, X) block.

    ``breaks`` are 0-based segment starts (numerically equal to
    strucchange's 1-based last-pre-break observation numbers, the
    convention diagnostics stage 4 records as ``break_indices``).
    ``confint`` pairs are in the same coordinates. ``supf``/
    ``supf_pvalue`` are the ``sctest(type="supF")`` 0-vs->=1-break test
    (``None`` only when no single break is feasible under the trimming).
    ``partitions`` covers every fitted count ``0..max_breaks`` (or fewer
    when the trimming makes large counts infeasible).
    """

    breaks: tuple[int, ...]
    confint: tuple[tuple[int, int], ...]
    rss: float
    bic: float
    loglik: float
    loglik_df: int
    nobs: int
    nreg: int
    selected_breaks: int
    partitions: tuple[BaiPerronPartition, ...]
    supf: float | None
    supf_pvalue: float | None
    trimming_h: float
    max_breaks: int
    level: float
    warnings: tuple[str, ...] = ()

    # Diagnostics stage-4 runner-seam aliases (duck-compatible accessors).
    @property
    def break_count(self) -> int:
        return len(self.breaks)


@dataclass(frozen=True)
class HACResult:
    """Newey-West HAC covariance for ``y ~ X - 1`` on the supplied rows.

    ``lag`` is the caller-requested truncation (``None`` = sandwich
    ``bwNeweyWest`` default); ``effective_lag`` is the integer actually
    used, echoed back so callers never have to guess the convention.
    Arrays are aligned to ``design_names`` order (fixed aliases only).
    """

    coefficients: tuple[float, ...]
    covariance: np.ndarray
    standard_errors: tuple[float, ...]
    design_names: tuple[str, ...]
    lag: int | None
    effective_lag: int
    prewhite: bool
    adjust: bool
    nobs: int
    nreg: int
    rss: float
    warnings: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Strict input validation (Python side, before any subprocess)
# ---------------------------------------------------------------------------

def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _validate_xy(y, X) -> tuple[np.ndarray, np.ndarray]:
    """Coerce to finite float arrays and enforce the row-scope contract.

    ``y`` must be a 1-D array; ``X`` a 2-D array with the same row count.
    Non-finite, misshapen or oversized input is refused (never trimmed or
    completed silently: row scope must stay exact).
    """
    try:
        ya = np.asarray(y, dtype=float)
    except (TypeError, ValueError):
        raise _refuse("invalid_input", "y must be a numeric vector")
    if ya.ndim != 1 or len(ya) == 0:
        raise _refuse("invalid_input", "y must be a non-empty one-dimensional array")
    try:
        Xa = np.asarray(X, dtype=float)
    except (TypeError, ValueError):
        raise _refuse("invalid_input", "X must be a numeric matrix")
    if Xa.ndim == 1:
        Xa = Xa.reshape(-1, 1)
    if Xa.ndim != 2 or Xa.shape[0] != len(ya):
        raise _refuse("invalid_input", "X rows must align with y")
    if Xa.shape[1] == 0:
        raise _refuse("insufficient_regressors", "at least one regressor is required")
    if len(ya) > _MAX_N:
        raise _refuse("invalid_input", "sample exceeds the adapter size bound")
    if Xa.shape[1] > _MAX_K:
        raise _refuse("invalid_input", "regressor count exceeds the adapter bound")
    if not (np.all(np.isfinite(ya)) and np.all(np.isfinite(Xa))):
        raise _refuse("non_finite_input", "y and X must be finite on every row")
    # Exact rank check: a rank-deficient design cannot support either task.
    rank = int(np.linalg.matrix_rank(Xa))
    if rank < Xa.shape[1]:
        raise _refuse("rank_deficient", "design is rank deficient")
    return ya, Xa


def _validate_h(h: object) -> float:
    if not _is_number(h) or not (0.0 < float(h) < 0.5):
        raise _refuse("invalid_h", "trimming h must be in (0, 0.5)")
    return float(h)


def _validate_max_breaks(max_breaks: object) -> int:
    if not _is_int(max_breaks) or not (0 <= int(max_breaks) <= _MAX_BREAKS):
        raise _refuse("invalid_max_breaks", f"max_breaks must be an integer in [0, {_MAX_BREAKS}]")
    return int(max_breaks)


def _validate_level(level: object) -> float:
    if not _is_number(level) or not (0.0 < float(level) < 1.0):
        raise _refuse("invalid_level", "confidence level must be in (0, 1)")
    return float(level)


def _validate_lag(lag: object, n: int) -> int | None:
    if lag is None:
        return None
    if not _is_int(lag) or int(lag) < 0:
        raise _refuse("invalid_lag", "lag must be null or a non-negative integer")
    if int(lag) >= n:
        raise _refuse("invalid_lag", "lag must be smaller than the sample size")
    return int(lag)


# ---------------------------------------------------------------------------
# R discovery + invocation (mirrors econo.estimators.r_bridge semantics)
# ---------------------------------------------------------------------------

def _workspace_root() -> pathlib.Path:
    # econointelli/econo/r_diagnostics.py -> workspace root is parents[2]
    # relative to the package file (econointelli/econo -> econointelli -> root).
    return pathlib.Path(__file__).resolve().parents[2]


def _rscript() -> pathlib.Path:
    env_path = os.environ.get("ECONO_RSCRIPT")
    if env_path:
        p = pathlib.Path(env_path)
        if p.exists():
            return p
        raise AdapterUnavailable("r_unavailable", "configured Rscript was not found")
    candidates = [
        _workspace_root() / ".local" / "R-4.6.2" / "bin" / "Rscript.exe",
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
        default_lib = _workspace_root() / ".local" / "econo-r-lib"
        if default_lib.is_dir():
            env["R_LIBS_USER"] = str(default_lib)
    return env


def _safe_message(msg: str) -> str:
    """Bounded ASCII-only refusal text; engine text is never echoed raw."""
    out = []
    for ch in msg:
        o = ord(ch)
        if 32 <= o < 127:
            out.append(ch)
    text = "".join(out).strip()
    if len(text) > 240:
        text = text[:240]
    return text or "R diagnostic adapter refused the task"


def _run_r(task: str, payload: dict) -> dict:
    rscript = _rscript()
    if not _ADAPTER.exists():
        raise AdapterUnavailable("r_unavailable", "R diagnostic script is missing")
    child_env = _scrubbed_env()
    with tempfile.TemporaryDirectory(prefix=f"rdiag-{task}-") as td:
        td = pathlib.Path(td)
        manifest = td / "manifest.json"
        result_path = td / "result.json"
        manifest.write_text(json.dumps({
            "task": task,
            "payload": payload,
            "result_path": str(result_path),
        }), encoding="utf-8")
        try:
            proc = subprocess.run(
                [str(rscript), "--vanilla", str(_ADAPTER), str(manifest)],
                capture_output=True, timeout=_TIMEOUT_S, env=child_env,
            )
        except subprocess.TimeoutExpired:
            raise DiagExecutionError("r_timeout", "R diagnostic adapter timed out")
        except FileNotFoundError:
            raise AdapterUnavailable("r_unavailable", "Rscript could not be launched")
        except OSError:
            raise DiagExecutionError("r_launch_failed", "R diagnostic adapter could not be launched")
        if proc.returncode == 4:
            raise AdapterUnavailable("r_unavailable", "required R package is unavailable")
        if proc.returncode == 2:
            rec = _read_result(result_path, strict=False)
            code = str(rec.get("code", "non_estimable"))
            msg = str(rec.get("message", "R diagnostic adapter refused the task"))
            raise _refuse(code, _safe_message(msg))
        if proc.returncode == 3:
            rec = _read_result(result_path, strict=False)
            code = str(rec.get("code", "input_contract"))
            msg = str(rec.get("message", "input contract violation"))
            raise _refuse(code, _safe_message(msg))
        if proc.returncode != 0:
            raise DiagExecutionError("r_engine_error", "R diagnostic adapter failed")
        rec = _read_result(result_path)
        if rec.get("status") != "ok":
            raise DiagExecutionError("r_engine_error", "R diagnostic adapter returned no result")
        if rec.get("task") != task:
            raise DiagExecutionError("r_engine_error", "R diagnostic adapter returned the wrong task")
        return rec


def _read_result(path: pathlib.Path, strict: bool = True) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        if strict:
            raise DiagExecutionError("r_engine_error", "R diagnostic adapter produced no readable result")
        return {}
    if not isinstance(data, dict):
        if strict:
            raise DiagExecutionError("r_engine_error", "R diagnostic adapter produced no readable result")
        return {}
    return data


# ---------------------------------------------------------------------------
# Strict finite result validation + assembly
# ---------------------------------------------------------------------------

def _finite_float(v: object, what: str) -> float:
    if not _is_number(v):
        raise DiagExecutionError("r_engine_error", f"R result {what} is not a finite number")
    return float(v)  # type: ignore[arg-type]


def _int_field(v: object, what: str) -> int:
    if not _is_int(v):
        # jsonlite may serialize whole numbers as floats on some paths
        if isinstance(v, float) and math.isfinite(v) and float(v).is_integer():
            return int(v)
        raise DiagExecutionError("r_engine_error", f"R result {what} is malformed")
    return int(v)  # type: ignore[arg-type]


def _float_list(v: object, what: str) -> list[float]:
    if not isinstance(v, list) or any(not _is_number(x) for x in v):
        raise DiagExecutionError("r_engine_error", f"R result {what} is malformed")
    return [float(x) for x in v]  # type: ignore[union-attr]


def _num_matrix(v: object, what: str, *, rows: int | None = None) -> np.ndarray:
    if not isinstance(v, list):
        raise DiagExecutionError("r_engine_error", f"R result {what} is malformed")
    arr_rows: list[list[float]] = []
    width: int | None = None
    for row in v:
        vals = _float_list(row, what)
        if width is None:
            width = len(vals)
        elif len(vals) != width:
            raise DiagExecutionError("r_engine_error", f"R result {what} has ragged rows")
        arr_rows.append(vals)
    if rows is not None and len(arr_rows) != rows:
        raise DiagExecutionError("r_engine_error", f"R result {what} row count mismatch")
    if not arr_rows:
        return np.empty((0, width or 0), dtype=float)
    arr = np.array(arr_rows, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise DiagExecutionError("r_engine_error", f"R result {what} contains non-finite values")
    return arr


def _assemble_bai_perron(rec: dict, *, n: int, k: int, h: float,
                         max_breaks: int, level: float) -> BaiPerronResult:
    breaks_raw = rec.get("breaks")
    if breaks_raw is None:
        breaks_raw = []
    if not isinstance(breaks_raw, list) or len(breaks_raw) > max_breaks:
        raise DiagExecutionError("r_engine_error", "R result breaks are malformed")
    breaks: list[int] = []
    for b in breaks_raw:
        if not isinstance(b, (int, float)) or isinstance(b, bool) or not math.isfinite(float(b)) \
                or not float(b).is_integer():
            raise DiagExecutionError("r_engine_error", "R result breaks are malformed")
        breaks.append(int(b))
    if breaks != sorted(breaks) or len(set(breaks)) != len(breaks):
        raise DiagExecutionError("r_engine_error", "R result breaks are not strictly increasing")
    # Dating coordinates: 0-based segment starts in [1, n-1], and every
    # segment must respect the trimming (except a 0-break fit).
    min_seg = int(math.floor(h * n))
    bounds = [0] + breaks + [n]
    if any(not (1 <= b <= n - 1) for b in breaks):
        raise DiagExecutionError("r_engine_error", "R result breaks are outside the sample")
    if breaks and any((bounds[i + 1] - bounds[i]) < min_seg for i in range(len(bounds) - 1)):
        # strucchange trims by floor(h*n) segments; allow equality slack of 0
        raise DiagExecutionError("r_engine_error", "R result breaks violate the trimming")
    selected = _int_field(rec.get("selected_breaks"), "selected_breaks")
    if selected != len(breaks):
        raise DiagExecutionError("r_engine_error", "R result selected count does not match breaks")
    rss = _finite_float(rec.get("rss"), "rss")
    bic = _finite_float(rec.get("bic"), "bic")
    loglik = _finite_float(rec.get("loglik"), "loglik")
    loglik_df = _int_field(rec.get("loglik_df"), "loglik_df")
    nobs = _int_field(rec.get("nobs"), "nobs")
    nreg = _int_field(rec.get("nreg"), "nreg")
    if nobs != n or nreg != k:
        raise DiagExecutionError("r_engine_error", "R result dimensions do not match the input")
    if rss < 0 or not (math.isfinite(rss) and math.isfinite(bic)
                      and math.isfinite(loglik)):
        raise DiagExecutionError("r_engine_error", "R result RSS/BIC are invalid")
    # partitions over 0..fitted (<= max_breaks); selected must be the BIC argmin
    parts_raw = rec.get("partitions")
    if not isinstance(parts_raw, list) or not parts_raw or len(parts_raw) > _MAX_PARTITIONS:
        raise DiagExecutionError("r_engine_error", "R result partitions are malformed")
    partitions: list[BaiPerronPartition] = []
    for p in parts_raw:
        if not isinstance(p, dict):
            raise DiagExecutionError("r_engine_error", "R result partitions are malformed")
        pb = _int_field(p.get("breaks"), "partitions.breaks")
        prss = _finite_float(p.get("rss"), "partitions.rss")
        pbic = _finite_float(p.get("bic"), "partitions.bic")
        partitions.append(BaiPerronPartition(breaks=pb, rss=prss, bic=pbic))
    counts = [p.breaks for p in partitions]
    if counts != list(range(len(counts))) or counts[0] != 0 or len(counts) - 1 > max_breaks:
        raise DiagExecutionError("r_engine_error", "R result partition counts are malformed")
    best = min(partitions, key=lambda p: p.bic)
    if best.breaks != selected or best.rss != rss and abs(best.rss - rss) > 1e-9 * max(1.0, abs(rss)):
        raise DiagExecutionError("r_engine_error", "R result BIC selection is inconsistent")
    if abs(best.bic - bic) > 1e-9 * max(1.0, abs(bic)):
        raise DiagExecutionError("r_engine_error", "R result BIC is inconsistent with partitions")
    # confidence intervals: one (lo, hi) per selected break, ordered, in-range
    ci_raw = rec.get("confint") or []
    if not isinstance(ci_raw, list) or len(ci_raw) != len(breaks):
        raise DiagExecutionError("r_engine_error", "R result confidence intervals are malformed")
    confint: list[tuple[int, int]] = []
    for pair, br in zip(ci_raw, breaks):
        if not isinstance(pair, list) or len(pair) != 2:
            raise DiagExecutionError("r_engine_error", "R result confidence intervals are malformed")
        lo = _int_field(pair[0], "confint.lo")
        hi = _int_field(pair[1], "confint.hi")
        if not (0 <= lo <= br <= hi <= n):
            raise DiagExecutionError("r_engine_error", "R result confidence interval is out of range")
        confint.append((lo, hi))
    supf_raw = rec.get("supf")
    supf_p_raw = rec.get("supf_pvalue")
    supf: float | None = None
    supf_p: float | None = None
    if supf_raw is not None or supf_p_raw is not None:
        supf = _finite_float(supf_raw, "supf")
        supf_p = _finite_float(supf_p_raw, "supf_pvalue")
        if supf < 0 or not (0.0 <= supf_p <= 1.0):
            raise DiagExecutionError("r_engine_error", "R result supF values are invalid")
        # Cross-check against the 0/1-break partitions when both are fitted:
        # supF = k * F = (RSS0 - RSS1) * (n - 2k) / RSS1.
        if len(partitions) >= 2:
            rss0 = partitions[0].rss
            rss1 = partitions[1].rss
            if rss1 > 0 and rss0 >= rss1 and n - 2 * k > 0:
                expected = (rss0 - rss1) * (n - 2 * k) / rss1
                if abs(expected - supf) > 1e-6 * max(1.0, abs(supf)):
                    raise DiagExecutionError("r_engine_error", "R result supF is inconsistent with partitions")
    trimming_h = _finite_float(rec.get("trimming_h"), "trimming_h")
    if trimming_h != h:
        raise DiagExecutionError("r_engine_error", "R result trimming does not match the request")
    return BaiPerronResult(
        breaks=tuple(breaks),
        confint=tuple(confint),
        rss=rss,
        bic=bic,
        loglik=loglik,
        loglik_df=loglik_df,
        nobs=nobs,
        nreg=nreg,
        selected_breaks=selected,
        partitions=tuple(partitions),
        supf=supf,
        supf_pvalue=supf_p,
        trimming_h=trimming_h,
        max_breaks=max_breaks,
        level=level,
        warnings=tuple(
            _safe_message(str(w)) for w in (rec.get("warnings") or []) if isinstance(w, str)
        ),
    )


def _assemble_hac(rec: dict, *, n: int, k: int, lag: int | None,
                  prewhite: bool, adjust: bool) -> HACResult:
    coefs = _float_list(rec.get("coefficients"), "coefficients")
    if len(coefs) != k:
        raise DiagExecutionError("r_engine_error", "R result coefficients do not match the design")
    cov = _num_matrix(rec.get("covariance"), "covariance", rows=k)
    if cov.shape != (k, k):
        raise DiagExecutionError("r_engine_error", "R result covariance is not square")
    if not np.allclose(cov, cov.T, rtol=1e-9, atol=1e-12):
        raise DiagExecutionError("r_engine_error", "R result covariance is not symmetric")
    diag = np.diag(cov)
    if np.any(diag < 0):
        raise DiagExecutionError("r_engine_error", "R result covariance has negative variances")
    ses = _float_list(rec.get("standard_errors"), "standard_errors")
    if len(ses) != k:
        raise DiagExecutionError("r_engine_error", "R result standard errors do not match the design")
    expected_se = np.sqrt(np.maximum(diag, 0.0))
    if not np.allclose(np.array(ses), expected_se, rtol=1e-9, atol=1e-12):
        raise DiagExecutionError("r_engine_error", "R result standard errors are inconsistent")
    names_raw = rec.get("design_names")
    if not isinstance(names_raw, list) or len(names_raw) != k \
            or not all(isinstance(x, str) for x in names_raw):
        raise DiagExecutionError("r_engine_error", "R result design names are malformed")
    # Names must be the fixed aliases only (no caller identifier can appear).
    expected_names = [f"v_x{j}" for j in range(1, k + 1)]
    if list(names_raw) != expected_names:
        raise DiagExecutionError("r_engine_error", "R result design names are not the fixed aliases")
    nobs = _int_field(rec.get("nobs"), "nobs")
    nreg = _int_field(rec.get("nreg"), "nreg")
    if nobs != n or nreg != k:
        raise DiagExecutionError("r_engine_error", "R result dimensions do not match the input")
    eff_lag = _int_field(rec.get("effective_lag"), "effective_lag")
    if eff_lag < 0 or eff_lag >= n:
        raise DiagExecutionError("r_engine_error", "R result effective lag is invalid")
    lag_raw = rec.get("lag")
    if lag is None:
        if lag_raw is not None:
            raise DiagExecutionError("r_engine_error", "R result lag does not match the request")
    else:
        if _int_field(lag_raw, "lag") != lag:
            raise DiagExecutionError("r_engine_error", "R result lag does not match the request")
        if eff_lag != lag:
            raise DiagExecutionError("r_engine_error", "R result effective lag does not match the request")
    if bool(rec.get("prewhite")) != prewhite or bool(rec.get("adjust")) != adjust:
        raise DiagExecutionError("r_engine_error", "R result HAC settings do not match the request")
    rss = _finite_float(rec.get("rss"), "rss")
    return HACResult(
        coefficients=tuple(coefs),
        covariance=(cov + cov.T) / 2.0,
        standard_errors=tuple(ses),
        design_names=tuple(names_raw),
        lag=lag,
        effective_lag=eff_lag,
        prewhite=prewhite,
        adjust=adjust,
        nobs=nobs,
        nreg=nreg,
        rss=rss,
        warnings=tuple(
            _safe_message(str(w)) for w in (rec.get("warnings") or []) if isinstance(w, str)
        ),
    )


# ---------------------------------------------------------------------------
# Public tasks
# ---------------------------------------------------------------------------

def bai_perron(y, X, *, h: float = 0.15, max_breaks: int = 5,
               level: float = 0.95) -> BaiPerronResult:
    """Genuine Bai-Perron dating (BIC-selected) + supF inference via R.

    ``y`` is 1-D, ``X`` is ``(n, k)`` with ``k >= 1`` (no intercept is
    forced; include a ones column in ``X`` for an intercept). ``h`` is the
    strucchange trimming fraction and ``max_breaks`` the largest fitted
    break count (BIC selects ``0..max_breaks``). ``level`` is the
    confidence level for break-date intervals. Returns a typed
    :class:`BaiPerronResult` scoped to exactly these rows.
    """
    ya, Xa = _validate_xy(y, X)
    hv = _validate_h(h)
    mb = _validate_max_breaks(max_breaks)
    lv = _validate_level(level)
    n, k = Xa.shape[0], Xa.shape[1]
    min_seg = int(math.floor(hv * n))
    if min_seg <= k:
        raise _refuse(
            "insufficient_observations",
            "trimming leaves segments no larger than the regressor count",
        )
    payload = {
        "data": [[float(ya[i])] + [float(v) for v in Xa[i]] for i in range(n)],
        "h": hv,
        "max_breaks": mb,
        "level": lv,
    }
    rec = _run_r("bai_perron", payload)
    return _assemble_bai_perron(rec, n=n, k=k, h=hv, max_breaks=mb, level=lv)


def bai_perron_runner(*, level: float = 0.95):
    """Return the diagnostics stage-4 injected-runner callable.

    The returned ``runner(y, X, *, h, max_breaks)`` runs one R
    ``bai_perron`` call and returns a :class:`BaiPerronResult` with the
    seam attributes ``breaks``, ``confint``, ``bic``, ``rss``, ``supf``,
    ``supf_pvalue``. Refusals/unavailability raise the typed failures
    above; diagnostics converts an exception into an honest ``error``
    record, never a fabricated finding.
    """
    lv = _validate_level(level)

    def runner(y, X, *, h=0.15, max_breaks=5) -> BaiPerronResult:
        return bai_perron(y, X, h=h, max_breaks=max_breaks, level=lv)

    return runner


def hac_covariance(y, X, *, lag: int | None = None, prewhite: bool = True,
                   adjust: bool = False) -> HACResult:
    """Sandwich ``NeweyWest`` HAC covariance for ``y ~ X - 1`` via R.

    Conventions are pinned explicitly: ``lag=None`` selects sandwich's
    ``bwNeweyWest`` truncation (echoed as ``effective_lag``);
    ``prewhite``/``adjust`` map verbatim onto ``NeweyWest``. Returns a
    typed :class:`HACResult`; no fit object crosses the boundary.
    """
    ya, Xa = _validate_xy(y, X)
    n, k = Xa.shape[0], Xa.shape[1]
    if n <= k + 1:
        raise _refuse("insufficient_observations", "too few rows for a HAC covariance")
    lv = _validate_lag(lag, n)
    if not isinstance(prewhite, bool) or not isinstance(adjust, bool):
        raise _refuse("invalid_settings", "prewhite and adjust must be booleans")
    payload = {
        "data": [[float(ya[i])] + [float(v) for v in Xa[i]] for i in range(n)],
        "lag": lv,
        "prewhite": prewhite,
        "adjust": adjust,
    }
    rec = _run_r("hac", payload)
    return _assemble_hac(rec, n=n, k=k, lag=lv, prewhite=prewhite, adjust=adjust)
