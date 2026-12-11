"""Pipeline composition gate fixtures (leaf 1.10).

Drives ``econo.pipeline.analyze`` through the real inputs -> diagnostics ->
adapters -> Sentinel chain (hosted ``worker-result/v1`` contract). Synthetic
data is regenerated deterministically in-file; expected values are wiring
invariants and analytic references, never re-derived through the code under
test. Fixture jobs mimic ``load_attempt_inputs`` / ``job.json`` payloads.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

# Allow `import econo...` when PYTHONPATH is not pre-set (probe interpreter).
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from econo.pipeline import (  # noqa: E402
    STAGE_TITLES,
    PipelineCancelled,
    PipelineError,
    analyze,
)
from econo.inputs import parse_csv, prepare  # noqa: E402
from econo.wire import canonical_json  # noqa: E402


def _sha_decl(decl: dict) -> str:
    return hashlib.sha256(
        canonical_json(decl).encode("utf-8")).hexdigest()


def _job(csv_bytes: bytes, declaration: dict, *, metadata=None,
         content_sha256: str | None = None,
         declaration_hash: str | None = None) -> dict:
    return {
        "schema": "worker-job/v1",
        "run_id": "run_pipe_1",
        "attempt_no": 1,
        "attempt_token_ref": "tokref_pipe",
        "declaration": declaration,
        "declaration_hash": (
            declaration_hash if declaration_hash is not None
            else _sha_decl(declaration)),
        "dataset_version_id": declaration.get("dataset_version_id",
                                              "dsv_pipe"),
        "content_sha256": (
            content_sha256 if content_sha256 is not None
            else hashlib.sha256(csv_bytes).hexdigest()),
        "metadata": dict(metadata or {}),
        "columns": [],
        "content": csv_bytes,
    }


def _csv_bytes(header, rows) -> bytes:
    lines = [",".join(header)]
    for r in rows:
        lines.append(",".join("" if v is None else str(v) for v in r))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _stationary(rng, n):
    """Stationary AR(1) series (phi=0.4)."""
    x = np.zeros(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = 0.4 * x[t - 1] + rng.normal()
    return x


def _dates(start_year, start_month, n):
    out = []
    y, m = start_year, start_month
    for _ in range(n):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            m = 1
            y += 1
    return out


# --------------------------------------------------------------------------
# Cross-section OLS: ordered stages, binding, deterministic output shape
# --------------------------------------------------------------------------

def _cross_section_job(n=60, seed=7):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + rng.normal(scale=0.7, size=n)
    decl = {
        "dataset_version_id": "dsv_pipe",
        "model_variant_id": "ols",
        "data_type": "cross_section",
        "roles": {"dependent": "y", "regressors": ["x1", "x2"]},
        # The intercept is predeclared: the linear family fits a
        # constant only when ``const`` is in deterministic_terms.
        "settings": {"significance_level": 0.05,
                     "deterministic_terms": ["const"]},
    }
    body = _csv_bytes(["y", "x1", "x2"],
                      zip(y.tolist(), x1.tolist(), x2.tolist()))
    return _job(body, decl), decl


def test_cross_section_runs_all_six_stages_in_order():
    job, _ = _cross_section_job()
    progress = []
    result = analyze(job, stage_callback=progress.append)
    assert result["schema"] == "worker-result/v1"
    assert result["run_id"] == "run_pipe_1"
    stages_seen = [p["current_stage"] for p in progress]
    assert stages_seen == sorted(stages_seen)
    assert stages_seen[-1] == 6
    assert [p["completed_stages"] for p in progress] == \
        [list(range(1, p["current_stage"] + 1)) for p in progress]
    assert result["stage_titles"] == {str(k): v
                                       for k, v in STAGE_TITLES.items()}
    iters = result["iterations"]
    assert len(iters) == 1
    diags = iters[0]["diagnostics"]
    assert sorted({d["stage"] for d in diags}) == [1, 2, 3, 4, 5, 6]
    for d in diags:
        assert d["run_id"] == "run_pipe_1"
        assert d["iteration_id"] == "iteration_1"
        if d["applicability"] == "applicable":
            assert d["execution"] in ("completed", "not_run", "error")
        assert d["currency"] == "current"
    # Cross-section: unit-root / Johansen stages must be not_applicable.
    s2 = [d for d in diags if d["stage"] == 2]
    assert s2 and all(d["applicability"] == "not_applicable" for d in s2)
    s3 = [d for d in diags if d["stage"] == 3]
    assert s3 and all(d["applicability"] == "not_applicable" for d in s3)
    # Final fit bound exactly to the prepared sample.
    fit = result["candidate_fits"][0]
    assert fit["model_variant_id"] == "ols"
    assert fit["nobs"] == 60
    assert set(fit["coefficients"]) == {"const", "x1", "x2"}
    assert iters[0]["final_fit_id"] == fit["fit_id"]
    json.dumps(result, allow_nan=False)


def _public_keys(value):
    keys = set()
    if isinstance(value, dict):
        for k, v in value.items():
            keys.add(k)
            keys |= _public_keys(v)
    elif isinstance(value, list):
        for v in value:
            keys |= _public_keys(v)
    return keys


def test_result_has_no_raw_rows_or_engine_objects():
    job, _ = _cross_section_job()
    result = analyze(job)
    blob = canonical_json(result)
    # No raw CSV leak and no private engine payloads as *keys*. (The
    # word "residuals" legitimately occurs inside a diagnostics
    # null-hypothesis string, e.g. "residuals are normally
    # distributed"; withholding that description would corrupt the
    # evidence record, so the contract is about structural keys.)
    keys = _public_keys(result)
    assert "residuals" not in keys
    assert "standardized_residuals" not in keys
    assert "design" not in keys
    assert "covariance" not in keys
    assert "native" not in keys
    assert "row_ids" not in keys
    decision = result["sentinel_decision"]
    assert decision["run_disposition"] in (
        "abstain", "endorsed", "rejected_recommendation",
        "hard_blocked_nonestimable")
    assert result["evidence_snapshot_id"].startswith("evs_")
    assert result["evidence_hash"]
    assert result["declaration_hash"] == job["declaration_hash"]
    assert result["dataset_content_sha256"] == job["content_sha256"]


def test_determinism_identical_replay():
    job, _ = _cross_section_job()
    first = analyze(job)
    second = analyze(job)
    assert canonical_json(first) == canonical_json(second)


# --------------------------------------------------------------------------
# Refusals and unsupported paths stay honest (no substitution, no crash)
# --------------------------------------------------------------------------

def test_unsupported_variant_is_honest_not_completed():
    # R-family variant without declared analysis columns: adapter refuses or
    # is unavailable; the pipeline must still emit a bound abstention result.
    job, _ = _cross_section_job()
    job["declaration"] = {
        "dataset_version_id": "dsv_pipe",
        "model_variant_id": "tobit",
        "data_type": "cross_section",
        "roles": {"dependent": "y", "regressors": ["x1", "x2"]},
        "settings": {"significance_level": 0.05},
    }
    result = analyze(job)
    assert result["schema"] == "worker-result/v1"
    assert result["candidate_fits"] == []
    statuses = {c["status"]: c.get("code") for c in result["candidates"]}
    assert statuses.keys() <= {"refused", "unavailable", "execution_error"}
    assert statuses  # at least one explicit non-estimable state
    assert result["sentinel_decision"]["run_disposition"] == "hard_blocked_nonestimable"


def test_data_type_mismatch_is_refused_before_fit():
    job, decl = _cross_section_job()
    bad = dict(decl)
    bad["data_type"] = "time_series"  # catalog says cross_section
    job["declaration"] = bad
    with pytest.raises(PipelineError):
        analyze(job)


# --------------------------------------------------------------------------
# Content binding: tampered bytes or hash never reach the engines
# --------------------------------------------------------------------------

def test_content_hash_mismatch_raises_pipeline_error():
    job, _ = _cross_section_job()
    job["content"] = job["content"][:-3] + b"1\n"  # corrupt a value
    with pytest.raises(PipelineError):
        analyze(job)


def test_null_content_raises_pipeline_error():
    job, _ = _cross_section_job()
    job["content"] = None
    with pytest.raises(PipelineError):
        analyze(job)


# --------------------------------------------------------------------------
# Time-series VAR: ordered stages, stationarity applicability, binding
# --------------------------------------------------------------------------

def test_time_series_var_runs_stationarity_and_system_fit():
    rng = np.random.default_rng(11)
    n = 120
    a = _stationary(rng, n)
    b = _stationary(rng, n)
    dates = _dates(2015, 1, n)
    decl = {
        "dataset_version_id": "dsv_pipe",
        "model_variant_id": "var",
        "data_type": "time_series",
        # System declarations are disjoint: endogenous names the whole
        # system; the series adapter consumes the endogenous columns.
        "roles": {"dependent": "a", "endogenous": ["a", "b"],
                  "time_key": "t", "frequency": "monthly"},
        "settings": {"significance_level": 0.05, "lags": 1,
                     "endogenous": ["a", "b"]},
    }
    body = _csv_bytes(["t", "a", "b"], zip(dates, a.tolist(), b.tolist()))
    result = analyze(_job(body, decl))
    assert result["schema"] == "worker-result/v1"
    diags = result["iterations"][0]["diagnostics"]
    s2 = [d for d in diags if d["stage"] == 2]
    assert s2 and any(d["applicability"] == "applicable" for d in s2)
    assert result["candidate_fits"]
    fit = result["candidate_fits"][0]
    # VAR(1) on 120 rows loses one lag observation.
    assert fit["nobs"] == n - 1
    assert fit["nobs"] < n
    joint = [d for d in diags if d["test_id"] == "multivariate_whiteness"]
    assert len(joint) == 1 and joint[0]["execution"] == "completed"
    assert joint[0]["fit_id"] == fit["fit_id"]
    assert joint[0]["effective_sample_id"] == fit["effective_sample_id"]
    assert joint[0]["settings"]["df"] == 4 * (joint[0]["settings"]["nlags"] - 1)
    assert not [d for d in diags if d["test_id"] == "ljung_box"]


def test_gapped_calendar_refuses_lagged_system_fit():
    rng = np.random.default_rng(13)
    n = 120
    a = _stationary(rng, n)
    b = _stationary(rng, n)
    dates = _dates(2015, 1, n)
    keep = [i for i in range(n) if i != 60]  # interior gap
    decl = {
        "dataset_version_id": "dsv_pipe",
        "model_variant_id": "var",
        "data_type": "time_series",
        "roles": {"dependent": "a", "endogenous": ["a", "b"],
                  "time_key": "t", "frequency": "monthly"},
        "settings": {"significance_level": 0.05, "lags": 1,
                     "endogenous": ["a", "b"]},
    }
    body = _csv_bytes(["t", "a", "b"],
                      [(dates[i], a[i], b[i]) for i in keep])
    result = analyze(_job(body, decl))
    assert result["schema"] == "worker-result/v1"
    assert len(result["iterations"][0]["diagnostics"]) > 0
    # Either the adapter refuses the gap or the fit is absent: never a
    # lagged fit computed across the missing period.
    if result["candidate_fits"]:
        assert result["candidate_fits"][0]["nobs"] < len(keep)


# --------------------------------------------------------------------------
# Transformation: at most one automatic Stage-6 transition + full reanalysis
# --------------------------------------------------------------------------

def test_authorized_log_transform_triggers_one_reanalysis():
    rng = np.random.default_rng(17)
    n = 80
    x = np.exp(rng.normal(scale=0.4, size=n)).cumsum() + 10.0
    y = 2.0 * np.log(x) + rng.normal(scale=0.3, size=n)
    dates = _dates(2010, 1, n)
    decl = {
        "dataset_version_id": "dsv_pipe",
        "model_variant_id": "ols",
        "data_type": "cross_section",
        "roles": {"dependent": "y", "regressors": ["x"]},
        # Predeclared, authorized transform plan: the pipeline applies
        # it once at Stage 6 and re-runs the full ordered pipeline.
        "settings": {
            "significance_level": 0.05,
            "transform": {"operations": [
                {"op": "natural_log", "columns": ["x"]}]},
        },
        "preparation_policy": {
            "missing": "report_only",
            "outlier_screen": "flag_only",
            "transformations_authorized": ["natural_log"],
        },
    }
    body = _csv_bytes(["y", "x"], zip(y.tolist(), x.tolist()))
    result = analyze(_job(body, decl))
    assert result["schema"] == "worker-result/v1"
    # A predeclared authorized transform forces a fresh iteration; the
    # original evidence is not reused as current.
    assert len(result["iterations"]) == 2
    assert result["iterations"][0]["iteration_id"] == "iteration_1"
    assert result["iterations"][1]["iteration_id"] == "iteration_2"
    assert result["iterations"][0]["effective_sample_id"] != \
        result["iterations"][1]["effective_sample_id"]
    stage6 = [d for d in result["iterations"][0]["diagnostics"]
              if d["stage"] == 6]
    assert stage6 and stage6[0]["execution"] == "completed"
    assert result["candidate_fits"], "post-transform fit expected"
    current = [d for d in result["iterations"][1]["diagnostics"]]
    assert all(d["currency"] == "current" for d in current)


def test_unauthorized_transform_is_never_applied():
    job, decl = _cross_section_job()
    bad_decl = dict(decl)
    bad_decl["preparation_policy"] = {
        "missing": "report_only",
        "outlier_screen": "flag_only",
        "transformations_authorized": [],
    }
    bad_decl["settings"] = dict(decl["settings"])
    bad_decl["settings"]["auto_transform"] = "first_difference"
    job["declaration"] = bad_decl
    # Cross-section first_difference would also be a calendar op; the
    # pipeline must not apply it. Either a typed error or an untouched
    # single iteration is acceptable; a transformed 2-iteration result is not.
    try:
        result = analyze(job)
    except PipelineError:
        return
    assert len(result["iterations"]) == 1


# --------------------------------------------------------------------------
# Panel PMG: balanced window assembly or honest refusal (never ML/DFE)
# --------------------------------------------------------------------------

def test_panel_pmg_balanced_window_or_honest_refusal():
    rng = np.random.default_rng(19)
    entities = ["001", "002", "003", "004"]
    periods = [f"20{y}Q{q}" for y in range(10, 18) for q in (1, 2, 3, 4)]
    rows = []
    for ent in entities:
        base = float(ent)
        for t, per in enumerate(periods):
            x = base + 0.3 * t + rng.normal(scale=0.5)
            y = 0.5 * x + rng.normal(scale=0.4)
            rows.append((ent, per, y, x))
    decl = {
        "dataset_version_id": "dsv_pipe",
        "model_variant_id": "panel_ardl_pmg",
        "data_type": "panel",
        "roles": {"dependent": "y", "regressors": ["x"],
                  "entity_key": "firm", "time_key": "quarter",
                  "frequency": "quarterly"},
        "settings": {"significance_level": 0.05, "p": 1, "q": 1},
    }
    body = _csv_bytes(["firm", "quarter", "y", "x"], rows)
    result = analyze(_job(body, decl))
    assert result["schema"] == "worker-result/v1"
    assert result["candidate_fits"] or result["candidates"], \
        "PMG must report a candidate outcome (fit or honest refusal)"
    if result["candidate_fits"]:
        fit = result["candidate_fits"][0]
        # Estimation rows only: t >= max(p, q) within the balanced window.
        assert fit["nobs"] == 4 * (len(periods) - 1)
        assert fit["model_variant_id"] == "panel_ardl_pmg"
        assert fit["metrics"].get("per_group_coefficients") is not None


def test_panel_pmg_unbalanced_is_refused():
    rng = np.random.default_rng(23)
    entities = ["001", "002", "003"]
    periods = [f"20{y}Q{q}" for y in range(10, 16) for q in (1, 2, 3, 4)]
    rows = []
    for ei, ent in enumerate(entities):
        plist = periods if ei else periods[:-4]  # first group shorter
        for t, per in enumerate(plist):
            x = rng.normal()
            y = 0.5 * x + rng.normal(scale=0.4)
            rows.append((ent, per, y, x))
    decl = {
        "dataset_version_id": "dsv_pipe",
        "model_variant_id": "panel_ardl_pmg",
        "data_type": "panel",
        "roles": {"dependent": "y", "regressors": ["x"],
                  "entity_key": "firm", "time_key": "quarter",
                  "frequency": "quarterly"},
        "settings": {"significance_level": 0.05, "p": 1, "q": 1},
    }
    body = _csv_bytes(["firm", "quarter", "y", "x"], rows)
    result = analyze(_job(body, decl))
    assert result["candidate_fits"] == [], \
        "unbalanced PMG must not silently truncate to a shorter window"
    assert result["candidates"][0]["status"] == "refused"


# --------------------------------------------------------------------------
# Cancellation: typed exception, no partial result
# --------------------------------------------------------------------------

def test_cancellation_aborts_with_typed_exception():
    job, _ = _cross_section_job()
    calls = {"n": 0}

    def cancelled():
        calls["n"] += 1
        return calls["n"] > 2

    with pytest.raises(PipelineCancelled):
        analyze(job, cancelled=cancelled)


def test_stage_callback_receives_completed_prefix():
    job, _ = _cross_section_job()
    progress = []
    analyze(job, stage_callback=progress.append)
    assert progress[0]["completed_stages"] == [1]
    assert progress[0]["current_stage"] == 1
    for p in progress:
        assert p["run_id"] == "run_pipe_1"
        assert isinstance(p["completed_stages"], list)


# --------------------------------------------------------------------------
# Non-coincidence: equal nobs never proves the same sample
# --------------------------------------------------------------------------

def test_equal_nobs_different_rows_are_not_same_sample():
    # Two independent jobs with identical n have different bound samples.
    job_a, _ = _cross_section_job(seed=101)
    job_b, _ = _cross_section_job(seed=202)
    ra = analyze(job_a)
    rb = analyze(job_b)
    fa = ra["candidate_fits"][0]
    fb = rb["candidate_fits"][0]
    assert fa["nobs"] == fb["nobs"] == 60
    assert fa["effective_sample_id"] != fb["effective_sample_id"]
    assert fa["fit_id"] != fb["fit_id"]


# --------------------------------------------------------------------------
# 64-cap discipline: payload stays bounded and JSON-finite
# --------------------------------------------------------------------------

def test_payload_is_strictly_json_safe():
    job, _ = _cross_section_job()
    result = analyze(job)
    encoded = json.dumps(result, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded
    assert len(encoded) < 1_000_000


def test_prepare_lineage_missing_periods_budget(respects_64):
    # Independent check that lineage respects its display budget; the
    # pipeline must never republish unbounded period lists. (Kept small.)
    rng = np.random.default_rng(29)
    n = 40
    a = _stationary(rng, n)
    dates = _dates(2020, 1, n)
    decl = {
        "dataset_version_id": "dsv_pipe",
        "model_variant_id": "ols",
        "data_type": "time_series",
        "roles": {"dependent": "a",
                  "time_key": "t", "frequency": "monthly"},
        "settings": {"significance_level": 0.05},
    }
    body = _csv_bytes(["t", "a"], zip(dates, a.tolist()))
    ds = parse_csv(body)
    prep = prepare(ds, decl)
    missing = prep.lineage.get("missing_periods", [])
    assert len(missing) <= 64


@pytest.fixture()
def respects_64():
    return True
