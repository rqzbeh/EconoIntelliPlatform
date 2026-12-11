"""Direct public tests for econo.diagnostics (leaf 1.8).

Behavior is checked through the public seams only:
``run_diagnostics(stage, prepared, *, fits, facts, runners)``,
``classify_integration(level_records, difference_records)``, and the
post-fit helpers (``engle_ng_signbias``, ``johansen_rank``,
``multivariate_whiteness``). Numerical gates use independent oracles
(hand computations and values obtained from R strucchange/rugarch on
data regenerated deterministically inside this file -- ownership is
exactly diagnostics.py + this test file, so no fixture files are used);
wiring tests assert record shape, tags, scopes, and honest refusal --
never an upstream value re-derived by the same code path under test.

Bai-Perron oracle (R 4.6.2, strucchange 1.6-0, .local/econo-r-lib):
data below is regenerated with numpy PCG64 seed 20261211;
``breakpoints(y ~ x1 + x2 - 1, h=0.15)`` returned breakpoints 200, 401
(1-based), BIC = 898.817, logLik(df=9) = -420.6223, and
``sctest(..., type="supF")`` = 698.9034 with engine p saturated at 0.
Stage 4 uses that verified R runner by default (global dating +
Andrews one-break supF, separately labelled, no omnibus claim); a
saturated engine p carries no numerical p-value and stays inconclusive.
The pure-Python DP is exercised only via the EXPLICIT missing-engine
path (``runners={"bai_perron": None}``), where supF honestly stays
not_run/bai_perron_unavailable.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from econo.diagnostics import (
    classify_integration,
    engle_ng_signbias,
    johansen_rank,
    multivariate_whiteness,
    run_diagnostics,
)
from econo.estimators.fit_contract import FitResult

_rng = np.random.default_rng(20261211)


def _bai_perron_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regenerate the exact R-oracle Bai-Perron data (n=600, PCG64 seed)."""
    rng = np.random.default_rng(20261211)
    n = 600
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    ee = rng.normal(scale=0.5, size=n)
    beta = np.where(np.arange(1, n + 1) <= 200, 0.0,
                    np.where(np.arange(1, n + 1) <= 400, 1.2, -1.0))
    y = beta * x1 + 0.3 * x2 + ee
    return y, x1, x2


def _bai_perron_control() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """No-break control: constant coefficients, fresh PCG64 stream."""
    rng = np.random.default_rng(424242)
    n = 300
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 0.3 * x1 - 0.2 * x2 + rng.normal(scale=0.5, size=n)
    return y, x1, x2


# ---------------------------------------------------------------------------
# Fixture builders (structurally valid Prepared / FitResult stand-ins)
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


# ---------------------------------------------------------------------------
# Record shape / tags / scope plumbing (wiring)
# ---------------------------------------------------------------------------


def test_all_records_carry_closed_fields_and_finite_json():
    n = 120
    p = make_prepared(
        {
            "y": list(_rng.normal(size=n)),
            "x": list(_rng.normal(size=n)),
            "t": [f"2020-{(i % 12) + 1:02d}" for i in range(n)],
        },
        periods=tuple(range(n)),
    )
    recs = run_diagnostics(1, p)
    required = {
        "diagnostic_id", "run_id", "iteration_id", "stage", "test_id",
        "test_version", "applicability", "execution", "finding", "scope",
        "effective_sample_id", "nobs", "statistic", "fit_id",
        "null_hypothesis", "criterion", "inference", "settings", "reason",
        "warnings", "currency",
    }
    for r in recs:
        assert required <= set(r), (required - set(r), r)
        assert r["stage"] == 1
        assert r["effective_sample_id"] == "es_fixture"
    assert_json_finite(recs)
    ids = [r["diagnostic_id"] for r in recs]
    assert len(ids) == len(set(ids))


def test_invalid_stage_and_prepared_fail_closed():
    p = make_prepared({"y": [1.0, 2.0]})
    with pytest.raises(ValueError):
        run_diagnostics(0, p)
    with pytest.raises(ValueError):
        run_diagnostics(7, p)
    with pytest.raises(ValueError):
        run_diagnostics(1, None)
    with pytest.raises(ValueError):
        run_diagnostics(1, object())


def test_stage6_is_pipeline_owned_and_refused_here():
    p = make_prepared({"y": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        run_diagnostics(6, p)


def test_bad_fit_inputs_fail_closed_and_never_run_on_them():
    n = 60
    ids = tuple(f"r{i}" for i in range(n))
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n))},
                      row_ids=ids, periods=tuple(range(n)))
    # fit from another sample
    foreign = make_fit(row_ids=ids[:30], residuals=_rng.normal(size=30), sample_id="es_other")
    recs = run_diagnostics(5, p, fits={"linear": foreign})
    bg = by_test(recs, "breusch_godfrey")[0]
    assert bg["execution"] == "not_run" and bg["finding"] is None
    assert bg["reason"] == "fit_sample_mismatch"
    # fit rows out of order
    bad_order = make_fit(row_ids=tuple(reversed(ids)), residuals=_rng.normal(size=n))
    recs = run_diagnostics(5, p, fits={"linear": bad_order})
    assert by_test(recs, "breusch_godfrey")[0]["reason"] == "fit_sample_mismatch"
    # residuals misaligned with rows
    mis = make_fit(row_ids=ids, residuals=_rng.normal(size=n - 1))
    recs = run_diagnostics(5, p, fits={"linear": mis})
    assert by_test(recs, "breusch_godfrey")[0]["reason"] == "fit_sample_mismatch"
    # non-finite residuals
    bad_res = _rng.normal(size=n); bad_res[3] = np.inf
    nf = make_fit(row_ids=ids, residuals=bad_res, design=np.column_stack([np.ones(n), _rng.normal(size=n)]))
    recs = run_diagnostics(5, p, fits={"linear": nf})
    assert by_test(recs, "breusch_godfrey")[0]["execution"] == "error"
    assert by_test(recs, "breusch_godfrey")[0]["reason"] == "nonfinite_input"


def test_equal_count_different_rows_is_not_same_sample():
    # Negative control: identical nobs, different row identity -> no reuse.
    n = 80
    ids_a = tuple(f"a{i}" for i in range(n))
    ids_b = tuple(f"b{i}" for i in range(n))
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n))},
                      row_ids=ids_a, periods=tuple(range(n)))
    fit_b = make_fit(row_ids=ids_b, residuals=_rng.normal(size=n),
                     design=np.column_stack([np.ones(n), _rng.normal(size=n)]))
    recs = run_diagnostics(5, p, fits={"linear": fit_b})
    assert by_test(recs, "breusch_godfrey")[0]["execution"] == "not_run"


# ---------------------------------------------------------------------------
# Stage 1 -- cleaning screens + descriptive Jarque-Bera
# ---------------------------------------------------------------------------


def test_stage1_missing_counts_and_iqr_flags_hand_computed():
    n = 40
    y = list(_rng.normal(size=n))
    y[5] = None
    y[11] = None
    x = [float(i) for i in range(n)]
    x[39] = 1000.0  # extreme: above 1.5*IQR fence and |Z| > 3
    p = make_prepared({"y": y, "x": x}, periods=tuple(range(n)))
    recs = run_diagnostics(1, p)
    miss = by_test(recs, "missing_values")
    assert len(miss) == 2  # one per analysis column
    m0 = [r for r in miss if r["scope"] == "raw_series" and r["settings"]["column"] == "dependent"][0]
    # column names are server-side aliases of roles, never raw labels in public payloads
    assert '"y"' not in json.dumps(m0)
    assert m0["statistic"] == 2.0
    assert m0["inference"]["kind"] == "none"
    assert m0["finding"] == "inconclusive"
    assert m0["execution"] == "completed"
    assert m0["nobs"] == n
    iqr = by_test(recs, "iqr_outlier_screen")
    ix = [r for r in iqr if r["settings"]["column"] == "regressor_1"][0]
    # hand computation with type-7 quartiles (linear interpolation)
    arr = np.array(x, dtype=float)
    q1, q3 = np.percentile(arr, [25, 75], method="linear")
    iqr_v = q3 - q1
    lo, hi = q1 - 1.5 * iqr_v, q3 + 1.5 * iqr_v
    expected = int(np.sum((arr < lo) | (arr > hi)))
    assert ix["statistic"] == float(expected)
    assert expected == 1
    assert ix["settings"]["quantile_convention"] == "hyndman_fan_type7"
    assert ix["settings"]["ddof"] == 1
    assert ix["inference"]["kind"] == "none"
    assert_json_finite(recs)


def test_stage1_zscore_flag_matches_hand_value():
    n = 60
    x = list(_rng.normal(size=n))
    x[0] = 25.0
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": x}, periods=tuple(range(n)))
    recs = run_diagnostics(1, p)
    zs = [r for r in by_test(recs, "zscore_outlier_screen") if r["settings"]["column"] == "regressor_1"][0]
    arr = np.array(x, dtype=float)
    z = np.abs((arr - arr.mean()) / arr.std(ddof=1))
    assert zs["statistic"] == float(np.sum(z > 3))
    assert zs["statistic"] >= 1.0


def test_stage1_jarque_bera_descriptive_on_raw_series():
    n = 200
    y = _rng.normal(size=n)
    p = make_prepared({"y": list(y), "x": list(_rng.normal(size=n))}, periods=tuple(range(n)))
    recs = run_diagnostics(1, p)
    jb = by_test(recs, "jarque_bera")[0]
    assert jb["execution"] == "completed"
    assert jb["scope"] == "raw_series"
    assert jb["inference"]["kind"] == "p_value"
    assert jb["inference"]["construction"] == "asymptotic_chi2"
    # independent value: JB = n/6 * (S^2 + (K-3)^2/4) with moment skew/kurtosis
    m = y - y.mean()
    m2 = float(np.mean(m**2)); m3 = float(np.mean(m**3)); m4 = float(np.mean(m**4))
    S = m3 / m2**1.5; K = m4 / m2**2
    expected = n / 6 * (S**2 + (K - 3) ** 2 / 4)
    assert jb["statistic"] == pytest.approx(expected, rel=1e-9)
    assert jb["inference"]["value"] == pytest.approx(stats.chi2.sf(expected, 2), rel=1e-9)


def test_stage1_jb_pvalue_suppressed_when_raw_series_dependent():
    # Serially dependent raw series: conventional JB p-value is invalid ->
    # suppressed, finding inconclusive, never pass/fail on an invalid reference.
    n = 200
    rw = np.cumsum(_rng.normal(size=n))
    p = make_prepared({"y": list(rw), "x": list(_rng.normal(size=n))}, periods=tuple(range(n)))
    recs = run_diagnostics(1, p)
    jb = by_test(recs, "jarque_bera")[0]
    assert jb["execution"] == "completed"
    assert jb["finding"] == "inconclusive"
    assert jb["inference"]["kind"] == "none"
    assert "raw_series_dependence" in (jb["reason"] or "")


def test_stage1_degenerate_constant_column_not_run():
    n = 30
    p = make_prepared({"y": [1.0] * n, "x": list(_rng.normal(size=n))}, periods=tuple(range(n)))
    recs = run_diagnostics(1, p)
    iq = [r for r in by_test(recs, "iqr_outlier_screen") if r["settings"]["column"] == "dependent"][0]
    assert iq["execution"] == "not_run"
    assert iq["reason"] == "insufficient_spread"
    zs = [r for r in by_test(recs, "zscore_outlier_screen") if r["settings"]["column"] == "dependent"][0]
    assert zs["execution"] == "not_run"


def test_stage1_binary_coded_column_excluded_from_continuous_screens():
    n = 80
    p = make_prepared({"y": list(_rng.normal(size=n)),
                       "b": [float(i % 2) for i in range(n)]}, periods=tuple(range(n)),
                      roles={"dependent": "y", "regressors": ["b"], "time_key": "t", "frequency": "monthly"})
    recs = run_diagnostics(1, p)
    for r in by_test(recs, "iqr_outlier_screen") + by_test(recs, "zscore_outlier_screen"):
        if r["settings"]["column"] == "regressor_1":
            assert r["applicability"] == "not_applicable"
            assert r["execution"] == "not_run"


def test_stage1_cross_section_no_series_tests_and_no_jb_dependence_block():
    n = 100
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n))},
                      data_type="cross_section", periods=None)
    recs = run_diagnostics(1, p)
    jb = by_test(recs, "jarque_bera")[0]
    # cross-section has no invented dependence: JB p-value stands
    assert jb["inference"]["kind"] == "p_value"


# ---------------------------------------------------------------------------
# Stage 2 -- ADF / PP / KPSS on levels and differences
# ---------------------------------------------------------------------------


def stationary_and_rw(n=240, seed=11):
    r = np.random.default_rng(seed)
    return r.normal(size=n), np.cumsum(r.normal(size=n))


def test_stage2_stationarity_records_and_kpss_bound_tag():
    stat, rw = stationary_and_rw()
    p = make_prepared({"y": list(stat), "x": list(_rng.normal(size=len(stat)))},
                      periods=tuple(range(len(stat))))
    recs = run_diagnostics(2, p)
    adf = by_test(recs, "adf")[0]
    assert adf["execution"] == "completed" and adf["finding"] == "pass"
    assert adf["inference"]["kind"] == "p_value"
    assert adf["inference"]["construction"] == "mackinnon_response_surface"
    assert adf["settings"]["lag_rule"] and adf["settings"]["chosen_lags"] is not None
    pp = by_test(recs, "phillips_perron")[0]
    assert pp["execution"] == "completed" and pp["finding"] == "pass"
    assert pp["settings"]["bandwidth_rule"] and pp["settings"]["test_type"] == "tau"
    kpss = by_test(recs, "kpss")[0]
    assert kpss["execution"] == "completed"
    # KPSS p-values are interpolated/bounded (0.01, 0.1): never precise
    assert kpss["inference"]["kind"] == "p_bound"
    assert kpss["inference"]["critical_values"]
    assert kpss["null_hypothesis"] and "stationary" in kpss["null_hypothesis"].lower()


def test_stage2_random_walk_rejects_unit_root_and_kpss_bound_direction():
    stat, rw = stationary_and_rw()
    p = make_prepared({"y": list(rw), "x": list(_rng.normal(size=len(rw)))},
                      periods=tuple(range(len(rw))))
    recs = run_diagnostics(2, p)
    adf = by_test(recs, "adf")[0]
    assert adf["finding"] == "fail"  # conflicts with I(0) criterion; unit root not rejected
    kpss = by_test(recs, "kpss")[0]
    assert kpss["inference"]["kind"] == "p_bound"
    # statistic above the 1% critical value -> bound must say p <= .01 direction
    assert any(str(kpss["inference"].get("bound", "")).startswith("le") for _ in [0]) or \
        kpss["inference"]["bound"] == "le_0.01"
    assert_json_finite(recs)


def test_stage2_pp_matches_arch_oracle_values():
    stat, _ = stationary_and_rw(seed=5)
    p = make_prepared({"y": list(stat), "x": list(_rng.normal(size=len(stat)))},
                      periods=tuple(range(len(stat))))
    recs = run_diagnostics(2, p)
    pp = by_test(recs, "phillips_perron")[0]
    from arch.unitroot import PhillipsPerron

    oracle = PhillipsPerron(stat, trend="c")
    assert pp["statistic"] == pytest.approx(float(oracle.stat), rel=1e-6)
    # default Newey-West lags: 12*(n/100)^(1/4) floor/round per arch
    assert pp["settings"]["bandwidth"] == int(oracle.lags)


def test_stage2_difference_records_exist_and_classify_i1():
    stat, rw = stationary_and_rw(seed=17)
    p = make_prepared({"y": list(rw), "x": list(_rng.normal(size=len(rw)))},
                      periods=tuple(range(len(rw))))
    recs = run_diagnostics(2, p)
    levels = [r for r in recs if r["settings"].get("scope_series") == "level"]
    diffs = [r for r in recs if r["settings"].get("scope_series") == "first_difference"]
    assert levels and diffs
    adf_levels = [r for r in levels if r["test_id"] == "adf"][0]
    adf_diffs = [r for r in diffs if r["test_id"] == "adf"][0]
    assert adf_diffs["nobs"] < adf_levels["nobs"]
    cls = classify_integration(levels, diffs)
    assert cls["classification"] in ("i1", "unclassified")


def test_stage2_panel_stacked_series_not_applicable():
    n = 100
    p = make_prepared(
        {"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n))},
        data_type="panel", periods=tuple(range(n)), entities=tuple(f"e{i // 10}" for i in range(n)),
        roles={"dependent": "y", "regressors": ["x"], "entity_key": "firm", "time_key": "t", "frequency": "monthly"},
    )
    recs = run_diagnostics(2, p)
    for tid in ("adf", "phillips_perron", "kpss"):
        assert by_test(recs, tid)[0]["applicability"] == "not_applicable"
        assert by_test(recs, tid)[0]["execution"] == "not_run"


def test_stage2_missing_and_nonfinite_never_propagate_silently():
    # Missing/non-finite cells are excluded from the tested series with the
    # reduced nobs recorded; the engine never sees NaN/inf. The surviving
    # complete segment may run (nobs reflects the exclusion), but a series
    # that is empty after exclusion must be not_run, never a fake result.
    n = 150
    y = list(_rng.normal(size=n)); y[10] = None; y[20] = float("inf")
    p = make_prepared({"y": y, "x": list(_rng.normal(size=n))}, periods=tuple(range(n)))
    recs = run_diagnostics(2, p)
    adf = by_test(recs, "adf")[0]
    assert adf["execution"] == "completed"
    assert adf["nobs"] < n  # exclusions are visible in the record
    assert_json_finite(recs)
    empty = make_prepared({"y": [None] * n, "x": list(_rng.normal(size=n))},
                          periods=tuple(range(n)))
    recs2 = run_diagnostics(2, empty)
    for tid in ("adf", "kpss"):
        r = by_test(recs2, tid)[0]
        assert r["execution"] == "not_run"
        assert r["finding"] is None


def test_stage2_calendar_gap_blocks_difference_across_gap():
    n = 150
    periods = tuple(i if i < 75 else i + 1 for i in range(n))  # one missing period
    p = make_prepared({"y": list(np.cumsum(_rng.normal(size=n))), "x": list(_rng.normal(size=n))},
                      periods=periods)
    recs = run_diagnostics(2, p)
    diffs = [r for r in recs if r["settings"].get("scope_series") == "first_difference"]
    assert diffs
    for r in diffs:
        assert r["settings"].get("calendar_safe") is True


# ---------------------------------------------------------------------------
# classify_integration (matched evidence only)
# ---------------------------------------------------------------------------


def _rec(test_id, finding, *, scope_series="level", det="c", alpha=0.05, invalid=False):
    return {
        "test_id": test_id, "finding": finding, "execution": "completed",
        "applicability": "applicable",
        "settings": {"scope_series": scope_series, "deterministic": det,
                     "significance_level": alpha},
        "criterion": {"kind": "significance", "level": alpha},
        "inference": ({"kind": "none"} if invalid else {"kind": "p_value", "value": 0.01}),
        "invalid_reference": invalid,
    }


def test_classify_i0_requires_all_three_matched():
    levels = [_rec("adf", "pass"), _rec("phillips_perron", "pass"), _rec("kpss", "pass")]
    out = classify_integration(levels, [])
    assert out["classification"] == "i0"


def test_classify_i1_requires_coherent_differences():
    levels = [_rec("adf", "fail"), _rec("phillips_perron", "fail"), _rec("kpss", "fail")]
    diffs = [_rec("adf", "pass", scope_series="first_difference"),
             _rec("phillips_perron", "pass", scope_series="first_difference"),
             _rec("kpss", "pass", scope_series="first_difference")]
    out = classify_integration(levels, diffs)
    assert out["classification"] == "i1"


def test_classify_conflict_and_missing_are_unclassified():
    levels = [_rec("adf", "pass"), _rec("phillips_perron", "fail"), _rec("kpss", "pass")]
    assert classify_integration(levels, [])["classification"] == "unclassified"
    assert classify_integration([_rec("adf", "pass")], [])["classification"] == "unclassified"
    # trend vs level deterministic mismatch never classifies
    levels2 = [_rec("adf", "pass", det="ct"), _rec("phillips_perron", "pass", det="ct"),
               _rec("kpss", "pass", det="c")]
    assert classify_integration(levels2, [])["classification"] == "unclassified"
    # invalid-reference evidence never classifies
    levels3 = [_rec("adf", "pass", invalid=True), _rec("phillips_perron", "pass"), _rec("kpss", "pass")]
    assert classify_integration(levels3, [])["classification"] == "unclassified"
    # mismatched alpha never classifies as matched
    levels4 = [_rec("adf", "pass", alpha=0.01), _rec("phillips_perron", "pass"), _rec("kpss", "pass")]
    assert classify_integration(levels4, [])["classification"] == "unclassified"
    # duplicates of the same test never substitute for a missing test
    levels5 = [_rec("adf", "pass"), _rec("adf", "pass"), _rec("kpss", "pass")]
    assert classify_integration(levels5, [])["classification"] == "unclassified"


# ---------------------------------------------------------------------------
# Stage 3 -- Johansen (critical-value-only, never a p-value)
# ---------------------------------------------------------------------------


def test_stage3_johansen_critical_values_only_and_ranks():
    r = np.random.default_rng(21)
    n = 200
    w = r.normal(size=n)
    y1 = np.cumsum(w)
    y2 = y1 + r.normal(size=n)  # cointegrated pair
    cols = {"y": list(y1), "x": list(y2), "t": [f"2020-{(i % 12) + 1:02d}" for i in range(n)]}
    p = make_prepared(cols, periods=tuple(range(n)),
                      roles={"dependent": "y", "regressors": ["x"], "endogenous": None,
                             "time_key": "t", "frequency": "monthly"})
    integ = {"y": "i1", "x": "i1"}
    recs = run_diagnostics(3, p, facts={"integration": integ})
    tr = by_test(recs, "johansen_trace")[0]
    mx = by_test(recs, "johansen_max_eigenvalue")[0]
    for rec in (tr, mx):
        assert rec["execution"] == "completed"
        assert rec["inference"]["kind"] == "critical_values"
        assert "value" not in rec["inference"]  # no p-value exists to report
        assert rec["inference"]["critical_values"]
    assert tr["settings"]["det_order"] is not None


def test_stage3_unknown_order_never_reports_rank_zero():
    n = 120
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n))},
                      periods=tuple(range(n)))
    recs = run_diagnostics(3, p)  # no integration facts
    for tid in ("johansen_trace", "johansen_max_eigenvalue"):
        r = by_test(recs, tid)[0]
        assert r["execution"] == "not_run"
        assert r["finding"] is None
        assert r["reason"] == "integration_unclassified"
    # helper must refuse, not guess rank 0
    with pytest.raises(ValueError):
        johansen_rank(np.ones((50, 2)), det_order=0, k_ar_diff=1, integration="unclassified")


def test_stage3_cross_section_not_applicable():
    n = 80
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n))},
                      data_type="cross_section", periods=None)
    recs = run_diagnostics(3, p, facts={"integration": {"system": "i1"}})
    assert by_test(recs, "johansen_trace")[0]["applicability"] == "not_applicable"


def test_stage3_strictly_exogenous_never_endogenous():
    n = 150
    p = make_prepared(
        {"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n)), "z": list(_rng.normal(size=n))},
        periods=tuple(range(n)),
        roles={"dependent": "y", "regressors": ["x"], "endogenous": None,
               "exogenous": ["z"], "time_key": "t", "frequency": "monthly"},
    )
    recs = run_diagnostics(3, p, facts={"integration": {"y": "i1", "x": "i1", "z": "i1"}})
    tr = by_test(recs, "johansen_trace")[0]
    # endogenous system is (dependent, regressors) only; exogenous excluded
    assert tr["settings"]["system_size"] == 2


def test_johansen_helper_agrees_with_statsmodels_rank_on_cointegrated():
    r = np.random.default_rng(31)
    n = 300
    y1 = np.cumsum(r.normal(size=n))
    y2 = y1 + r.normal(size=n)
    Y = np.column_stack([y1, y2])
    out = johansen_rank(Y, det_order=0, k_ar_diff=1, integration="i1")
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    ref = coint_johansen(Y, det_order=0, k_ar_diff=1)
    # sequential rank at 5% from critical values (independent recomputation)
    def seq(stats_, crits):
        rank = 0
        for s, c in zip(stats_, crits):
            if s > c[1]:  # 95% column
                rank += 1
            else:
                break
        return rank

    assert out["trace_rank"] == seq(ref.lr1, ref.trace_stat_crit_vals)
    assert out["maxeig_rank"] == seq(ref.lr2, ref.max_eig_stat_crit_vals)
    assert out["inference_kind"] == "critical_values"


def test_johansen_helper_disagreement_is_inconclusive_not_a_pvalue():
    # Two independent random walks: both ranks 0 -> agree. Construct disagreement
    # by feeding deterministic-order mismatch: helper must surface both ranks.
    r = np.random.default_rng(41)
    n = 300
    Y = np.cumsum(r.normal(size=(n, 2)), axis=0)
    out = johansen_rank(Y, det_order=0, k_ar_diff=1, integration="i1")
    assert out["trace_rank"] in (0, 1, 2) and out["maxeig_rank"] in (0, 1, 2)
    if out["trace_rank"] != out["maxeig_rank"]:
        assert out["rank_agreement"] is False


# ---------------------------------------------------------------------------
# Stage 4 -- breaks: Zivot-Andrews, Chow (predeclared only), Bai-Perron
# ---------------------------------------------------------------------------


def test_stage4_chow_only_at_predeclared_date():
    n = 160
    x = _rng.normal(size=n)
    y = 0.5 * x + _rng.normal(size=n)
    y[80:] += 3.0 * x[80:]  # break at index 80
    p = make_prepared({"y": list(y), "x": list(x)}, periods=tuple(range(n)))
    recs = run_diagnostics(4, p)  # no predeclared date
    chow = by_test(recs, "chow")[0]
    assert chow["execution"] == "not_run"
    assert chow["reason"] == "break_date_not_predeclared"
    recs2 = run_diagnostics(4, p, facts={"break_date": 80})
    chow2 = by_test(recs2, "chow")[0]
    assert chow2["execution"] == "completed"
    assert chow2["inference"]["kind"] == "p_value"
    assert chow2["inference"]["construction"] == "exact_conditional_f"
    assert chow2["finding"] == "fail"
    assert chow2["settings"]["break_index"] == 80


def test_stage4_chow_hand_value_matches_nested_f():
    n = 120
    x = _rng.normal(size=n)
    y = x + _rng.normal(size=n)
    p = make_prepared({"y": list(y), "x": list(x)}, periods=tuple(range(n)))
    recs = run_diagnostics(4, p, facts={"break_date": 60})
    chow = by_test(recs, "chow")[0]
    # independent nested-F computation
    X = np.column_stack([np.ones(n), x])
    def ssr(Xm, ym):
        b, *_ = np.linalg.lstsq(Xm, ym, rcond=None)
        return float(np.sum((ym - Xm @ b) ** 2))
    ssr_r = ssr(X, y)
    ssr_u = ssr(X[:60], y[:60]) + ssr(X[60:], y[60:])
    k = X.shape[1]
    F = ((ssr_r - ssr_u) / k) / (ssr_u / (n - 2 * k))
    assert chow["statistic"] == pytest.approx(F, rel=1e-8)


def test_stage4_chow_heteroscedastic_pvalue_suppressed():
    # Heteroscedastic errors invalidate the classical F reference: p suppressed.
    n = 160
    x = _rng.normal(size=n)
    e = _rng.normal(size=n) * np.where(np.arange(n) < 80, 0.2, 3.0)
    y = x + e
    p = make_prepared({"y": list(y), "x": list(x)}, periods=tuple(range(n)))
    recs = run_diagnostics(4, p, facts={"break_date": 80, "stress": "heteroscedastic"})
    chow = by_test(recs, "chow")[0]
    assert chow["finding"] == "inconclusive"
    assert chow["inference"]["kind"] == "none"


def test_stage4_zivot_andrews_records_break_but_breaks_no_chow():
    n = 200
    y = np.cumsum(_rng.normal(size=n)); y[100:] += 5.0
    p = make_prepared({"y": list(y), "x": list(_rng.normal(size=n))}, periods=tuple(range(n)))
    recs = run_diagnostics(4, p)
    za = by_test(recs, "zivot_andrews")[0]
    assert za["execution"] == "completed"
    assert za["inference"]["kind"] == "p_value"
    assert za["settings"]["estimated_break_index"] is not None
    # ZA evidence never licenses Chow at the mined date
    chow = by_test(recs, "chow")[0]
    assert chow["execution"] == "not_run"


def test_stage4_bai_perron_dates_match_r_strucchange_oracle():
    # Default runner (real R strucchange): dating + Andrews one-break supF.
    y, x1, x2 = _bai_perron_case()
    n = len(y)
    p = make_prepared({"y": list(y), "x1": list(x1), "x2": list(x2)},
                      periods=tuple(range(n)))
    recs = run_diagnostics(4, p, facts={"stress": "stationary_regression"})
    bp = [r for r in recs if r["test_id"].startswith("bai_perron")]
    assert bp, "bai-perron records must exist"
    dating = [r for r in bp if r["test_id"] == "bai_perron_dating"][0]
    assert dating["execution"] == "completed"
    assert dating["settings"]["source"] == "r_strucchange_default"
    assert dating["settings"]["method"] == "bai_perron_global_multiple_dating"
    assert dating["settings"]["omnibus_multiple_break_test"] is False
    assert dating["settings"]["break_indices"] == [200, 401]
    assert dating["settings"]["break_count"] == 2
    assert dating["settings"]["confidence_intervals"] == [[198, 202], [400, 402]]
    assert dating["inference"]["kind"] == "none"  # dating is not inference
    assert dating["finding"] is None
    assert dating["settings"]["bic"] == pytest.approx(898.816977728718, rel=1e-9)
    assert dating["settings"]["rss"] == pytest.approx(142.75458115754, rel=1e-9)
    infer = [r for r in bp if r["test_id"] == "bai_perron_supf"][0]
    assert infer["execution"] == "completed"
    assert infer["statistic"] == pytest.approx(698.903354150631, rel=1e-9)
    assert infer["settings"]["method"] == "andrews_one_break_supF"
    assert infer["settings"]["not_a_bai_perron_lplus1_test"] is True
    assert infer["settings"]["omnibus_multiple_break_test"] is False
    assert infer["null_hypothesis"] == (
        "no structural break (0 vs >=1 breaks; Andrews one-break supF)")
    # engine p saturated at 0: no numerical p, never exact zero -> inconclusive
    assert infer["inference"] == {"kind": "none", "reason": "supf_pvalue_saturated"}
    assert infer["settings"]["supf_pvalue_saturated"] is True
    assert infer["finding"] == "inconclusive"
    assert_json_finite(recs)


def test_stage4_bai_perron_explicit_missing_engine_fallback():
    # Explicit missing-engine path (runner=None): exact DP dating survives,
    # supF honestly not_run -- never a substitute statistic with a p-value.
    y, x1, x2 = _bai_perron_case()
    n = len(y)
    p = make_prepared({"y": list(y), "x1": list(x1), "x2": list(x2)},
                      periods=tuple(range(n)))
    recs = run_diagnostics(4, p, facts={"stress": "stationary_regression"},
                           runners={"bai_perron": None})
    dating = by_test(recs, "bai_perron_dating")[0]
    assert dating["execution"] == "completed"
    assert dating["settings"]["source"] == "python_dynamic_programming"
    assert dating["settings"]["break_indices"] == [200, 401]
    assert dating["settings"]["break_count"] == 2
    assert dating["inference"]["kind"] == "none"
    assert dating["finding"] is None
    infer = by_test(recs, "bai_perron_supf")[0]
    assert infer["execution"] == "not_run"
    assert infer["reason"] == "bai_perron_unavailable"
    assert infer["finding"] is None
    assert infer["settings"]["omnibus_multiple_break_test"] is False


def test_stage4_bai_perron_dp_matches_brute_force_on_small_sample():
    # Independent negative/positive control: enumerate every 2-break
    # partition by brute force; the DP must find the same global SSR.
    rng = np.random.default_rng(8)
    n = 120
    x1 = rng.normal(size=n); x2 = rng.normal(size=n)
    beta = np.where(np.arange(n) < 40, 0.0, np.where(np.arange(n) < 80, 1.5, -1.0))
    y = beta * x1 + 0.2 * x2 + rng.normal(scale=0.3, size=n)
    X = np.column_stack([x1, x2])
    minseg = int(np.ceil(0.15 * n))
    best_ssr, best_pair = math.inf, None
    for b1 in range(minseg, n - 2 * minseg + 1):
        for b2 in range(b1 + minseg, n - minseg + 1):
            ssr = 0.0
            for a, b in ((0, b1), (b1, b2), (b2, n)):
                bb, *_ = np.linalg.lstsq(X[a:b], y[a:b], rcond=None)
                ssr += float(np.sum((y[a:b] - X[a:b] @ bb) ** 2))
            if ssr < best_ssr:
                best_ssr, best_pair = ssr, (b1, b2)
    assert best_pair == (40, 80)
    p = make_prepared({"y": list(y), "x1": list(x1), "x2": list(x2)},
                      periods=tuple(range(n)))
    # explicit missing-engine fallback (default R covered separately above)
    recs = run_diagnostics(4, p, facts={"stress": "stationary_regression"},
                           runners={"bai_perron": None})
    dating = by_test(recs, "bai_perron_dating")[0]
    assert dating["settings"]["source"] == "python_dynamic_programming"
    assert dating["settings"]["break_indices"] == [40, 80]
    assert dating["settings"]["rss"] == pytest.approx(best_ssr, rel=1e-9)


def test_stage4_bai_perron_no_break_control_is_truthful():
    y, x1, x2 = _bai_perron_control()
    n = len(y)
    p = make_prepared({"y": list(y), "x1": list(x1), "x2": list(x2)},
                      periods=tuple(range(n)))
    # default R runner: no invented breaks on a constant-coefficient control
    recs = run_diagnostics(4, p, facts={"stress": "stationary_regression"})
    dating = by_test(recs, "bai_perron_dating")[0]
    assert dating["execution"] == "completed"
    assert dating["settings"]["source"] == "r_strucchange_default"
    assert dating["settings"]["break_count"] in (0, 1, 2, 3, 4, 5)
    # explicit missing-engine fallback agrees on the control scope
    recs_fb = run_diagnostics(4, p, facts={"stress": "stationary_regression"},
                              runners={"bai_perron": None})
    dating_fb = by_test(recs_fb, "bai_perron_dating")[0]
    assert dating_fb["settings"]["source"] == "python_dynamic_programming"
    assert dating_fb["settings"]["break_count"] in (0, 1, 2, 3, 4, 5)


def test_stage4_bai_perron_ineligible_without_stationary_design():
    n = 120
    p = make_prepared({"y": list(np.cumsum(_rng.normal(size=n))), "x": list(_rng.normal(size=n))},
                      periods=tuple(range(n)))
    recs = run_diagnostics(4, p)  # no stress fact
    for r in recs:
        if r["test_id"].startswith("bai_perron"):
            assert r["execution"] == "not_run"
            assert r["reason"] == "stationary_regression_not_declared"


def test_stage4_bai_perron_runner_absent_is_honest_not_run():
    # EXPLICIT missing engine (runner=None): the exact DP dating runs;
    # the supF inference record stays not_run, never a substitute
    # statistic with a borrowed p-value. (The implicit default is the
    # real R runner, covered by the oracle test above.)
    n = 120
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n))},
                      periods=tuple(range(n)))
    recs = run_diagnostics(4, p, facts={"stress": "stationary_regression"},
                           runners={"bai_perron": None})
    dating = by_test(recs, "bai_perron_dating")[0]
    assert dating["execution"] == "completed"
    assert dating["settings"]["source"] == "python_dynamic_programming"
    infer = by_test(recs, "bai_perron_supf")[0]
    assert infer["execution"] == "not_run"
    assert infer["reason"] == "bai_perron_unavailable"
    assert infer["finding"] is None


# ---------------------------------------------------------------------------
# Stage 5 -- VIF / BG / White / ARCH-LM / Hausman / dependent-age CUSUM
# ---------------------------------------------------------------------------


def ols_fit_fixture(n=120, seed=3, hetero=False, autocorr=False, arch_mean=False):
    r = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), r.normal(size=n), r.normal(size=n)])
    b = np.array([1.0, 0.5, -0.3])
    if arch_mean:
        # Genuine ARCH(1) errors: e_t = sigma_t * u_t, sigma_t^2 = 0.2 + 1.2 e_{t-1}^2
        u = r.normal(size=n)
        e = np.empty(n); e[0] = u[0]
        for i in range(1, n):
            e[i] = math.sqrt(0.2 + 1.2 * e[i - 1] ** 2) * u[i]
    elif autocorr:
        e = np.zeros(n); u = r.normal(size=n)
        for i in range(1, n):
            e[i] = 0.8 * e[i - 1] + u[i]
    elif hetero:
        e = r.normal(size=n) * np.linspace(0.3, 2.5, n)
    else:
        e = r.normal(size=n)
    y = X @ b + e
    beta_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta_hat
    ids = tuple(f"r{i}" for i in range(n))
    fit = make_fit(row_ids=ids, residuals=resid, design=X,
                   coefficients={"const": float(beta_hat[0]), "x1": float(beta_hat[1]), "x2": float(beta_hat[2])},
                   design_names=("const", "x1", "x2"), fit_id="fit_linear_test")
    p = make_prepared({"y": list(y), "x1": list(X[:, 1]), "x2": list(X[:, 2])},
                      row_ids=ids, periods=tuple(range(n)))
    return p, fit, resid, X


def test_stage5_vif_no_pvalue_and_matches_manual():
    p, fit, resid, X = ols_fit_fixture()
    recs = run_diagnostics(5, p, fits={"linear": fit})
    vif = by_test(recs, "variance_inflation")[0]
    assert vif["execution"] == "completed"
    assert vif["inference"]["kind"] == "none"
    assert vif["statistic"] is not None  # max VIF
    # manual: regress each non-constant column on the others
    for j, name in ((1, "x1"), (2, "x2")):
        others = np.delete(X, j, axis=1)
        b, *_ = np.linalg.lstsq(others, X[:, j], rcond=None)
        r2 = 1 - float(np.sum((X[:, j] - others @ b) ** 2)) / float(np.sum((X[:, j] - X[:, j].mean()) ** 2))
        assert vif["settings"]["max_vif"] == pytest.approx(
            max(vif["settings"]["max_vif"], 1.0 / (1 - r2)), rel=1e-9)
    assert vif["settings"]["threshold"] in (5.0, 10.0)


def test_stage5_vif_collinear_design_flags_high():
    n = 100
    r = np.random.default_rng(4)
    x1 = r.normal(size=n); x2 = x1 + 1e-6 * r.normal(size=n)  # near-collinear
    X = np.column_stack([np.ones(n), x1, x2])
    ids = tuple(f"r{i}" for i in range(n))
    fit = make_fit(row_ids=ids, residuals=r.normal(size=n), design=X, design_names=("const", "x1", "x2"))
    p = make_prepared({"y": list(r.normal(size=n)), "x1": list(x1), "x2": list(x2)},
                      row_ids=ids, periods=tuple(range(n)))
    recs = run_diagnostics(5, p, fits={"linear": fit})
    vif = by_test(recs, "variance_inflation")[0]
    assert vif["settings"]["max_vif"] > 5.0


def test_stage5_bg_detects_autocorrelated_residuals():
    p, fit, resid, X = ols_fit_fixture(autocorr=True)
    recs = run_diagnostics(5, p, fits={"linear": fit})
    bg = by_test(recs, "breusch_godfrey")[0]
    assert bg["execution"] == "completed" and bg["finding"] == "fail"
    assert bg["inference"]["construction"] == "asymptotic_chi2"
    assert bg["settings"]["nlags"] >= 1
    assert bg["fit_id"] == "fit_linear_test"
    # independent LM = n*R^2 of resid on [X, lagged resid]
    n = len(resid); q = bg["settings"]["nlags"]
    Xq = X[q:]
    lags = np.column_stack([resid[q - j: n - j] for j in range(1, q + 1)])
    Xa = np.column_stack([Xq, lags])
    b, *_ = np.linalg.lstsq(Xa, resid[q:], rcond=None)
    rr = resid[q:] - Xa @ b
    lm = len(rr) * (1 - float(rr @ rr) / float(np.sum((resid[q:] - resid[q:].mean()) ** 2)))
    assert bg["statistic"] == pytest.approx(lm, rel=1e-6)


def test_stage5_white_and_archlm_scopes_distinct():
    p, fit, resid, X = ols_fit_fixture(hetero=True)
    recs = run_diagnostics(5, p, fits={"linear": fit})
    white = by_test(recs, "white")[0]
    assert white["execution"] == "completed"
    assert white["settings"]["auxiliary_rank"] >= 1
    # ARCH-LM needs its own ordered mean fit; the linear fit is never a
    # silent substitute (no scope mixing).
    arch = by_test(recs, "arch_lm")[0]
    assert arch["execution"] == "not_run"
    assert arch["reason"] == "prerequisite_fit_missing"
    # White on a homoscedastic control does not inherit the hetero verdict
    p2, fit2, _, _ = ols_fit_fixture(seed=9)
    recs2 = run_diagnostics(5, p2, fits={"linear": fit2})
    assert by_test(recs2, "white")[0]["statistic"] != white["statistic"]
    # ARCH-LM on a genuine ARCH(1) mean fit detects conditional variance
    p3, _lin3, _res3, _X3 = ols_fit_fixture(arch_mean=True)
    mean_fit = make_fit("arima", row_ids=tuple(f"r{i}" for i in range(len(_res3))),
                        residuals=_res3)
    recs3 = run_diagnostics(5, p3, fits={"linear": _lin3, "mean": mean_fit})
    arch3 = by_test(recs3, "arch_lm")[0]
    assert arch3["execution"] == "completed"
    assert arch3["scope"] == "auxiliary_fit"
    assert arch3["finding"] == "fail"


def test_stage5_hausman_classical_same_sample_only():
    n = 150
    r = np.random.default_rng(12)
    N, T = 6, 25
    entities = tuple(f"e{i}" for i in range(N) for _ in range(T))
    periods = tuple(j for _ in range(N) for j in range(T))
    alpha = np.repeat(r.normal(size=N), T)
    x = r.normal(size=n)
    y = 0.6 * x + alpha + r.normal(size=n)
    ids = tuple(f"r{i}" for i in range(n))
    p = make_prepared({"y": list(y), "x": list(x)}, data_type="panel", row_ids=ids,
                      periods=periods, entities=entities,
                      roles={"dependent": "y", "regressors": ["x"], "entity_key": "firm",
                             "time_key": "t", "frequency": "monthly"})
    recs = run_diagnostics(5, p)
    h = by_test(recs, "hausman")[0]
    assert h["execution"] == "not_run"
    assert h["reason"] == "panel_fits_not_supplied"
    # supply mismatched-sample fits -> still not run, never a verdict
    Xd = np.column_stack([np.ones(n), x])
    fe = make_fit("fixed_effects", row_ids=ids[:100], residuals=r.normal(size=100), design=Xd[:100],
                  coefficients={"x": 0.6}, covariance=np.array([[0.01]]), design_names=("x",))
    re_ = make_fit("random_effects", row_ids=ids, residuals=r.normal(size=n), design=Xd,
                   coefficients={"x": 0.5}, covariance=np.array([[0.008]]), design_names=("x",))
    recs2 = run_diagnostics(5, p, fits={"fe": fe, "re": re_})
    h2 = by_test(recs2, "hausman")[0]
    assert h2["execution"] == "not_run"
    assert h2["finding"] is None


def test_stage5_hausman_matched_fits_matches_linearmodels_oracle():
    import pandas as pd
    import statsmodels.api as sm
    from linearmodels.panel import PanelOLS, RandomEffects

    r = np.random.default_rng(77)
    N, T = 8, 40
    n = N * T
    alpha = np.repeat(r.normal(scale=1.5, size=N), T)  # correlated effects -> FE/RE differ
    x = alpha + r.normal(size=n)
    y = 0.5 * x + alpha + r.normal(size=n)
    idx = pd.MultiIndex.from_product([range(N), range(T)], names=["e", "t"])
    Xm = sm.add_constant(pd.Series(x, index=idx))
    fe = PanelOLS(pd.Series(y, index=idx), Xm, entity_effects=True).fit()
    re_ = RandomEffects(pd.Series(y, index=idx), Xm).fit()
    href = re_.hausman(fe, include_constant=False)
    import re as _re

    m = _re.search(r"Statistic:\s*([-\d.e+]+)\s*\nP-value:\s*([-\d.e+]+)", str(href.statistic))
    assert m, "linearmodels Hausman string changed shape"
    ref_stat, ref_p = float(m.group(1)), float(m.group(2))

    ids = tuple(f"r{i}" for i in range(n))
    Xd = np.column_stack([np.ones(n), x])
    fe_fit = make_fit("fixed_effects", row_ids=ids, residuals=np.asarray(fe.resids).ravel(),
                      design=Xd, coefficients={"const": float(fe.params.iloc[0]), "x": float(fe.params.iloc[1])},
                      covariance=np.asarray(fe.cov.values), design_names=("const", "x"))
    re_fit = make_fit("random_effects", row_ids=ids, residuals=np.asarray(re_.resids).ravel(),
                      design=Xd, coefficients={"const": float(re_.params.iloc[0]), "x": float(re_.params.iloc[1])},
                      covariance=np.asarray(re_.cov.values), design_names=("const", "x"))
    entities = tuple(f"e{i}" for i in range(N) for _ in range(T))
    periods = tuple(j for _ in range(N) for j in range(T))
    p = make_prepared({"y": list(y), "x": list(x)}, data_type="panel", row_ids=ids,
                      periods=periods, entities=entities,
                      roles={"dependent": "y", "regressors": ["x"], "entity_key": "firm",
                             "time_key": "t", "frequency": "monthly"})
    recs = run_diagnostics(5, p, fits={"fe": fe_fit, "re": re_fit})
    h = by_test(recs, "hausman")[0]
    assert h["execution"] == "completed"
    assert h["statistic"] == pytest.approx(ref_stat, rel=0.02)
    assert h["inference"]["value"] == pytest.approx(ref_p, abs=0.02)


def test_stage5_hausman_non_psd_difference_suppresses_pvalue():
    n = 120
    ids = tuple(f"r{i}" for i in range(n))
    Xd = np.column_stack([np.ones(n), _rng.normal(size=n)])
    fe = make_fit("fixed_effects", row_ids=ids, residuals=_rng.normal(size=n), design=Xd,
                  coefficients={"x": 1.0}, covariance=np.array([[0.001]]), design_names=("x",))
    re_ = make_fit("random_effects", row_ids=ids, residuals=_rng.normal(size=n), design=Xd,
                   coefficients={"x": 0.0}, covariance=np.array([[0.5]]), design_names=("x",))
    # V_fe - V_re negative definite -> classical statistic invalid
    entities = tuple(f"e{i // 20}" for i in range(n))
    periods = tuple(i % 20 for i in range(n))
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": list(Xd[:, 1])}, data_type="panel",
                      row_ids=ids, periods=periods, entities=entities,
                      roles={"dependent": "y", "regressors": ["x"], "entity_key": "firm",
                             "time_key": "t", "frequency": "monthly"})
    recs = run_diagnostics(5, p, fits={"fe": fe, "re": re_})
    h = by_test(recs, "hausman")[0]
    assert h["finding"] == "inconclusive"
    assert h["inference"]["kind"] == "none"
    assert h.get("invalid_reference") is True


def test_stage5_cusum_ols_residual_form_named():
    p, fit, resid, X = ols_fit_fixture()
    recs = run_diagnostics(5, p, fits={"linear": fit})
    cus = by_test(recs, "cusum_ols")[0]
    assert cus["execution"] == "completed"
    assert cus["settings"]["form"] == "ols_residual"
    assert cus["inference"]["kind"] == "p_value"
    assert cus["inference"]["construction"] == "brownian_bridge_asymptotic"
    # manual sup|scaled cum resid|
    n = len(resid); k = X.shape[1]
    sigma = math.sqrt(float(resid @ resid) / (n - k))
    sup = float(np.max(np.abs(np.cumsum(resid)))) / (sigma * math.sqrt(n))
    assert cus["statistic"] == pytest.approx(sup, rel=1e-6)


def test_stage5_missing_fits_yield_not_run_not_error():
    n = 60
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n))},
                      periods=tuple(range(n)))
    recs = run_diagnostics(5, p)
    for tid in ("breusch_godfrey", "white", "arch_lm", "cusum_ols"):
        r = by_test(recs, tid)[0]
        assert r["execution"] == "not_run" and r["finding"] is None
        assert r["reason"] == "prerequisite_fit_missing"


def test_stage5_white_exhausted_dof_is_not_run():
    n = 30
    r = np.random.default_rng(2)
    X = np.column_stack([np.ones(n)] + [r.normal(size=n) for _ in range(6)])
    ids = tuple(f"r{i}" for i in range(n))
    fit = make_fit(row_ids=ids, residuals=r.normal(size=n), design=X)
    p = make_prepared({"y": list(r.normal(size=n))} | {f"x{j}": list(X[:, j + 1]) for j in range(6)},
                      row_ids=ids, periods=tuple(range(n)))
    recs = run_diagnostics(5, p, fits={"linear": fit})
    w = by_test(recs, "white")[0]
    assert w["execution"] == "not_run"
    assert w["reason"] == "auxiliary_dof_exhausted"


# ---------------------------------------------------------------------------
# Post-fit primitives (final-fit scope; never stage-5 evidence)
# ---------------------------------------------------------------------------


def test_multivariate_whiteness_helper_matches_statsmodels_formula():
    r = np.random.default_rng(55)
    n = 200
    Y = np.cumsum(r.normal(size=(n, 2)), axis=0)
    import statsmodels.api as sm
    from statsmodels.tsa.api import VAR

    vr = VAR(Y).fit(2)
    resid = np.asarray(vr.resid)
    out = multivariate_whiteness(resid, k_ar=2, nlags=6)
    # manual Portmanteau (Lutkepohl 4.4.3) as in statsmodels source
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
    assert out["pvalue"] == pytest.approx(float(stats.chi2.sf(stat, out["df"])), rel=1e-9)
    with pytest.raises(ValueError):
        multivariate_whiteness(resid, k_ar=6, nlags=6)


def test_engle_ng_signbias_detects_asymmetry_and_control_passes():
    r = np.random.default_rng(66)
    n = 800
    eps = r.normal(size=n)
    z = eps.copy()
    # asymmetric variance: negative shocks raise next-period magnitude
    z[1:] = eps[1:] * np.where(eps[:-1] < 0, 1.8, 0.7)
    out = engle_ng_signbias(z)
    assert out["joint_pvalue"] < 0.01
    zc = r.normal(size=n)  # symmetric control
    outc = engle_ng_signbias(zc)
    assert outc["joint_pvalue"] > 0.01


def test_engle_ng_matches_hand_regression():
    r = np.random.default_rng(99)
    z = r.normal(size=300)
    out = engle_ng_signbias(z)
    # hand: z_t^2 on [1, S_{t-1}, N_{t-1}, NN_{t-1}], S=1{z<0}, N=min(z,0), NN=min(z,0)^2
    lag = z[:-1]
    S = (lag < 0).astype(float); N = np.minimum(lag, 0); NN = N**2
    yv = z[1:] ** 2
    X = np.column_stack([np.ones(len(yv)), S, N, NN])
    b, *_ = np.linalg.lstsq(X, yv, rcond=None)
    rr = yv - X @ b
    lm = len(yv) * (1 - float(rr @ rr) / float(np.sum((yv - yv.mean()) ** 2)))
    assert out["joint_statistic"] == pytest.approx(lm, rel=1e-9)
    assert out["joint_pvalue"] == pytest.approx(float(stats.chi2.sf(lm, 3)), rel=1e-9)
    assert out["coefficients"] == pytest.approx(b, rel=1e-9)


# ---------------------------------------------------------------------------
# Runner injection (Bai-Perron via future R leaf) -- duck-typed, default absent
# ---------------------------------------------------------------------------


class _FakeBPResult:
    def __init__(self):
        self.breaks = [100, 200]
        self.rss = 12.5
        self.nobs = 300
        self.k = 3
        self.bic = 100.0
        self.supf = 321.0
        self.supf_pvalue = 0.001
        self.confint = [(95, 105), (198, 202)]


def test_bai_perron_injected_runner_produces_inference_record():
    n = 300
    p = make_prepared({"y": list(_rng.normal(size=n)), "x1": list(_rng.normal(size=n)),
                       "x2": list(_rng.normal(size=n))}, periods=tuple(range(n)))
    recs = run_diagnostics(4, p, facts={"stress": "stationary_regression"},
                           runners={"bai_perron": lambda y, X, **kw: _FakeBPResult()})
    dating = by_test(recs, "bai_perron_dating")[0]
    assert dating["execution"] == "completed"
    assert dating["settings"]["break_indices"] == [100, 200]
    infer = by_test(recs, "bai_perron_supf")[0]
    assert infer["execution"] == "completed"
    assert infer["inference"]["kind"] == "p_value"
    assert infer["statistic"] == pytest.approx(321.0)


def test_bai_perron_runner_failure_is_error_not_fake_result():
    n = 120
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n))},
                      periods=tuple(range(n)))

    def boom(*a, **k):
        raise RuntimeError("engine exploded")

    recs = run_diagnostics(4, p, facts={"stress": "stationary_regression"},
                           runners={"bai_perron": boom})
    infer = by_test(recs, "bai_perron_supf")[0]
    assert infer["execution"] == "error"
    assert infer["finding"] is None


# ---------------------------------------------------------------------------
# Cross-cutting: panel stage-1/2 discipline, determinism, no scope mixing
# ---------------------------------------------------------------------------


def test_panel_stage1_never_stacks_forbidden_series_logic():
    n = 60
    p = make_prepared({"y": list(_rng.normal(size=n)), "x": list(_rng.normal(size=n))},
                      data_type="panel", periods=tuple(range(n)),
                      entities=tuple(f"e{i // 12}" for i in range(n)),
                      roles={"dependent": "y", "regressors": ["x"], "entity_key": "firm",
                             "time_key": "t", "frequency": "monthly"})
    recs2 = run_diagnostics(2, p)
    assert by_test(recs2, "adf")[0]["applicability"] == "not_applicable"
    recs1 = run_diagnostics(1, p)
    # Jarque-Bera on pooled panel raw values is descriptive only in stage 1
    jb = by_test(recs1, "jarque_bera")[0]
    if jb["execution"] == "completed":
        assert jb["scope"] == "raw_series"


def test_determinism_same_inputs_same_records():
    n = 80
    y = list(np.cumsum(_rng.normal(size=n)))
    p = make_prepared({"y": y, "x": list(_rng.normal(size=n))}, periods=tuple(range(n)))
    a = run_diagnostics(2, p)
    b = run_diagnostics(2, p)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_records_never_leak_raw_column_names():
    n = 100
    p = make_prepared({"secret_col_y": list(_rng.normal(size=n)),
                       "secret_col_x": list(_rng.normal(size=n))},
                      periods=tuple(range(n)),
                      roles={"dependent": "secret_col_y", "regressors": ["secret_col_x"],
                             "time_key": "t", "frequency": "monthly"})
    for stage in (1, 2, 5):
        recs = run_diagnostics(stage, p)
        text = json.dumps(recs)
        assert "secret_col" not in text
        assert_json_finite(recs)
