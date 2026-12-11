"""Behavior tests for econo.inputs public seam.

Seams under test (PLAN first-wave module seams, confirmed):
- econo.inputs.parse_csv(raw: bytes, metadata: dict | None = None) -> Dataset
- econo.inputs.prepare(dataset, declaration: dict) -> Prepared
- econo.inputs.transform(prepared, plan: dict) -> Prepared
- econo.inputs.InputError(ValueError) with machine ``code``.

Runnable from the workspace root:
    .local/econo-probe/Scripts/python.exe -m pytest -q econointelli/tests/test_inputs.py
or with PYTHONPATH=<workspace>/econointelli.
"""

import hashlib
import json
import math
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from econo.inputs import InputError, parse_csv, prepare, transform  # noqa: E402


def err_code(excinfo):
    assert isinstance(excinfo.value, ValueError)
    assert isinstance(excinfo.value, InputError)
    assert excinfo.value.code
    assert str(excinfo.value)
    return excinfo.value.code


# ---------------------------------------------------------------------------
# parse_csv: happy path and identifier preservation (issue 03)
# ---------------------------------------------------------------------------

def test_parse_preserves_identifiers_and_verbatim_cells():
    ds = parse_csv(b"firm,quarter,y\n001,2024Q1,1.20\n1,2024Q1,2\n")
    assert ds.headers == ("firm", "quarter", "y")
    # 001 remains distinct from 1 and from numeric 1.20; no type guessing.
    assert ds.rows == (("001", "2024Q1", "1.20"), ("1", "2024Q1", "2"))
    assert ds.row_count == 2
    assert ds.column_count == 3
    assert ds.size_bytes == len(b"firm,quarter,y\n001,2024Q1,1.20\n1,2024Q1,2\n")


def test_parse_content_hash_is_sha256_of_exact_bytes():
    raw = b"a,b\n1,2\n"
    ds = parse_csv(raw)
    assert ds.content_sha256 == hashlib.sha256(raw).hexdigest()
    assert len(ds.content_sha256) == 64


def test_parse_blank_cells_are_missing_none():
    ds = parse_csv(b"a,b,c\n, x ,\n")
    assert ds.rows[0][0] is None
    assert ds.rows[0][1] == " x "  # verbatim cell, not stripped
    assert ds.rows[0][2] is None


def test_parse_preview_truncates_to_five_rows_and_64_chars():
    long_cell = "x" * 100
    body = "\n".join(f"r{i},{long_cell if i == 0 else i}" for i in range(7))
    ds = parse_csv(f"id,v\n{body}\n".encode())
    preview = ds.preview()
    assert len(preview["rows"]) == 5
    assert preview["rows"][0][1] == "x" * 64
    assert preview["truncated_cells"] == 1
    assert preview["row_count"] == 7
    json.dumps(preview)  # JSON-safe


def test_parse_header_only_is_valid_dataset_with_zero_rows():
    ds = parse_csv(b"a,b\n")
    assert ds.headers == ("a", "b")
    assert ds.rows == ()


def test_parse_trailing_blank_lines_tolerated():
    ds = parse_csv(b"a,b\n1,2\n\n\n")
    assert ds.rows == (("1", "2"),)


def test_parse_declared_utf8_bom_accepted():
    ds = parse_csv(b"\xef\xbb\xbf" + b"a,b\n1,2\n")
    assert ds.headers == ("a", "b")


# ---------------------------------------------------------------------------
# parse_csv: strict failures, no sniffing / coercion
# ---------------------------------------------------------------------------

def test_parse_rejects_invalid_utf8():
    with pytest.raises(InputError) as e:
        parse_csv(b"a,b\n\xff\xfe,2\n")
    assert err_code(e) == "invalid_encoding"


def test_parse_rejects_empty_input():
    with pytest.raises(InputError) as e:
        parse_csv(b"")
    assert err_code(e) == "empty_input"
    with pytest.raises(InputError) as e2:
        parse_csv(b"  \n\n")
    assert err_code(e2) == "empty_input"


def test_parse_rejects_blank_and_duplicate_headers():
    with pytest.raises(InputError) as e:
        parse_csv(b"a,,c\n1,2,3\n")
    assert err_code(e) == "blank_header"
    with pytest.raises(InputError) as e2:
        parse_csv(b"firm, firm \n1,2\n")
    assert err_code(e2) == "duplicate_header"


def test_parse_rejects_ragged_rows_with_row_number():
    with pytest.raises(InputError) as e:
        parse_csv(b"a,b\n1,2\n3\n")
    assert err_code(e) == "ragged_row"
    assert e.value.details["row"] == 2


def test_parse_rejects_malformed_quoting():
    with pytest.raises(InputError) as e:
        parse_csv(b'a,b\n"unclosed,2\n')
    assert err_code(e) == "malformed_csv"


def test_parse_rejects_interior_blank_line():
    with pytest.raises(InputError) as e:
        parse_csv(b"a,b\n1,2\n\n3,4\n")
    assert err_code(e) == "malformed_csv"


def test_parse_rejects_non_bytes_and_bad_metadata_types():
    with pytest.raises(InputError) as e:
        parse_csv("a,b\n1,2\n")  # str, not bytes: no coercion
    assert err_code(e) == "invalid_raw_type"
    with pytest.raises(InputError) as e2:
        parse_csv(b"a,b\n1,2\n", metadata=[("declared_encoding", "utf-8")])
    assert err_code(e2) == "invalid_metadata"


def test_parse_rejects_unknown_metadata_key_and_bad_values():
    with pytest.raises(InputError) as e:
        parse_csv(b"a,b\n1,2\n", metadata={"sniff": True})
    assert err_code(e) == "unknown_metadata_key"
    with pytest.raises(InputError) as e2:
        parse_csv(b"a,b\n1,2\n", metadata={"declared_encoding": "utf-16"})
    assert err_code(e2) == "unsupported_encoding"
    with pytest.raises(InputError) as e3:
        parse_csv(b"a,b\n1,2\n", metadata={"decimal_separator": ";"})
    assert err_code(e3) == "unsupported_decimal_separator"


def test_parse_decimal_comma_requires_explicit_declaration():
    raw = b"a;b\n1,5;2\n"
    ds = parse_csv(raw, metadata={"delimiter": ";", "decimal_separator": ","})
    assert ds.rows == (("1,5", "2"),)
    assert ds.metadata["decimal_separator"] == ","
    # Without declaration the comma decimal is just characters in a cell;
    # parse_csv never guesses: numeric interpretation happens in prepare.
    ds2 = parse_csv(b'a,b\n"1,5",2\n')
    assert ds2.metadata["decimal_separator"] == "."
    assert ds2.rows == (("1,5", "2"),)


def test_parse_extra_missing_codes_only_when_declared():
    raw = b"a,b\nNA,2\n"
    assert parse_csv(raw).rows == (("NA", "2"),)
    ds = parse_csv(raw, metadata={"extra_missing_codes": ["NA"]})
    assert ds.rows == ((None, "2"),)
    assert ds.metadata["extra_missing_codes"] == ["NA"]


def test_parse_delimiter_is_explicit_never_sniffed():
    ds = parse_csv(b"a;b\n1;2\n", metadata={"delimiter": ";"})
    assert ds.headers == ("a", "b")
    ds2 = parse_csv(b"a;b\n1;2\n")
    assert ds2.headers == ("a;b",)  # comma default, no sniffing
    with pytest.raises(InputError) as e:
        parse_csv(b'a,b\n"1,5",2\n',
                  metadata={"delimiter": ",", "decimal_separator": ","})
    assert err_code(e) == "delimiter_decimal_conflict"


def test_parse_metadata_is_separately_typed_and_copied():
    meta = {"declared_encoding": "utf-8", "dataset_label": "demo"}
    ds = parse_csv(b"a,b\n1,2\n", metadata=meta)
    meta["dataset_label"] = "mutated"
    assert ds.metadata["dataset_label"] == "demo"
    assert ds.metadata["declared_encoding"] == "utf-8"
    json.dumps(dict(ds.metadata))


# ---------------------------------------------------------------------------
# prepare: declaration validation, typing, ordering, gaps
# ---------------------------------------------------------------------------

def _panel_decl(**overrides):
    decl = {
        "data_type": "panel",
        "roles": {
            "dependent": "y",
            "regressors": ["x"],
            "entity_key": "firm",
            "time_key": "quarter",
            "frequency": "quarterly",
        },
        "settings": {"deterministic_terms": ["constant"]},
        "preparation_policy": {"missing": "report_only", "transformations_authorized": []},
    }
    decl.update(overrides)
    return decl


def _ts_decl(**overrides):
    decl = {
        "data_type": "time_series",
        "roles": {"dependent": "y", "regressors": ["x"], "time_key": "month", "frequency": "monthly"},
        "settings": {},
        "preparation_policy": {"missing": "report_only", "transformations_authorized": []},
    }
    decl.update(overrides)
    return decl


def _panel_csv():
    return b"firm,quarter,y,x\n001,2024Q1,1.0,0.5\n001,2024Q2,2.0,1.5\n1,2024Q1,3.0,2.5\n"


def test_prepare_panel_types_values_and_preserves_entity_text():
    prep = prepare(parse_csv(_panel_csv()), _panel_decl())
    assert list(prep.frame.columns) == ["firm", "quarter", "y", "x"]
    assert prep.values_for("firm") == ("001", "001", "1")  # 001 never becomes 1
    assert prep.values_for("y") == (1.0, 2.0, 3.0)
    assert prep.entities == ("001", "001", "1")
    # 2024Q1 = 2024*4+0 = 8096, 2024Q2 = 8097
    assert prep.periods == (8096, 8097, 8096)
    assert prep.row_ids[0] == "001@8096"
    assert prep.effective_sample_id.startswith("es_")
    assert prep.lineage["content_sha256"]
    assert prep.lineage["missing_counts"] == {"y": 0, "x": 0}
    assert prep.declaration["roles"]["frequency"] == "quarterly"
    json.dumps(prep.lineage)


def test_prepare_panel_orders_by_entity_then_period():
    raw = b"firm,quarter,y,x\nB,2024Q2,3,1\nA,2024Q2,2,1\nB,2024Q1,1,1\nA,2024Q1,0,1\n"
    prep = prepare(parse_csv(raw), _panel_decl())
    assert prep.row_ids == ("B@8096", "B@8097", "A@8096", "A@8097")


def test_prepare_rejects_duplicate_entity_period_key():
    raw = b"firm,quarter,y,x\nA,2024Q1,1,1\nA,2024Q1,2,2\n"
    with pytest.raises(InputError) as e:
        prepare(parse_csv(raw), _panel_decl())
    assert err_code(e) == "duplicate_key"
    assert e.value.details["rows"] == [0, 1]


def test_prepare_rejects_invalid_and_missing_periods():
    for bad in (b"firm,quarter,y,x\nA,2024Q5,1,1\n", b"firm,quarter,y,x\nA,2024/01,1,1\n"):
        with pytest.raises(InputError) as e:
            prepare(parse_csv(bad), _panel_decl())
        assert err_code(e) == "invalid_period"
    with pytest.raises(InputError) as e:
        prepare(parse_csv(b"firm,quarter,y,x\nA,,1,1\n"), _panel_decl())
    assert err_code(e) == "missing_key"


def test_prepare_reveals_panel_gaps_without_filling():
    raw = b"firm,quarter,y,x\nA,2024Q1,1,1\nA,2024Q3,3,1\nB,2024Q2,2,1\n"
    prep = prepare(parse_csv(raw), _panel_decl())
    assert prep.lineage["entity_gaps"] == {"A": ["2024Q2"]}
    assert prep.row_count == 3  # nothing invented


def test_prepare_bounds_gap_display_without_hiding_count():
    decl = _ts_decl()
    decl["roles"]["frequency"] = "daily"
    data = parse_csv(b"month,y,x\n0001-01-01,1,1\n9999-12-31,2,1\n")
    prep = prepare(data, decl)
    assert prep.lineage["missing_period_count"] == prep.periods[-1] - prep.periods[0] - 1
    assert len(prep.lineage["missing_periods"]) <= 64
    assert prep.lineage["missing_periods_truncated"] is True
    assert prep.lineage["missing_periods"][0] == "0001-01-02"
    assert prep.row_count == 2


def test_prepare_time_series_sorting_and_monthly_gaps():
    raw = b"month,y,x\n2024-04,4,1\n2024-01,1,1\n2024-02,2,1\n"
    prep = prepare(parse_csv(raw), _ts_decl())
    assert prep.periods == (2024 * 12, 2024 * 12 + 1, 2024 * 12 + 3)
    assert prep.lineage["missing_periods"] == ["2024-03"]
    assert prep.entities is None


def test_prepare_report_only_keeps_missing_and_counts_them():
    raw = b"month,y,x\n2024-01,1,\n2024-02,,2\n"
    prep = prepare(parse_csv(raw), _ts_decl())
    assert prep.values_for("x") == (None, 2.0)
    assert prep.values_for("y") == (1.0, None)
    assert prep.lineage["missing_counts"] == {"y": 1, "x": 1}
    assert prep.lineage["exclusions"] == []


def test_prepare_complete_case_excludes_by_reason_with_lineage():
    raw = b"month,y,x\n2024-01,1,1\n2024-02,2,\n2024-03,3,3\n"
    decl = _ts_decl()
    decl["preparation_policy"] = {"missing": "complete_case", "transformations_authorized": []}
    prep = prepare(parse_csv(raw), decl)
    assert prep.row_ids == (f"@{2024 * 12}", f"@{2024 * 12 + 2}")
    assert prep.lineage["exclusions"][0]["reason"] == "complete_case_missing"
    assert prep.lineage["exclusions"][0]["columns"] == ["x"]
    assert prep.lineage["missing_periods"] == ["2024-02"]


def test_prepare_rejects_bad_declarations_explicitly():
    ds = parse_csv(_panel_csv())
    cases = []
    d = _panel_decl(); d["surprise"] = 1; cases.append((d, "unknown_declaration_field"))
    d = _panel_decl(); d["roles"]["dependent"] = "nope"; cases.append((d, "unknown_column"))
    d = _panel_decl(); d["roles"]["regressors"] = ["y"]; cases.append((d, "overlapping_roles"))
    d = _panel_decl(); d["roles"]["endogenous"] = ["x"]; d["roles"]["excluded_instruments"] = ["x"]
    cases.append((d, "overlapping_roles"))
    d = _panel_decl(); del d["roles"]["entity_key"]; cases.append((d, "missing_key_role"))
    d = _panel_decl(); d["settings"]["significance_level"] = 0.6; cases.append((d, "invalid_significance_level"))
    d = _panel_decl(); d["preparation_policy"]["missing"] = "impute_mean"; cases.append((d, "unsupported_missing_policy"))
    d = _panel_decl(); d["preparation_policy"]["transformations_authorized"] = ["sqrt"]
    cases.append((d, "unsupported_transformation"))
    d = _panel_decl(); d["roles"]["censoring"] = {"lower": 5, "upper": 5}; cases.append((d, "invalid_censoring"))
    d = _panel_decl(); d["roles"]["censoring"] = {}; cases.append((d, "invalid_censoring"))
    d = _panel_decl(); d["roles"]["entity_key"] = "y"; cases.append((d, "key_role_overlap"))
    for decl, code in cases:
        with pytest.raises(InputError) as e:
            prepare(ds, decl)
        assert err_code(e) == code, decl


def test_prepare_cross_section_forbids_calendar_keys():
    ds = parse_csv(b"y,x\n1,2\n")
    decl = {"data_type": "cross_section", "roles": {"dependent": "y", "regressors": ["x"]}}
    prep = prepare(ds, decl)
    assert prep.periods is None and prep.entities is None
    bad = {"data_type": "cross_section",
           "roles": {"dependent": "y", "time_key": "x"}}
    with pytest.raises(InputError) as e:
        prepare(ds, bad)
    assert err_code(e) == "unexpected_key_role"


def test_prepare_iv_role_separation_is_enforced():
    ds = parse_csv(b"y,endog,exog,inst\n1,2,3,4\n")
    decl = {"data_type": "cross_section",
            "roles": {"dependent": "y", "endogenous": ["endog"],
                      "included_exogenous": ["exog"], "excluded_instruments": ["inst"]}}
    prep = prepare(ds, decl)
    assert prep.values_for("endog") == (2.0,)
    bad = {"data_type": "cross_section",
           "roles": {"dependent": "y", "regressors": ["inst"], "excluded_instruments": ["inst"]}}
    with pytest.raises(InputError) as e:
        prepare(ds, bad)
    assert err_code(e) == "overlapping_roles"


def test_prepare_zero_is_ordinary_without_censoring_declaration():
    ds = parse_csv(b"y,x\n0,0\n1,2\n")
    decl = {"data_type": "cross_section", "roles": {"dependent": "y", "regressors": ["x"]}}
    prep = prepare(ds, decl)
    assert prep.values_for("y") == (0.0, 1.0)  # zeros not censored, not dropped
    decl2 = {"data_type": "cross_section",
             "roles": {"dependent": "y", "regressors": ["x"], "censoring": {"lower": 0}}}
    prep2 = prepare(ds, decl2)
    assert prep2.values_for("y") == (0.0, 1.0)
    assert prep2.declaration["roles"]["censoring"] == {"lower": 0.0}


def test_prepare_rejects_non_numeric_and_non_finite_model_cells():
    with pytest.raises(InputError) as e:
        prepare(parse_csv(b"y,x\nabc,1\n"),
                {"data_type": "cross_section", "roles": {"dependent": "y", "regressors": ["x"]}})
    assert err_code(e) == "non_numeric_value"
    assert e.value.details["column"] == "y"
    with pytest.raises(InputError) as e2:
        prepare(parse_csv(b"y,x\ninf,1\n"),
                {"data_type": "cross_section", "roles": {"dependent": "y", "regressors": ["x"]}})
    assert err_code(e2) == "non_finite_value"


def test_prepare_decimal_comma_dataset_types_numerically():
    ds = parse_csv(b"a;b\n1,5;2\n", metadata={"delimiter": ";", "decimal_separator": ","})
    decl = {"data_type": "cross_section", "roles": {"dependent": "a", "regressors": ["b"]}}
    prep = prepare(ds, decl)
    assert prep.values_for("a") == (1.5,)


def test_prepare_significance_carried_verbatim_not_coerced():
    ds = parse_csv(b"y,x\n1,2\n")
    decl = {"data_type": "cross_section", "roles": {"dependent": "y"},
            "settings": {"significance_level": 0.2}}
    prep = prepare(ds, decl)
    assert prep.declaration["settings"]["significance_level"] == 0.2


def test_prepare_effective_sample_identity_deterministic_and_content_sensitive():
    decl = _ts_decl()
    a = prepare(parse_csv(b"month,y,x\n2024-01,1,1\n2024-02,2,2\n"), decl)
    b = prepare(parse_csv(b"month,y,x\n2024-01,1,1\n2024-02,2,2\n"), decl)
    assert a.effective_sample_id == b.effective_sample_id  # deterministic
    # Equal size, different rows: identity must differ (issue 03).
    c = prepare(parse_csv(b"month,y,x\n2024-01,1,1\n2024-03,3,3\n"), decl)
    assert a.row_count == c.row_count == 2
    assert a.effective_sample_id != c.effective_sample_id
    # Same rows, edited value: identity must differ.
    d = prepare(parse_csv(b"month,y,x\n2024-01,1,1\n2024-02,9,2\n"), decl)
    assert a.effective_sample_id != d.effective_sample_id


# ---------------------------------------------------------------------------
# transform: authorization, calendar safety, domains, lineage
# ---------------------------------------------------------------------------

def _ts_prepared(raw: bytes, authorized=()):
    decl = _ts_decl()
    decl["preparation_policy"] = {"missing": "report_only",
                                  "transformations_authorized": list(authorized)}
    return prepare(parse_csv(raw), decl)


def test_transform_requires_authorization():
    prep = _ts_prepared(b"month,y,x\n2024-01,2,1\n2024-02,4,1\n")
    with pytest.raises(InputError) as e:
        transform(prep, {"operations": [{"op": "natural_log", "columns": ["y"]}]})
    assert err_code(e) == "unauthorized_transformation"


def test_transform_log_exact_values_and_source_immutable():
    prep = _ts_prepared(b"month,y,x\n2024-01,2,1\n2024-02,4,1\n2024-03,8,1\n",
                        authorized=["natural_log"])
    before_id = prep.effective_sample_id
    out = transform(prep, {"operations": [{"op": "natural_log", "columns": ["y"]}]})
    vals = out.values_for("y")
    assert vals[0] == pytest.approx(0.6931471805599453)
    assert vals[1] == pytest.approx(1.3862943611198906)
    assert vals[2] == pytest.approx(2.0794415416798357)
    assert prep.values_for("y") == (2.0, 4.0, 8.0)  # source untouched
    assert prep.effective_sample_id == before_id
    assert out.effective_sample_id != before_id
    assert out.lineage["parent_effective_sample_id"] == before_id
    assert out.lineage["transformations"] == [
        {"op": "natural_log", "columns": ["y"], "factor": 1.0}]


def test_transform_log_rejects_zero_and_negative_without_deleting():
    prep = _ts_prepared(b"month,y,x\n2024-01,0,1\n2024-02,4,1\n", authorized=["natural_log"])
    with pytest.raises(InputError) as e:
        transform(prep, {"operations": [{"op": "natural_log", "columns": ["y"]}]})
    assert err_code(e) == "log_domain"
    prep2 = _ts_prepared(b"month,y,x\n2024-01,-3,1\n", authorized=["natural_log"])
    with pytest.raises(InputError) as e2:
        transform(prep2, {"operations": [{"op": "natural_log", "columns": ["y"]}]})
    assert err_code(e2) == "log_domain"


def test_transform_first_difference_never_bridges_missing_month():
    # March absent: February and April are NOT adjacent (issue 03).
    prep = _ts_prepared(b"month,y,x\n2024-01,10,1\n2024-02,13,1\n2024-04,20,1\n",
                        authorized=["first_difference"])
    out = transform(prep, {"operations": [{"op": "first_difference", "columns": ["y"]}]})
    assert out.values_for("y") == (3.0,)
    assert out.row_ids == (f"@{2024 * 12 + 1}",)
    reasons = {ex["row_id"]: ex["reason"] for ex in out.lineage["exclusions"]}
    assert reasons[f"@{2024 * 12}"] == "first_in_sample"
    assert reasons[f"@{2024 * 12 + 3}"] == "gap_in_calendar"


def test_transform_first_difference_never_crosses_entities():
    decl = _panel_decl()
    decl["preparation_policy"] = {"missing": "report_only",
                                  "transformations_authorized": ["first_difference"]}
    raw = (b"firm,quarter,y,x\n"
           b"A,2024Q1,1,1\nA,2024Q2,3,1\nA,2024Q3,6,1\n"
           b"B,2024Q1,10,1\nB,2024Q3,16,1\n")
    prep = prepare(parse_csv(raw), decl)
    out = transform(prep, {"operations": [{"op": "first_difference", "columns": ["y"]}]})
    assert out.values_for("y") == (2.0, 3.0)
    assert out.row_ids == ("A@8097", "A@8098")
    assert out.entities == ("A", "A")
    reasons = {ex["row_id"]: ex["reason"] for ex in out.lineage["exclusions"]}
    assert reasons["B@8096"] == "first_in_entity"
    assert reasons["B@8098"] == "gap_in_calendar"


def test_transform_difference_after_complete_case_gap_drops_both_sides():
    decl = _ts_decl()
    decl["preparation_policy"] = {"missing": "complete_case",
                                  "transformations_authorized": ["first_difference"]}
    prep = prepare(parse_csv(b"month,y,x\n2024-01,1,1\n2024-02,2,\n2024-03,5,3\n"), decl)
    out = transform(prep, {"operations": [{"op": "first_difference", "columns": ["y"]}]})
    assert out.row_count == 0  # March must not bridge over excluded February


def test_transform_detrend_linear_trend_residuals():
    prep = _ts_prepared(b"month,y,x\n2024-01,1,9\n2024-02,2,9\n2024-03,4,9\n",
                        authorized=["detrend"])
    out = transform(prep, {"operations": [{"op": "detrend", "term": "linear_trend"}]})
    # Independent hand computation: slope 1.5, intercept 5/6 on positions
    # relative to the first month; residuals are 1/6, -1/3, 1/6.
    vals = out.values_for("y")
    assert vals[0] == pytest.approx(1 / 6)
    assert vals[1] == pytest.approx(-1 / 3)
    assert vals[2] == pytest.approx(1 / 6)
    assert out.lineage["transformations"] == [{"op": "detrend", "term": "linear_trend"}]


def test_transform_rejects_unknown_and_calendar_free_ops():
    prep = _ts_prepared(b"month,y,x\n2024-01,1,1\n", authorized=["natural_log"])
    with pytest.raises(InputError) as e:
        transform(prep, {"operations": [{"op": "sqrt", "columns": ["y"]}]})
    assert err_code(e) == "unsupported_operation"
    with pytest.raises(InputError) as e2:
        transform(prep, {"operations": []})
    assert err_code(e2) == "empty_plan"
    with pytest.raises(InputError) as e3:
        transform(prep, {"operations": [{"op": "natural_log", "columns": ["nope"]}]})
    assert err_code(e3) == "unknown_column"
    with pytest.raises(InputError) as e4:
        transform(prep, {"operations": [{"op": "natural_log", "columns": ["month"]}]})
    assert err_code(e4) == "non_numeric_column"
    cs = prepare(parse_csv(b"y,x\n1,2\n3,4\n"),
                 {"data_type": "cross_section", "roles": {"dependent": "y"},
                  "preparation_policy": {"transformations_authorized": ["first_difference", "detrend"]}})
    with pytest.raises(InputError) as e5:
        transform(cs, {"operations": [{"op": "first_difference", "columns": ["y"]}]})
    assert err_code(e5) == "calendar_op_on_cross_section"
    with pytest.raises(InputError) as e6:
        transform(cs, {"operations": [{"op": "detrend", "term": "linear_trend"}]})
    assert err_code(e6) == "calendar_op_on_cross_section"


def test_transform_chained_log_then_difference_and_double_authorization():
    prep = _ts_prepared(b"month,y,x\n2024-01,1,1\n2024-02,2,1\n2024-03,4,1\n",
                        authorized=["natural_log", "first_difference"])
    out = transform(prep, {"operations": [
        {"op": "natural_log", "columns": ["y"]},
        {"op": "first_difference", "columns": ["y"]},
    ]})
    vals = out.values_for("y")
    assert vals[0] == pytest.approx(0.6931471805599453)
    assert vals[1] == pytest.approx(0.6931471805599453)
    assert [t["op"] for t in out.lineage["transformations"]] == [
        "natural_log", "first_difference"]


def test_transform_rejects_wrong_input_types():
    with pytest.raises(InputError) as e:
        prepare(b"y,x\n1,2\n", {"data_type": "cross_section", "roles": {}})
    assert err_code(e) == "invalid_dataset"
    prep = _ts_prepared(b"month,y,x\n2024-01,1,1\n")
    with pytest.raises(InputError) as e2:
        transform(prep, [{"op": "natural_log", "columns": ["y"]}])
    assert err_code(e2) == "invalid_plan"
