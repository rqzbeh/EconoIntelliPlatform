"""Strict CSV intake, confirmed sample construction, and authorized transforms.

Leaf-1.1 seams (see .unlazy/econointelliplatform-build/PLAN.md):

- ``parse_csv(raw: bytes, metadata: dict | None = None) -> Dataset``
- ``prepare(dataset: Dataset, declaration: dict) -> Prepared``
- ``transform(prepared: Prepared, plan: dict) -> Prepared``

Normative sources: issue 03 (analysis-run inputs / sample identity),
issue 05 stage-6 transform safeguards, and hosted specification SS8-9/15
(dataset version, Run Declaration binding, Effective Sample identity).

Guarantees:
- No silent coercion: non-bytes input, undeclared encodings/decimals/dates,
  ragged or malformed rows, duplicate/blank headers, invalid or duplicate
  calendar keys all raise ``InputError`` with a machine ``code``. Nothing is
  aggregated, deduplicated, imputed, or type-guessed.
- Identifier cells are preserved verbatim (``001`` stays ``001`` and stays
  distinct from ``1``). Type interpretation happens only where a confirmed
  declaration assigns a role.
- Calendar safety: lags/differences never bridge a missing period or a
  different entity, including gaps created by exclusions.
- Deterministic, content-addressed identities: ``content_sha256`` over the
  exact uploaded bytes; ``effective_sample_id`` over dataset hash, ordered
  row keys, ordered frame values, transformation chain, and exclusions
  (hosted SS15.2). Equal counts never imply equal identity.
- ``prepare`` and ``transform`` return new frozen objects with their own
  lineage; source ``Dataset``/``Prepared`` values are never mutated.
- Metadata is separately typed and stored on the ``Dataset`` (upload-level
  facts) versus ``Prepared.declaration`` (confirmed Run Declaration facts);
  neither silently feeds numbers into the other.

Declaration shape consumed by ``prepare`` (hosted SS9.1, with the broader
role vocabulary of issues 03/04)::

    {
      "dataset_version_id": ...,            # optional, informational
      "model_variant_id": ...,              # optional, informational
      "data_type": "panel" | "time_series" | "cross_section",
      "roles": {
        "dependent": "y",                   # optional in general
        "regressors": [...],                # optional
        "endogenous": [...],                # optional (IV)
        "included_exogenous": [...],        # optional (IV)
        "excluded_instruments": [...],      # optional (IV)
        "censoring": {"lower": 0.0} | {"upper": ...} | {...} | None,
        "entity_key": "firm",               # panel only
        "time_key": "quarter",              # panel + time_series
        "frequency": "quarterly",           # time_series + panel-with-time
      },
      "settings": {
        "deterministic_terms": ["constant", ...],
        "significance_level": 0.05,
        ...                                 # other settings are carried,
                                          # canonicalized, never interpreted
      },
      "preparation_policy": {
        "missing": "report_only" | "complete_case",
        "outlier_screen": "flag_only",
        "transformations_authorized": [],           # subset of
          # {first_difference, natural_log, detrend}
      },
    }

Role-linkage rules enforced here (method compatibility beyond presence is
downstream pipeline/Sentinel evidence, per hosted SS9.2):
- panel requires entity_key + time_key + frequency;
- time_series requires time_key + frequency;
- cross_section forbids both keys (and frequency in declaration must
  therefore be absent/None; an embedded frequency is refused);
- dependent/regressor/endogenous/included/excluded lists must be disjoint,
  contain no duplicates, and reference existing columns;
- a declared censoring bound must be finite and non-None on either side,
  but censoring is never inferred from values (zero is ordinary data
  unless the declaration says otherwise).

Frequency calendars supported (positions are integers): ``daily``,
``weekly``, ``monthly``, ``quarterly``, ``annual``/``yearly``. Period cells
must match the declared frequency grammar exactly (see ``_parse_period``).
Missing periods are revealed in lineage (``missing_periods`` for
time_series; per-entity gaps for panel), never filled.

``transform`` plan shape::

    {"operations": [
      {"op": "natural_log", "columns": ["y"], "factor": 1.0},
      {"op": "first_difference", "columns": ["y"]},
      {"op": "detrend", "term": "linear_trend"},   # deterministic detrend
    ]}

Each op requires the matching entry in the declaration's
``transformations_authorized`` (or already recorded in lineage). Log
requires finite strictly positive input; no offsets/log1p/deletion.
First difference is calendar- and entity-safe and drops only rows lacking
a valid predecessor, recording each drop by reason.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

__all__ = [
    "Dataset",
    "InputError",
    "Prepared",
    "parse_csv",
    "prepare",
    "transform",
]

PREVIEW_ROWS = 5
PREVIEW_CELL_CHARS = 64
MAX_ROWS = 200_000

_ALLOWED_METADATA_KEYS = frozenset(
    {
        "dataset_label",
        "declared_encoding",
        "decimal_separator",
        "delimiter",
        "extra_missing_codes",
        "date_format",
    }
)
_DEFAULT_METADATA = {
    "dataset_label": None,
    "declared_encoding": "utf-8",
    "decimal_separator": ".",
    "delimiter": ",",
    "extra_missing_codes": (),
    "date_format": "iso",
}
_ALLOWED_DATE_FORMATS = frozenset({"iso", "ymd_slash", "dmy_slash"})
# Frequencies with integer position calendars.
FREQUENCIES = ("daily", "weekly", "monthly", "quarterly", "annual")

_DATA_TYPES = frozenset({"panel", "time_series", "cross_section"})
_ROLE_LIST_KEYS = ("regressors", "endogenous", "included_exogenous", "excluded_instruments")
_ROLE_SINGLE_KEYS = ("dependent",)
_MISSING_POLICIES = frozenset({"report_only", "complete_case"})
_OUTLIER_POLICIES = frozenset({"flag_only", "report_only"})
_TRANSFORM_OPS = frozenset({"first_difference", "natural_log", "detrend"})


class InputError(ValueError):
    """Typed input refusal.

    ``code`` is a machine-readable snake_case token stable for callers;
    ``message`` is safe, bounded human text (no raw row values beyond the
    offending cell the caller already supplied, no paths). ``details`` is a
    JSON-safe dict with structural facts (row numbers, column names, counts).
    """

    def __init__(self, code: str, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details: dict[str, Any] = dict(details) if details else {}


def _canonical_json(value: Any) -> str:
    """Canonical JSON for hashing: sorted keys, compact, ASCII-safe.

    Non-finite floats and non-JSON types are refused rather than coerced,
    so a hash failure is always an explicit error, never a silent rewrite.
    """
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise InputError(
            "non_canonical_value",
            "Value cannot be encoded as canonical JSON for hashing.",
            {"error": type(exc).__name__},
        ) from exc
    return text


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_safe_copy(value: Any, code: str = "non_json_value") -> Any:
    """Deep-copy a JSON-safe structure; refuse anything else explicitly."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InputError(code, "Non-finite numbers are not admissible values.", {})
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe_copy(v, code) for v in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise InputError(code, "JSON object keys must be strings.", {})
            out[k] = _json_safe_copy(v, code)
        return out
    raise InputError(code, f"Value of type {type(value).__name__} is not JSON-safe.", {})


# ---------------------------------------------------------------------------
# Dataset (parse_csv result)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dataset:
    """Immutable parsed upload. Rows are verbatim text cells; blank = None."""

    headers: tuple[str, ...]
    rows: tuple[tuple[str | None, ...], ...]
    content_sha256: str
    size_bytes: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        return len(self.headers)

    def preview(self) -> dict[str, Any]:
        """At most 5 rows x 64 chars per cell (hosted SS8.2). JSON-safe."""
        out_rows: list[list[str | None]] = []
        truncated = 0
        for row in self.rows[:PREVIEW_ROWS]:
            cells: list[str | None] = []
            for cell in row:
                if cell is not None and len(cell) > PREVIEW_CELL_CHARS:
                    truncated += 1
                    cells.append(cell[:PREVIEW_CELL_CHARS])
                else:
                    cells.append(cell)
            out_rows.append(cells)
        return {
            "rows": out_rows,
            "truncated_cells": truncated,
            "row_count": self.row_count,
            "column_count": self.column_count,
        }


def _validate_metadata(metadata: dict | None) -> dict[str, Any]:
    if metadata is None:
        meta: dict[str, Any] = {}
    elif isinstance(metadata, dict):
        meta = dict(metadata)
    else:
        raise InputError(
            "invalid_metadata",
            "metadata must be a mapping or None.",
            {"received_type": type(metadata).__name__},
        )
    unknown = sorted(set(meta) - _ALLOWED_METADATA_KEYS)
    if unknown:
        raise InputError(
            "unknown_metadata_key",
            "Unknown upload metadata key(s): " + ", ".join(unknown) + ".",
            {"keys": unknown},
        )
    out: dict[str, Any] = dict(_DEFAULT_METADATA)
    out["extra_missing_codes"] = []
    if "dataset_label" in meta:
        label = meta["dataset_label"]
        if label is not None and not isinstance(label, str):
            raise InputError("invalid_metadata", "dataset_label must be a string or None.", {})
        out["dataset_label"] = label
    if "declared_encoding" in meta:
        enc = meta["declared_encoding"]
        if not isinstance(enc, str) or enc.lower() != "utf-8":
            raise InputError(
                "unsupported_encoding",
                "Only declared_encoding='utf-8' is supported in v1.",
                {"declared_encoding": enc if isinstance(enc, str) else type(enc).__name__},
            )
        out["declared_encoding"] = "utf-8"
    if "decimal_separator" in meta:
        dec = meta["decimal_separator"]
        if dec not in (".", ","):
            raise InputError(
                "unsupported_decimal_separator",
                "decimal_separator must be '.' or ','.",
                {"decimal_separator": dec if isinstance(dec, str) else type(dec).__name__},
            )
        out["decimal_separator"] = dec
    if "delimiter" in meta:
        delim = meta["delimiter"]
        if not isinstance(delim, str) or len(delim) != 1 or delim in ('"', "\r", "\n"):
            raise InputError("unsupported_delimiter", "delimiter must be a single allowed character.", {})
        out["delimiter"] = delim
    if out["delimiter"] == "," and out["decimal_separator"] == ",":
        raise InputError(
            "delimiter_decimal_conflict",
            "delimiter ',' conflicts with decimal_separator ','; declare a different delimiter.",
            {},
        )
    if "extra_missing_codes" in meta:
        codes = meta["extra_missing_codes"]
        if not isinstance(codes, (list, tuple)) or any(not isinstance(c, str) for c in codes):
            raise InputError(
                "invalid_metadata",
                "extra_missing_codes must be a list of strings.",
                {},
            )
        out["extra_missing_codes"] = list(codes)
    if "date_format" in meta:
        fmt = meta["date_format"]
        if fmt not in _ALLOWED_DATE_FORMATS:
            raise InputError(
                "unsupported_date_format",
                "date_format must be one of: " + ", ".join(sorted(_ALLOWED_DATE_FORMATS)) + ".",
                {"date_format": fmt if isinstance(fmt, str) else type(fmt).__name__},
            )
        out["date_format"] = fmt
    return out


def parse_csv(raw: bytes, metadata: dict | None = None) -> Dataset:
    """Parse strict UTF-8 CSV bytes into an immutable ``Dataset``.

    Raises ``InputError`` for every malformed/ambiguous case; never guesses
    encoding, delimiter, decimal, or missing codes.
    """
    meta = _validate_metadata(metadata)
    if isinstance(raw, (bytearray, memoryview)):
        raw = bytes(raw)
    if not isinstance(raw, bytes):
        raise InputError(
            "invalid_raw_type",
            "raw CSV must be bytes; strings are not coerced.",
            {"received_type": type(raw).__name__},
        )
    if len(raw) == 0:
        raise InputError("empty_input", "CSV input is empty.", {})
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputError(
            "invalid_encoding",
            "CSV input is not valid UTF-8.",
            {"error": str(exc)[:120]},
        ) from exc
    if text.startswith("\ufeff"):
        text = text[1:]
    if text.strip() == "":
        raise InputError("empty_input", "CSV input contains no header row.", {})

    delimiter = meta["delimiter"]
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=delimiter,
        quotechar='"',
        strict=True,
    )
    try:
        records = list(reader)
    except csv.Error as exc:
        raise InputError(
            "malformed_csv",
            f"Malformed CSV: {exc}",
            {"detail": str(exc)[:200]},
        ) from exc

    # Drop trailing blank records (final newlines); an interior blank line is
    # malformed because its length cannot match the header.
    while records and (len(records[-1]) == 0 or all(c == "" for c in records[-1])):
        records.pop()
    if not records:
        raise InputError("empty_input", "CSV input contains no header row.", {})

    header_row = records[0]
    headers: list[str] = []
    seen: dict[str, int] = {}
    for idx, name in enumerate(header_row):
        trimmed = name.strip()
        if trimmed == "":
            raise InputError(
                "blank_header",
                f"Header column {idx + 1} is blank.",
                {"column_index": idx},
            )
        if trimmed in seen:
            raise InputError(
                "duplicate_header",
                f"Duplicate header column '{trimmed}'.",
                {"column": trimmed, "first_index": seen[trimmed], "duplicate_index": idx},
            )
        seen[trimmed] = idx
        headers.append(trimmed)
    width = len(headers)

    extra_missing = set(meta["extra_missing_codes"])
    rows: list[tuple[str | None, ...]] = []
    for rec_no, record in enumerate(records[1:], start=1):
        if len(record) == 0:
            raise InputError(
                "malformed_csv",
                f"Blank line at data row {rec_no} is not a valid observation.",
                {"row": rec_no},
            )
        if len(record) != width:
            raise InputError(
                "ragged_row",
                f"Data row {rec_no} has {len(record)} fields; expected {width}.",
                {"row": rec_no, "expected": width, "found": len(record)},
            )
        cells: list[str | None] = []
        for cell in record:
            if cell == "" or (extra_missing and cell in extra_missing):
                cells.append(None)
            else:
                cells.append(cell)
        rows.append(tuple(cells))

    if len(rows) > MAX_ROWS:
        raise InputError(
            "too_many_rows",
            f"Row count {len(rows)} exceeds the v1 limit of {MAX_ROWS}.",
            {"row_count": len(rows), "limit": MAX_ROWS},
        )

    return Dataset(
        headers=tuple(headers),
        rows=tuple(rows),
        content_sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Period parsing (calendar positions)
# ---------------------------------------------------------------------------

_PERIOD_RES: dict[str, re.Pattern[str]] = {
    "monthly": re.compile(r"^(\d{4})-(\d{2})$"),
    "quarterly": re.compile(r"^(\d{4})Q([1-4])$", re.IGNORECASE),
    "annual": re.compile(r"^(\d{4})$"),
    "daily": re.compile(r"^(\d{4})-(\d{2})-(\d{2})$"),
    "weekly": re.compile(r"^(\d{4})-W(\d{2})-(\d)$", re.IGNORECASE),
}
# Alternate ISO-date spellings accepted only as period keys (declared
# frequency still decides the grammar; no sniffing across formats).
_PERIOD_RES["monthly_iso"] = re.compile(r"^(\d{4})-(\d{2})-\d{2}$")
_PERIOD_RES["quarterly_iso"] = re.compile(r"^(\d{4})-(\d{2})-\d{2}$")


def _parse_period(cell: str, frequency: str) -> int:
    """Map a period cell to an integer calendar position.

    Positions count steps of the declared frequency from a fixed epoch, so
    adjacency (difference == 1) means calendar-adjacent. Any other spelling
    is refused: there is no date sniffing.
    """
    s = cell.strip()
    if frequency == "monthly":
        m = _PERIOD_RES["monthly"].match(s)
        if m:
            year, month = int(m.group(1)), int(m.group(2))
            if not 1 <= month <= 12:
                raise InputError("invalid_period", f"Invalid month in period '{cell}'.", {"value": cell, "frequency": frequency})
            return year * 12 + (month - 1)
        m = _PERIOD_RES["monthly_iso"].match(s)
        if m:
            year, month, day = int(m.group(1)), int(m.group(2)), int(s[-2:])
            try:
                date(year, month, day)
            except ValueError as exc:
                raise InputError("invalid_period", f"Invalid date in period '{cell}'.", {"value": cell, "frequency": frequency}) from exc
            return year * 12 + (month - 1)
    elif frequency == "quarterly":
        m = _PERIOD_RES["quarterly"].match(s)
        if m:
            year, quarter = int(m.group(1)), int(m.group(2))
            if month_ok := (1 <= quarter <= 4):
                return year * 4 + (quarter - 1)
            raise InputError("invalid_period", f"Invalid quarter in period '{cell}'.", {"value": cell, "frequency": frequency})
        m = _PERIOD_RES["quarterly_iso"].match(s)
        if m:
            year, month, day = int(m.group(1)), int(m.group(2)), int(s[-2:])
            try:
                date(year, month, day)
            except ValueError as exc:
                raise InputError("invalid_period", f"Invalid date in period '{cell}'.", {"value": cell, "frequency": frequency}) from exc
            if month % 3 != 1:
                raise InputError(
                    "invalid_period",
                    f"Period '{cell}' is not a quarter-start date for frequency 'quarterly'.",
                    {"value": cell, "frequency": frequency},
                )
            return year * 4 + ((month - 1) // 3)
    elif frequency == "annual":
        m = _PERIOD_RES["annual"].match(s)
        if m:
            return int(m.group(1))
    elif frequency == "daily":
        m = _PERIOD_RES["daily"].match(s)
        if m:
            year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
            try:
                d = date(year, month, day)
            except ValueError as exc:
                raise InputError("invalid_period", f"Invalid date in period '{cell}'.", {"value": cell, "frequency": frequency}) from exc
            return d.toordinal()
    elif frequency == "weekly":
        m = _PERIOD_RES["weekly"].match(s)
        if m:
            year, week, weekday = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if not (1 <= week <= 53 and 1 <= weekday <= 7):
                raise InputError("invalid_period", f"Invalid ISO week in period '{cell}'.", {"value": cell, "frequency": frequency})
            try:
                d = date.fromisocalendar(year, week, weekday)
            except ValueError as exc:
                raise InputError("invalid_period", f"Invalid ISO week in period '{cell}'.", {"value": cell, "frequency": frequency}) from exc
            return d.toordinal() // 7
    raise InputError(
        "invalid_period",
        f"Period '{cell}' does not match the declared frequency '{frequency}'.",
        {"value": cell, "frequency": frequency},
    )


def _format_period(position: int, frequency: str) -> str:
    if frequency == "monthly":
        return f"{position // 12:04d}-{position % 12 + 1:02d}"
    if frequency == "quarterly":
        return f"{position // 4:04d}Q{position % 4 + 1}"
    if frequency == "annual":
        return f"{position:04d}"
    if frequency == "daily":
        return date.fromordinal(position).isoformat()
    if frequency == "weekly":
        d = date.fromordinal(position * 7)
        iso = d.isocalendar()
        return f"{iso.year:04d}-W{iso.week:02d}-{iso.weekday}"
    return str(position)


def _normalize_frequency(value: Any) -> str:
    if not isinstance(value, str):
        raise InputError("invalid_frequency", "frequency must be a string.", {})
    freq = value.strip().lower()
    if freq == "yearly":
        freq = "annual"
    if freq not in FREQUENCIES:
        raise InputError(
            "invalid_frequency",
            "frequency must be one of: " + ", ".join(FREQUENCIES) + ".",
            {"frequency": value},
        )
    return freq


# ---------------------------------------------------------------------------
# Prepared (confirmed sample)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Prepared:
    """Confirmed, typed, calendar-aligned sample plus lineage.

    ``frame`` columns keep original labels in original order. Numeric role
    columns are ``float`` (missing = ``None``); key columns remain text.
    ``row_ids`` is aligned with both the frame rows and ``periods``/
    ``entities``. ``lineage`` is JSON-safe and records the dataset hash,
    canonical declaration, exclusions by reason, transformations, gaps,
    and parent identity.
    """

    frame: Any  # pandas DataFrame
    row_ids: tuple[str, ...]
    effective_sample_id: str
    declaration: dict[str, Any]
    lineage: dict[str, Any]
    periods: tuple[int, ...] | None
    entities: tuple[str, ...] | None
    # Internal safe typed view used by transform(); kept JSON-hashable via
    # _values_fingerprint below. Not part of the public seam.
    _values: tuple[tuple[Any, ...], ...] = field(default=(), repr=False)
    _columns: tuple[str, ...] = field(default=(), repr=False)
    _numeric_columns: frozenset[str] = field(default=frozenset(), repr=False)
    _parent_effective_sample_id: str | None = field(default=None, repr=False)

    @property
    def row_count(self) -> int:
        return len(self.row_ids)

    @property
    def columns(self) -> tuple[str, ...]:
        return self._columns

    def values_for(self, column: str) -> tuple[Any, ...]:
        idx = self._columns.index(column)
        return tuple(row[idx] for row in self._values)


def _row_key_hash(row_key: str) -> str:
    return hashlib.sha256(row_key.encode("utf-8")).hexdigest()


def _values_fingerprint(columns: tuple[str, ...], values: tuple[tuple[Any, ...], ...]) -> str:
    """Deterministic fingerprint of the typed cell values (None-aware)."""
    payload: list[list[Any]] = []
    for row in values:
        cells: list[Any] = []
        for cell in row:
            if cell is None:
                cells.append(None)
            elif isinstance(cell, float):
                if not math.isfinite(cell):
                    raise InputError("non_finite_value", "Non-finite numeric value in sample.", {})
                cells.append(repr(cell))
            elif isinstance(cell, str):
                cells.append(cell)
            else:
                raise InputError("non_typed_value", "Sample cell is not text, number, or missing.", {})
        payload.append(cells)
    return _sha256_text(_canonical_json({"columns": list(columns), "values": payload}))


def _effective_sample_id(payload: dict[str, Any]) -> str:
    return "es_" + hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _build_frame(columns: tuple[str, ...], values: tuple[tuple[Any, ...], ...]) -> Any:
    import pandas as pd

    frame = pd.DataFrame(list(values), columns=list(columns))
    # Enforce object dtype so verbatim text like "001" can never be coerced
    # by later operations; numeric columns already hold floats/None.
    for col in columns:
        frame[col] = frame[col].astype(object)
    return frame


def _validate_declaration_shape(declaration: Any) -> dict[str, Any]:
    if not isinstance(declaration, dict):
        raise InputError(
            "invalid_declaration",
            "declaration must be a mapping.",
            {"received_type": type(declaration).__name__},
        )
    decl = _json_safe_copy(declaration, code="invalid_declaration")
    # Reject unknown top-level fields explicitly (mirrors hosted strictness:
    # typos must not silently drop research-design choices).
    allowed_top = {"dataset_version_id", "model_variant_id", "data_type", "roles", "settings", "preparation_policy"}
    unknown = sorted(set(decl) - allowed_top)
    if unknown:
        raise InputError(
            "unknown_declaration_field",
            "Unknown declaration field(s): " + ", ".join(unknown) + ".",
            {"fields": unknown},
        )
    return decl


def _validate_roles(
    dataset: Dataset,
    roles: dict[str, Any],
    data_type: str,
    declaration: dict[str, Any],
) -> dict[str, Any]:
    """Validate the roles mapping; return the normalized roles dict."""
    if not isinstance(roles, dict):
        raise InputError("invalid_roles", "roles must be a mapping.", {})
    allowed = {
        "dependent", "regressors", "endogenous", "included_exogenous",
        "excluded_instruments", "censoring", "entity_key", "time_key", "frequency",
    }
    unknown = sorted(set(roles) - allowed)
    if unknown:
        raise InputError(
            "unknown_role",
            "Unknown role field(s): " + ", ".join(unknown) + ".",
            {"fields": unknown},
        )

    headers = dataset.headers

    def require_column(name: Any, field_name: str) -> str:
        if not isinstance(name, str) or name == "":
            raise InputError(
                "invalid_role_column",
                f"Role '{field_name}' must name a column.",
                {"field": field_name},
            )
        if name not in headers:
            raise InputError(
                "unknown_column",
                f"Column '{name}' declared for role '{field_name}' does not exist.",
                {"column": name, "field": field_name},
            )
        return name

    normalized: dict[str, Any] = {}

    dependent = roles.get("dependent")
    if dependent is not None:
        normalized["dependent"] = require_column(dependent, "dependent")
    else:
        normalized["dependent"] = None

    lists: dict[str, list[str]] = {}
    for key in _ROLE_LIST_KEYS:
        raw_list = roles.get(key)
        if raw_list is None:
            lists[key] = []
            normalized[key] = []
            continue
        if not isinstance(raw_list, (list, tuple)) or isinstance(raw_list, str):
            raise InputError(
                "invalid_role_list",
                f"Role '{key}' must be a list of column names.",
                {"field": key},
            )
        cols: list[str] = []
        for item in raw_list:
            cols.append(require_column(item, key))
        if len(set(cols)) != len(cols):
            raise InputError(
                "duplicate_role_column",
                f"Role '{key}' lists a column more than once.",
                {"field": key},
            )
        lists[key] = cols
        normalized[key] = cols

    # Disjointness across dependent + all lists.
    owner: dict[str, str] = {}
    all_named: dict[str, str] = {}
    if normalized["dependent"] is not None:
        all_named[normalized["dependent"]] = "dependent"
    for key, cols in lists.items():
        for col in cols:
            if col in all_named:
                raise InputError(
                    "overlapping_roles",
                    f"Column '{col}' is declared in both '{all_named[col]}' and '{key}'; "
                    "endogenous, included exogenous, excluded instruments, and regressors must be disjoint.",
                    {"column": col, "fields": [all_named[col], key]},
                )
            all_named[col] = key

    censoring = roles.get("censoring")
    if censoring is not None:
        if not isinstance(censoring, dict):
            raise InputError("invalid_censoring", "censoring must be a mapping or None.", {})
        unknown_c = sorted(set(censoring) - {"lower", "upper"})
        if unknown_c:
            raise InputError(
                "invalid_censoring",
                "censoring keys must be 'lower' and/or 'upper'.",
                {"fields": unknown_c},
            )
        if not censoring:
            raise InputError(
                "invalid_censoring",
                "censoring declares no bound; declare a lower and/or upper bound or omit censoring.",
                {},
            )
        clean_c: dict[str, float] = {}
        for side, bound in censoring.items():
            if isinstance(bound, bool) or not isinstance(bound, (int, float)):
                raise InputError(
                    "invalid_censoring",
                    f"censoring.{side} must be a finite number.",
                    {"field": side},
                )
            if not math.isfinite(float(bound)):
                raise InputError(
                    "invalid_censoring",
                    f"censoring.{side} must be finite.",
                    {"field": side},
                )
            clean_c[side] = float(bound)
        if "lower" in clean_c and "upper" in clean_c and not clean_c["lower"] < clean_c["upper"]:
            raise InputError(
                "invalid_censoring",
                "censoring lower bound must be strictly below the upper bound.",
                {},
            )
        normalized["censoring"] = clean_c
    else:
        normalized["censoring"] = None

    entity_key = roles.get("entity_key")
    time_key = roles.get("time_key")
    frequency_raw = roles.get("frequency")

    if data_type == "panel":
        if entity_key is None or time_key is None:
            raise InputError(
                "missing_key_role",
                "panel data_type requires entity_key and time_key roles.",
                {"data_type": data_type},
            )
        normalized["entity_key"] = require_column(entity_key, "entity_key")
        normalized["time_key"] = require_column(time_key, "time_key")
        if frequency_raw is None:
            raise InputError(
                "missing_frequency",
                "panel data_type requires a declared frequency.",
                {"data_type": data_type},
            )
        normalized["frequency"] = _normalize_frequency(frequency_raw)
    elif data_type == "time_series":
        if entity_key is not None:
            raise InputError(
                "unexpected_entity_key",
                "time_series data_type forbids entity_key.",
                {"data_type": data_type},
            )
        if time_key is None:
            raise InputError(
                "missing_key_role",
                "time_series data_type requires a time_key role.",
                {"data_type": data_type},
            )
        normalized["entity_key"] = None
        normalized["time_key"] = require_column(time_key, "time_key")
        if frequency_raw is None:
            raise InputError(
                "missing_frequency",
                "time_series data_type requires a declared frequency.",
                {"data_type": data_type},
            )
        normalized["frequency"] = _normalize_frequency(frequency_raw)
    else:  # cross_section
        if entity_key is not None or time_key is not None:
            raise InputError(
                "unexpected_key_role",
                "cross_section data_type forbids entity_key and time_key.",
                {"data_type": data_type},
            )
        if frequency_raw is not None:
            raise InputError(
                "unexpected_frequency",
                "cross_section data_type forbids frequency.",
                {"data_type": data_type},
            )
        normalized["entity_key"] = None
        normalized["time_key"] = None
        normalized["frequency"] = None

    # Keys must not collide with analysis columns.
    key_cols = {c for c in (normalized["entity_key"], normalized["time_key"]) if c}
    for col in key_cols:
        if col in all_named:
            raise InputError(
                "key_role_overlap",
                f"Key column '{col}' cannot also be a modeling role.",
                {"column": col},
            )

    return normalized


def _validate_prep_policy(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {
            "missing": "report_only",
            "outlier_screen": "flag_only",
            "transformations_authorized": [],
        }
    if not isinstance(raw, dict):
        raise InputError("invalid_preparation_policy", "preparation_policy must be a mapping.", {})
    unknown = sorted(set(raw) - {"missing", "outlier_screen", "transformations_authorized"})
    if unknown:
        raise InputError(
            "invalid_preparation_policy",
            "Unknown preparation_policy field(s): " + ", ".join(unknown) + ".",
            {"fields": unknown},
        )
    missing = raw.get("missing", "report_only")
    if missing not in _MISSING_POLICIES:
        raise InputError(
            "unsupported_missing_policy",
            "preparation_policy.missing must be 'report_only' or 'complete_case'.",
            {"missing": missing if isinstance(missing, str) else type(missing).__name__},
        )
    outlier = raw.get("outlier_screen", "flag_only")
    if outlier not in _OUTLIER_POLICIES:
        raise InputError(
            "unsupported_outlier_policy",
            "preparation_policy.outlier_screen must be 'flag_only' or 'report_only'.",
            {"outlier_screen": outlier if isinstance(outlier, str) else type(outlier).__name__},
        )
    authorized = raw.get("transformations_authorized", [])
    if authorized is None:
        authorized = []
    if not isinstance(authorized, (list, tuple)) or isinstance(authorized, str):
        raise InputError(
            "invalid_preparation_policy",
            "transformations_authorized must be a list.",
            {},
        )
    auth_list: list[str] = []
    for item in authorized:
        if item not in _TRANSFORM_OPS:
            raise InputError(
                "unsupported_transformation",
                f"Transformation '{item}' is not authorized-supported; "
                "allowed: first_difference, natural_log, detrend.",
                {"operation": item if isinstance(item, str) else type(item).__name__},
            )
        if item not in auth_list:
            auth_list.append(item)
    return {
        "missing": missing,
        "outlier_screen": outlier,
        "transformations_authorized": auth_list,
    }


def _parse_numeric_cell(
    cell: str | None,
    *,
    column: str,
    row_index: int,
    decimal_separator: str,
) -> float | None:
    if cell is None:
        return None
    text = cell.strip()
    if text == "":
        return None
    candidate = text.replace(",", ".") if decimal_separator == "," else text
    try:
        value = float(candidate)
    except ValueError as exc:
        raise InputError(
            "non_numeric_value",
            f"Cell in column '{column}' at data row {row_index} is not numeric: '{cell[:40]}'.",
            {"column": column, "row": row_index},
        ) from exc
    if not math.isfinite(value):
        raise InputError(
            "non_finite_value",
            f"Cell in column '{column}' at data row {row_index} is not finite.",
            {"column": column, "row": row_index},
        )
    return value


def prepare(dataset: Dataset, declaration: dict) -> Prepared:
    """Build the confirmed Effective Sample from a parsed ``Dataset``.

    Validates declaration shape, role existence/disjointness, calendar keys
    (valid, unique), numerics for modeling columns, and the missing-value
    policy. Never imputes, winsorizes, aggregates, or deduplicates.
    """
    if not isinstance(dataset, Dataset):
        raise InputError(
            "invalid_dataset",
            "dataset must be a Dataset produced by parse_csv.",
            {"received_type": type(dataset).__name__},
        )
    decl = _validate_declaration_shape(declaration)

    data_type = decl.get("data_type")
    if data_type is None:
        raise InputError("missing_data_type", "declaration.data_type is required.", {})
    if data_type not in _DATA_TYPES:
        raise InputError(
            "invalid_data_type",
            "data_type must be 'panel', 'time_series', or 'cross_section'.",
            {"data_type": data_type if isinstance(data_type, str) else type(data_type).__name__},
        )

    roles_raw = decl.get("roles")
    if roles_raw is None:
        raise InputError("missing_roles", "declaration.roles is required.", {})
    roles = _validate_roles(dataset, roles_raw, data_type, decl)  # type: ignore[arg-type]

    settings_raw = decl.get("settings")
    if settings_raw is None:
        settings_raw = {}
    if not isinstance(settings_raw, dict):
        raise InputError("invalid_settings", "settings must be a mapping.", {})
    settings = _json_safe_copy(settings_raw, code="invalid_settings")
    deterministic_terms = settings.get("deterministic_terms", [])
    if deterministic_terms is None:
        deterministic_terms = []
    if not isinstance(deterministic_terms, (list, tuple)) or any(
        not isinstance(t, str) for t in deterministic_terms
    ):
        raise InputError(
            "invalid_settings",
            "settings.deterministic_terms must be a list of strings.",
            {},
        )
    settings["deterministic_terms"] = list(deterministic_terms)

    sig = settings.get("significance_level", 0.05)
    if isinstance(sig, bool) or not isinstance(sig, (int, float)) or not math.isfinite(float(sig)):
        raise InputError(
            "invalid_significance_level",
            "settings.significance_level must be a finite number in (0, 0.5).",
            {},
        )
    if not (0 < float(sig) < 0.5):
        raise InputError(
            "invalid_significance_level",
            "settings.significance_level must be in (0, 0.5).",
            {"significance_level": float(sig)},
        )
    settings["significance_level"] = float(sig)

    prep_policy = _validate_prep_policy(decl.get("preparation_policy"))

    # Canonical declaration stored on Prepared (informational ids carried
    # verbatim when present; unknown informational fields already refused).
    canonical_decl: dict[str, Any] = {
        "data_type": data_type,
        "roles": roles,
        "settings": settings,
        "preparation_policy": prep_policy,
    }
    for optional in ("dataset_version_id", "model_variant_id"):
        if optional in decl:
            canonical_decl[optional] = decl[optional]

    headers = dataset.headers
    col_index = {name: i for i, name in enumerate(headers)}
    decimal_separator = dataset.metadata.get("decimal_separator", ".")
    assert isinstance(decimal_separator, str)

    entity_idx = col_index[roles["entity_key"]] if roles["entity_key"] else None
    time_idx = col_index[roles["time_key"]] if roles["time_key"] else None
    frequency: str | None = roles["frequency"]

    model_columns: list[str] = []
    if roles["dependent"] is not None:
        model_columns.append(roles["dependent"])
    for key in _ROLE_LIST_KEYS:
        model_columns.extend(roles[key])

    # Pass 1: keys + numerics per source row (0-based data-row index).
    keyed: list[dict[str, Any]] = []
    seen_keys: dict[str, int] = {}
    for r_i, row in enumerate(dataset.rows):
        if time_idx is not None:
            assert frequency is not None
            period_cell = row[time_idx]
            if period_cell is None or period_cell.strip() == "":
                raise InputError(
                    "missing_key",
                    f"Missing period key at data row {r_i}.",
                    {"row": r_i, "column": roles["time_key"]},
                )
            position = _parse_period(period_cell, frequency)
        else:
            position = None

        if entity_idx is not None:
            entity_cell = row[entity_idx]
            if entity_cell is None or entity_cell.strip() == "":
                raise InputError(
                    "missing_key",
                    f"Missing entity key at data row {r_i}.",
                    {"row": r_i, "column": roles["entity_key"]},
                )
            entity = entity_cell.strip()
        else:
            entity = None

        if data_type == "panel":
            assert entity is not None and position is not None
            key_str = f"{entity}@{position}"
        elif data_type == "time_series":
            assert position is not None
            key_str = f"@{position}"
        else:
            key_str = f"row:{r_i}"
        if key_str in seen_keys:
            raise InputError(
                "duplicate_key",
                f"Duplicate calendar key '{key_str}' at data rows {seen_keys[key_str]} and {r_i}; "
                "duplicate entity-period keys are rejected, never aggregated.",
                {"key": key_str, "rows": [seen_keys[key_str], r_i]},
            )
        seen_keys[key_str] = r_i

        numerics: dict[str, float | None] = {}
        for col in model_columns:
            numerics[col] = _parse_numeric_cell(
                row[col_index[col]],
                column=col,
                row_index=r_i,
                decimal_separator=decimal_separator,
            )

        keyed.append(
            {
                "source_row": r_i,
                "key": key_str,
                "entity": entity,
                "position": position,
                "numerics": numerics,
                "cells": row,
            }
        )

    # Missingness: report_only keeps rows (missing stays None, counted in
    # lineage); complete_case excludes rows missing any modeling value.
    missing_counts: dict[str, int] = {col: 0 for col in model_columns}
    for item in keyed:
        for col in model_columns:
            if item["numerics"][col] is None:
                missing_counts[col] += 1

    exclusions: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    if prep_policy["missing"] == "complete_case":
        for item in keyed:
            missing_cols = [c for c in model_columns if item["numerics"][c] is None]
            if missing_cols:
                exclusions.append(
                    {
                        "row_key": item["key"],
                        "row_key_hash": _row_key_hash(item["key"]),
                        "reason": "complete_case_missing",
                        "policy_ref": "preparation_policy.missing=complete_case",
                        "columns": missing_cols,
                    }
                )
            else:
                kept.append(item)
    else:
        kept = list(keyed)

    # Calendar ordering: time_series by position; panel by (entity, position)
    # preserving entity first-appearance order; cross_section input order.
    if data_type == "time_series":
        kept.sort(key=lambda it: it["position"])
    elif data_type == "panel":
        entity_order: dict[str, int] = {}
        for item in keyed:
            ent = item["entity"]
            assert ent is not None
            if ent not in entity_order:
                entity_order[ent] = len(entity_order)
        kept.sort(key=lambda it: (entity_order[it["entity"]], it["position"]))

    # Count gaps without allocating every missing date in a sparse calendar.
    # The display budget is shared across entities; counts remain exact.
    missing_periods: list[str] = []
    missing_period_count = 0
    entity_gaps: dict[str, list[str]] = {}
    entity_gap_counts: dict[str, int] = {}

    def gap_summary(positions: list[int], budget: int) -> tuple[int, list[str]]:
        count = 0
        examples: list[str] = []
        for a, b in zip(positions, positions[1:]):
            span = max(0, b - a - 1)
            count += span
            take = min(span, budget - len(examples))
            examples.extend(_format_period(p, frequency) for p in range(a + 1, a + 1 + take))
        return count, examples

    if data_type == "time_series" and frequency and kept:
        missing_period_count, missing_periods = gap_summary([it["position"] for it in kept], 64)
    elif data_type == "panel" and frequency:
        by_entity: dict[str, list[int]] = {}
        for it in kept:
            by_entity.setdefault(it["entity"], []).append(it["position"])
        remaining = 64
        for ent, plist in by_entity.items():
            count, gaps = gap_summary(plist, remaining)
            if count:
                entity_gap_counts[ent] = count
            if gaps:
                entity_gaps[ent] = gaps
                remaining -= len(gaps)

    # Typed values in original column order: modeling cols numeric, else text.
    model_set = set(model_columns)
    values: list[tuple[Any, ...]] = []
    row_ids: list[str] = []
    periods_list: list[int] | None = [] if time_idx is not None else None
    entities_list: list[str] | None = [] if entity_idx is not None else None
    for item in kept:
        row_ids.append(item["key"])
        if periods_list is not None:
            periods_list.append(item["position"])
        if entities_list is not None:
            entities_list.append(item["entity"])
        cells_out: list[Any] = []
        for col in headers:
            if col in model_set:
                cells_out.append(item["numerics"][col])
            else:
                raw_cell = item["cells"][col_index[col]]
                # Key columns: verbatim trimmed text; other text verbatim.
                if col in (roles["entity_key"], roles["time_key"]):
                    cells_out.append(raw_cell.strip() if raw_cell is not None else None)
                else:
                    cells_out.append(raw_cell)
        values.append(tuple(cells_out))

    values_t = tuple(values)
    row_ids_t = tuple(row_ids)
    periods_t: tuple[int, ...] | None = tuple(periods_list) if periods_list is not None else None
    entities_t: tuple[str, ...] | None = tuple(entities_list) if entities_list is not None else None

    values_fp = _values_fingerprint(headers, values_t)
    sample_payload = {
        "content_sha256": dataset.content_sha256,
        "declaration_canonical": _canonical_json(canonical_decl),
        "ordered_row_keys": list(row_ids_t),
        "values_fingerprint": values_fp,
        "transformations": [],
        "exclusions": exclusions,
    }
    effective_id = _effective_sample_id(sample_payload)

    lineage: dict[str, Any] = {
        "content_sha256": dataset.content_sha256,
        "declaration_hash": _sha256_text(_canonical_json(canonical_decl)),
        "data_type": data_type,
        "frequency": frequency,
        "missing_counts": missing_counts,
        "missing_periods": missing_periods,
        "missing_period_count": missing_period_count,
        "missing_periods_truncated": len(missing_periods) < missing_period_count,
        "entity_gaps": entity_gaps,
        "entity_gap_counts": entity_gap_counts,
        "exclusions": exclusions,
        "transformations": [],
        "parent_effective_sample_id": None,
        "row_key_count": len(row_ids_t),
        "dataset_metadata": _json_safe_copy(dataset.metadata),
    }

    return Prepared(
        frame=_build_frame(headers, values_t),
        row_ids=row_ids_t,
        effective_sample_id=effective_id,
        declaration=canonical_decl,
        lineage=lineage,
        periods=periods_t,
        entities=entities_t,
        _values=values_t,
        _columns=headers,
        _numeric_columns=frozenset(model_columns),
        _parent_effective_sample_id=None,
    )


# ---------------------------------------------------------------------------
# transform (authorized, calendar-safe)
# ---------------------------------------------------------------------------


def _authorized_ops(prepared: Prepared) -> set[str]:
    policy = prepared.declaration.get("preparation_policy") or {}
    authorized = set(policy.get("transformations_authorized") or [])
    for entry in prepared.lineage.get("transformations", []):
        if isinstance(entry, dict) and entry.get("op"):
            authorized.add(str(entry["op"]))
    return authorized


def _validate_plan(prepared: Prepared, plan: Any) -> list[dict[str, Any]]:
    if not isinstance(plan, dict):
        raise InputError(
            "invalid_plan",
            "transform plan must be a mapping with an 'operations' list.",
            {"received_type": type(plan).__name__},
        )
    unknown_top = sorted(set(plan) - {"operations"})
    if unknown_top:
        raise InputError(
            "invalid_plan",
            "Unknown transform plan field(s): " + ", ".join(unknown_top) + ".",
            {"fields": unknown_top},
        )
    operations = plan.get("operations")
    if operations is None:
        raise InputError("invalid_plan", "transform plan requires 'operations'.", {})
    if not isinstance(operations, (list, tuple)):
        raise InputError("invalid_plan", "operations must be a list.", {})
    if len(operations) == 0:
        raise InputError("empty_plan", "transform plan contains no operations.", {})

    data_type = prepared.declaration.get("data_type")
    authorized = _authorized_ops(prepared)

    normalized: list[dict[str, Any]] = []
    for i, raw_op in enumerate(operations):
        if not isinstance(raw_op, dict):
            raise InputError("invalid_operation", f"Operation {i} must be a mapping.", {"index": i})
        op_name = raw_op.get("op")
        if op_name not in _TRANSFORM_OPS:
            raise InputError(
                "unsupported_operation",
                f"Operation {i} '{op_name}' is not supported; "
                "allowed: first_difference, natural_log, detrend.",
                {"index": i, "op": op_name if isinstance(op_name, str) else type(op_name).__name__},
            )
        if op_name not in authorized:
            raise InputError(
                "unauthorized_transformation",
                f"Operation '{op_name}' is not in transformations_authorized.",
                {"op": op_name},
            )
        if data_type == "cross_section" and op_name == "first_difference":
            raise InputError(
                "calendar_op_on_cross_section",
                "first_difference requires a declared calendar (time_series or panel).",
                {"op": op_name},
            )
        allowed_keys = {"op", "columns", "factor", "term"}
        unknown_keys = sorted(set(raw_op) - allowed_keys)
        if unknown_keys:
            raise InputError(
                "invalid_operation",
                f"Operation {i} has unknown field(s): " + ", ".join(unknown_keys) + ".",
                {"index": i, "fields": unknown_keys},
            )
        if op_name == "detrend":
            if raw_op.get("columns"):
                raise InputError(
                    "invalid_operation",
                    "detrend does not take 'columns'; it removes the declared linear trend per series.",
                    {"index": i},
                )
            if raw_op.get("factor") is not None:
                raise InputError(
                    "invalid_operation",
                    "detrend does not take 'factor'.",
                    {"index": i},
                )
            term = raw_op.get("term", "linear_trend")
            if term != "linear_trend":
                raise InputError(
                    "unsupported_detrend_term",
                    "Only detrend term 'linear_trend' is supported in v1.",
                    {"index": i, "term": term if isinstance(term, str) else type(term).__name__},
                )
            normalized.append({"op": "detrend", "term": "linear_trend"})
            continue

        columns = raw_op.get("columns")
        if columns is None:
            raise InputError(
                "invalid_operation",
                f"Operation '{op_name}' requires 'columns'.",
                {"index": i, "op": op_name},
            )
        if isinstance(columns, str) or not isinstance(columns, (list, tuple)):
            raise InputError(
                "invalid_operation",
                f"Operation '{op_name}' columns must be a list of column names.",
                {"index": i, "op": op_name},
            )
        cols = list(columns)
        if not cols:
            raise InputError(
                "invalid_operation",
                f"Operation '{op_name}' requires at least one column.",
                {"index": i, "op": op_name},
            )
        for col in cols:
            if col not in prepared._columns:
                raise InputError(
                    "unknown_column",
                    f"Column '{col}' does not exist in the prepared sample.",
                    {"column": col, "op": op_name},
                )
            if col not in prepared._numeric_columns:
                raise InputError(
                    "non_numeric_column",
                    f"Column '{col}' is not a numeric modeling column; refusing to transform it.",
                    {"column": col, "op": op_name},
                )
        if len(set(cols)) != len(cols):
            raise InputError(
                "duplicate_column",
                f"Operation '{op_name}' lists a column more than once.",
                {"index": i, "op": op_name},
            )
        entry: dict[str, Any] = {"op": op_name, "columns": cols}
        if op_name == "natural_log":
            if raw_op.get("term") is not None:
                raise InputError(
                    "invalid_operation",
                    "natural_log does not take 'term'.",
                    {"index": i},
                )
            factor = raw_op.get("factor", 1.0)
            if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(float(factor)) or float(factor) == 0.0:
                raise InputError(
                    "invalid_factor",
                    "natural_log factor must be a finite non-zero number.",
                    {"index": i},
                )
            entry["factor"] = float(factor)
        elif raw_op.get("factor") is not None or raw_op.get("term") is not None:
            raise InputError(
                "invalid_operation",
                f"Operation '{op_name}' takes only 'op' and 'columns'.",
                {"index": i, "op": op_name},
            )
        normalized.append(entry)
    return normalized


def _apply_natural_log(
    columns: tuple[str, ...],
    values: tuple[tuple[Any, ...], ...],
    op: dict[str, Any],
) -> tuple[tuple[Any, ...], ...]:
    factor = float(op["factor"])
    targets = op["columns"]
    out: list[tuple[Any, ...]] = []
    for r_i, row in enumerate(values):
        cells = list(row)
        for col in targets:
            idx = columns.index(col)
            value = cells[idx]
            if value is None:
                continue  # missing stays missing; never invented
            if not isinstance(value, float):
                raise InputError(
                    "non_numeric_value",
                    f"Column '{col}' at sample row {r_i} is not numeric.",
                    {"column": col, "row": r_i},
                )
            if not math.isfinite(value) or value <= 0:
                raise InputError(
                    "log_domain",
                    f"natural_log requires finite strictly positive input; "
                    f"column '{col}' at sample row {r_i} has value {value!r}. "
                    "No offset, log1p, or deletion is applied.",
                    {"column": col, "row": r_i},
                )
            cells[idx] = math.log(value) * factor
        out.append(tuple(cells))
    return tuple(out)


def _apply_first_difference(
    prepared: Prepared,
    values: tuple[tuple[Any, ...], ...],
    op: dict[str, Any],
) -> tuple[tuple[Any, ...], tuple[str, ...], tuple[int, ...] | None, tuple[str, ...] | None, list[dict[str, Any]]]:
    """Calendar- and entity-safe first difference.

    A row survives only when its predecessor is calendar-adjacent within the
    same entity (difference of positions == 1). Rows without a valid
    predecessor are dropped and recorded by reason; they are never bridged.
    """
    columns = prepared._columns
    targets = op["columns"]
    periods = prepared.periods
    entities = prepared.entities
    target_idx = [columns.index(c) for c in targets]

    # Index rows by (entity, position) for predecessor lookup.
    by_key: dict[tuple[str | None, int], int] = {}
    for i in range(len(values)):
        ent = entities[i] if entities is not None else None
        pos = periods[i] if periods is not None else None
        assert pos is not None, "first_difference requires a calendar"
        by_key[(ent, pos)] = i

    kept_rows: list[tuple[Any, ...]] = []
    kept_ids: list[str] = []
    kept_periods: list[int] = []
    kept_entities: list[str] = []
    drops: list[dict[str, Any]] = []

    for i, row in enumerate(values):
        ent = entities[i] if entities is not None else None
        pos = periods[i] if periods is not None else None
        assert pos is not None
        pred_i = by_key.get((ent, pos - 1))
        if pred_i is None:
            if ent is not None:
                # Distinguish first-in-entity from a gap after a present row.
                has_any_earlier = any(e == ent and (periods[j] or 0) < pos for j, e in enumerate(entities or ()))
                reason = "gap_in_calendar" if has_any_earlier else "first_in_entity"
            else:
                has_any_earlier = any((periods[j] or 0) < pos for j in range(len(values)))
                reason = "gap_in_calendar" if has_any_earlier else "first_in_sample"
            drops.append(
                {
                    "row_id": prepared.row_ids[i],
                    "row_key_hash": _row_key_hash(prepared.row_ids[i]),
                    "reason": reason,
                    "policy_ref": "transform.first_difference",
                }
            )
            continue
        pred_row = values[pred_i]
        cells = list(row)
        missing_pred = False
        missing_cur = False
        for idx in target_idx:
            cur_val = cells[idx]
            pred_val = pred_row[idx]
            if cur_val is None or pred_val is None:
                if cur_val is None:
                    missing_cur = True
                if pred_val is None:
                    missing_pred = True
                cells[idx] = None
            else:
                cells[idx] = float(cur_val) - float(pred_val)
        if any(cells[idx] is None for idx in target_idx):
            reason = "missing_predecessor" if missing_pred and not missing_cur else "missing_value"
            drops.append(
                {
                    "row_id": prepared.row_ids[i],
                    "row_key_hash": _row_key_hash(prepared.row_ids[i]),
                    "reason": reason,
                    "policy_ref": "transform.first_difference",
                }
            )
            continue
        kept_rows.append(tuple(cells))
        kept_ids.append(prepared.row_ids[i])
        kept_periods.append(pos)
        if entities is not None:
            kept_entities.append(ent)  # type: ignore[arg-type]

    return (
        tuple(kept_rows),
        tuple(kept_ids),
        tuple(kept_periods) if periods is not None else None,
        tuple(kept_entities) if entities is not None else None,
        drops,
    )


def _apply_detrend(
    prepared: Prepared,
    values: tuple[tuple[Any, ...], ...],
    row_ids: tuple[str, ...],
    periods: tuple[int, ...] | None,
    entities: tuple[str, ...] | None,
) -> tuple[tuple[Any, ...], tuple[str, ...], tuple[int, ...] | None, tuple[str, ...] | None, list[dict[str, Any]]]:
    """Remove a per-series OLS linear trend on calendar position.

    For time_series there is one series; for panel, one trend per entity.
    Cross-section detrend is refused (no calendar). Rows in series with
    fewer than 2 finite points or zero calendar spread cannot be detrended
    and are refused explicitly rather than silently kept.
    """
    data_type = prepared.declaration.get("data_type")
    if data_type == "cross_section" or periods is None:
        raise InputError(
            "calendar_op_on_cross_section",
            "detrend requires a declared calendar (time_series or panel).",
            {"op": "detrend"},
        )
    columns = prepared._columns
    numeric_idx = [i for i, c in enumerate(columns) if c in prepared._numeric_columns]
    if not numeric_idx:
        raise InputError(
            "no_numeric_columns",
            "detrend requires at least one numeric modeling column.",
            {"op": "detrend"},
        )

    # Group row indices by entity (single group for time_series).
    groups: dict[str | None, list[int]] = {}
    for i in range(len(values)):
        ent = entities[i] if entities is not None else None
        groups.setdefault(ent, []).append(i)

    out_rows: list[tuple[Any, ...]] = [tuple() for _ in values]
    for ent, idxs in groups.items():
        xs = [float(periods[i]) for i in idxs]
        if len(idxs) < 2 or max(xs) == min(xs):
            raise InputError(
                "insufficient_calendar_spread",
                "detrend requires at least two distinct calendar positions per series.",
                {"entity": ent},
            )
        n = len(idxs)
        x_mean = sum(xs) / n
        sxx = sum((x - x_mean) ** 2 for x in xs)
        if sxx == 0:
            raise InputError(
                "insufficient_calendar_spread",
                "detrend requires at least two distinct calendar positions per series.",
                {"entity": ent},
            )
        slopes: dict[int, float] = {}
        intercepts: dict[int, float] = {}
        for ci in numeric_idx:
            ys: list[float] = []
            for i in idxs:
                v = values[i][ci]
                if v is None or not isinstance(v, float):
                    # Detrend on incomplete data would invent values; refuse.
                    raise InputError(
                        "missing_value",
                        f"detrend requires complete numeric data; column '{columns[ci]}' "
                        f"is missing at sample row {i}.",
                        {"column": columns[ci], "row": i, "op": "detrend"},
                    )
                ys.append(float(v))
            y_mean = sum(ys) / n
            slope = sum((xs[k] - x_mean) * (ys[k] - y_mean) for k in range(n)) / sxx
            slopes[ci] = slope
            intercepts[ci] = y_mean - slope * x_mean
        for k, i in enumerate(idxs):
            cells = list(values[i])
            for ci in numeric_idx:
                cells[ci] = float(values[i][ci]) - (intercepts[ci] + slopes[ci] * xs[k])
            out_rows[i] = tuple(cells)

    return tuple(out_rows), row_ids, periods, entities, []


def transform(prepared: Prepared, plan: dict) -> Prepared:
    """Apply an authorized transformation plan; return a new ``Prepared``.

    The source ``Prepared`` is never mutated. Each operation must be in the
    declaration's ``transformations_authorized`` (or already recorded in
    lineage). Raises ``InputError`` on unauthorized, calendar-unsafe, or
    domain-invalid operations; never bridges gaps or entities.
    """
    if not isinstance(prepared, Prepared):
        raise InputError(
            "invalid_prepared",
            "prepared must be a Prepared produced by prepare().",
            {"received_type": type(prepared).__name__},
        )
    operations = _validate_plan(prepared, plan)

    values = prepared._values
    row_ids = prepared.row_ids
    periods = prepared.periods
    entities = prepared.entities
    # Working view that _apply_first_difference/_apply_detrend read through
    # `prepared` for columns/entities; keep a mutable shadow for chaining.
    lineage_transforms: list[dict[str, Any]] = _json_safe_copy(
        prepared.lineage.get("transformations", [])
    )
    all_drops: list[dict[str, Any]] = _json_safe_copy(prepared.lineage.get("exclusions", []))

    # Chained ops operate sequentially on the working sample. For simplicity
    # and safety we thread values/ids/periods/entities explicitly and use a
    # lightweight namespace for helpers that read `prepared` metadata.
    class _Working:
        pass

    for op in operations:
        shadow = _Working()  # type: ignore[assignment]
        shadow._columns = prepared._columns  # type: ignore[attr-defined]
        shadow._numeric_columns = prepared._numeric_columns  # type: ignore[attr-defined]
        shadow.periods = periods  # type: ignore[attr-defined]
        shadow.entities = entities  # type: ignore[attr-defined]
        shadow.row_ids = row_ids  # type: ignore[attr-defined]
        shadow.declaration = prepared.declaration  # type: ignore[attr-defined]

        if op["op"] == "natural_log":
            values = _apply_natural_log(prepared._columns, values, op)
            record = {"op": "natural_log", "columns": list(op["columns"]), "factor": float(op["factor"])}
        elif op["op"] == "first_difference":
            values, row_ids, periods, entities, drops = _apply_first_difference(
                shadow, values, op  # type: ignore[arg-type]
            )
            all_drops = all_drops + drops
            record = {"op": "first_difference", "columns": list(op["columns"])}
        elif op["op"] == "detrend":
            values, row_ids, periods, entities, drops = _apply_detrend(
                shadow, values, row_ids, periods, entities  # type: ignore[arg-type]
            )
            all_drops = all_drops + drops
            record = {"op": "detrend", "term": "linear_trend"}
        else:  # pragma: no cover - validated above
            raise InputError("unsupported_operation", f"Unsupported operation '{op['op']}'.", {})
        lineage_transforms.append(record)

    # Recompute gaps on the transformed sample.
    frequency = (prepared.declaration.get("roles") or {}).get("frequency")
    data_type = prepared.declaration.get("data_type")
    missing_periods: list[str] = []
    entity_gaps: dict[str, list[str]] = {}
    if frequency and periods:
        if data_type == "time_series":
            full = set(range(min(periods), max(periods) + 1))
            missing_periods = [_format_period(p, frequency) for p in sorted(full - set(periods))]
        elif data_type == "panel" and entities is not None:
            by_entity: dict[str, list[int]] = {}
            for ent, pos in zip(entities, periods):
                by_entity.setdefault(ent, []).append(pos)
            for ent, plist in by_entity.items():
                full_e = set(range(min(plist), max(plist) + 1))
                gaps = [_format_period(p, frequency) for p in sorted(full_e - set(plist))]
                if gaps:
                    entity_gaps[ent] = gaps

    values_fp = _values_fingerprint(prepared._columns, values)
    sample_payload = {
        "content_sha256": prepared.lineage.get("content_sha256"),
        "declaration_canonical": _canonical_json(prepared.declaration),
        "ordered_row_keys": list(row_ids),
        "values_fingerprint": values_fp,
        "transformations": lineage_transforms,
        "exclusions": all_drops,
    }
    effective_id = _effective_sample_id(sample_payload)

    new_lineage = dict(prepared.lineage)
    new_lineage["transformations"] = lineage_transforms
    new_lineage["exclusions"] = all_drops
    new_lineage["parent_effective_sample_id"] = prepared.effective_sample_id
    new_lineage["missing_periods"] = missing_periods
    new_lineage["entity_gaps"] = entity_gaps
    new_lineage["row_key_count"] = len(row_ids)

    return Prepared(
        frame=_build_frame(prepared._columns, values),
        row_ids=row_ids,
        effective_sample_id=effective_id,
        declaration=_json_safe_copy(prepared.declaration),
        lineage=new_lineage,
        periods=periods,
        entities=entities,
        _values=values,
        _columns=prepared._columns,
        _numeric_columns=prepared._numeric_columns,
        _parent_effective_sample_id=prepared.effective_sample_id,
    )
