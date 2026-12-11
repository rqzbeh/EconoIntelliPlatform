"""Finite canonical payloads and exact effective-sample binding for worker output."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .estimators.fit_contract import FitResult


class WireError(ValueError):
    """The worker attempted to publish an invalid payload or sample binding."""


def json_safe(value: Any) -> Any:
    """Return JSON-native data; reject non-finite numbers, arrays and unknown types."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isfinite(number):
            return number
        raise WireError('Non-finite statistical value in public payload')
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise WireError('Public object keys must be strings')
        return {key: json_safe(item) for key, item in value.items()}
    raise WireError('Unrecognized type in public payload')


def canonical_json(value: Any) -> str:
    """Encode stable, finite JSON for a worker-local versioned hash contract."""
    return json.dumps(json_safe(value), sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False)


def fingerprint(namespace: str, value: Any) -> str:
    """Hash typed canonical data under a distinct textual namespace."""
    payload = canonical_json(['econointelli-wire/1', namespace, value]).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def bind_fit(fit: FitResult, prepared: Any, *, settings: dict,
             scope_id: str | None = None) -> FitResult:
    """Bind actual ordered fitted rows; allow a separate run-local fit namespace.

    This checks provenance and shape, not statistical estimability. A
    transformation must already have produced its own prepared sample.
    """
    source = tuple(prepared.row_ids)
    if fit.sample_id != prepared.effective_sample_id or not fit.row_ids:
        raise WireError('Fit does not reference its actual input sample')
    positions = {row: i for i, row in enumerate(source)}
    if len(positions) != len(source):
        raise WireError('Input sample does not have unique observations')
    try:
        aligned = [positions[row] for row in fit.row_ids]
    except KeyError as exc:
        raise WireError('Fit contains observations outside its input sample') from exc
    if any(left >= right for left, right in zip(aligned, aligned[1:])):
        raise WireError('Fit reorders or duplicates its input observations')
    for array in (fit.residuals, fit.standardized_residuals, fit.design):
        if array is not None and (np.ndim(array) < 1 or len(array) != len(aligned)):
            raise WireError('Private diagnostic inputs are not aligned to fitted rows')
    sample = fit.sample_id
    if tuple(fit.row_ids) != source:
        sample = 'es_' + fingerprint('fitted-sample', [sample, fit.row_ids])
    result_id = 'fit_' + fingerprint('fit', [scope_id, fit.variant_id, fit.engine, sample, settings])
    json_safe(fit.summary())
    fit.fitted_sample_id = sample
    fit.fit_id = result_id
    return fit
