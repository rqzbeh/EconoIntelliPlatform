from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from econo.catalog import CATALOG, BY_ID
from econo.estimators.fit_contract import FitResult
from econo.wire import WireError, bind_fit, canonical_json, fingerprint, json_safe


def test_catalog_exact_hierarchy_from_intake():
    intake = Path(__file__).resolve().parents[2] / '.scratch/econointelliplatform/intake.md'
    expected = []
    types = {'Cross-Sectional': 'cross_section', 'Time Series': 'time_series', 'Panel Data': 'panel'}
    for line in intake.read_text(encoding='utf-8').splitlines():
        if line.startswith('## Sequential diagnostic baseline'):
            break
        if not line.startswith('| '):
            continue
        columns = [cell.strip() for cell in line.split('|')[1:-1]]
        if columns[0] in types:
            expected.extend((types[columns[0]], columns[1], label) for label in columns[2].split(', '))
    assert len(BY_ID) == len(CATALOG) == 32
    assert [(variant.data_type, variant.group, variant.label) for variant in CATALOG] == expected


def test_canonical_json_has_stable_sorted_keys_and_strict_scalar_types():
    first = {'y': np.int64(3), 'x': (np.float64(1.5), np.bool_(True))}
    reordered = {'x': [1.5, True], 'y': 3}
    assert canonical_json(first) == '{"x":[1.5,true],"y":3}'
    assert fingerprint('fit', first) == fingerprint('fit', reordered)
    assert fingerprint('fit', first) != fingerprint('sample', first)


@pytest.mark.parametrize('bad', [float('nan'), np.float64('inf'), {3: 'x'}, np.arange(2), object()])
def test_invalid_wire_values_fail_closed(bad):
    with pytest.raises(WireError):
        json_safe({'nested': [bad]})


def test_fit_provenance_records_actual_order_and_excludes_private_arrays():
    p = SimpleNamespace(row_ids=('r_1', 'r_2', 'r_3'), effective_sample_id='es_input')
    f = FitResult('ar', 'test', 'es_input', ('r_2', 'r_3'), coefficients={'a': 1.0},
                  residuals=np.array([0.1, 0.2]), native=object())
    bind_fit(f, p, settings={'lag': 1})
    assert f.fitted_sample_id.startswith('es_')
    assert f.fitted_sample_id != p.effective_sample_id
    assert f.fit_id.startswith('fit_')
    assert not {'residuals', 'native', 'row_ids'} & f.summary().keys()
    second = FitResult('ar', 'test', 'es_input', ('r_1', 'r_3'))
    bind_fit(second, p, settings={'lag': 1})
    assert second.fitted_sample_id != f.fitted_sample_id


@pytest.mark.parametrize('rows, source, residuals', [
    (('foreign',), 'es_input', None), (('r_2', 'r_1'), 'es_input', None),
    (('r_1', 'r_1'), 'es_input', None), (('r_1',), 'es_other', None),
    (('r_1',), 'es_input', np.array([0.1, 0.2])),
])
def test_bad_fit_binding_fails_before_publication(rows, source, residuals):
    p = SimpleNamespace(row_ids=('r_1', 'r_2'), effective_sample_id='es_input')
    f = FitResult('ar', 'test', source, rows, residuals=residuals)
    with pytest.raises(WireError):
        bind_fit(f, p, settings={})
    assert f.fit_id is None
