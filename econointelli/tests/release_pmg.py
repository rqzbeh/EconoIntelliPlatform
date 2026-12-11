"""Release evidence for V31, genuine PMG, not single-series ARDL aggregation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from econo.estimators.pmg import PmgError, fit_pmg
from test_pmg import oracle_joint_ml, simulate

pytestmark = pytest.mark.release_model


@pytest.mark.parametrize("_case", [0], ids=["V31-positive"])
def test_pmg_independent_joint_ml(_case):
    y, x, _ = simulate(seed=31, N=6, T=40, K=2, p=2, q=1, intercept=True)
    fitted = fit_pmg(y, x, p=2, q=1, intercept=True)
    oracle = oracle_joint_ml(y, x, p=2, q=1, intercept=True)
    # Separate unprofiled likelihood: coefficients and log variances are explicit.
    assert fitted["loglik"] >= oracle["loglik"] - 1e-6
    np.testing.assert_allclose(fitted["sigma2"], oracle["sigma2"], atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(fitted["adjustment"], oracle["phi"], atol=1e-5, rtol=1e-5)
    # Shared long-run coefficients, not MG averaging.
    assert np.asarray(fitted["theta"]).shape == (2,)
    assert fitted["n_groups"] == 6


@pytest.mark.parametrize("_case", [0], ids=["V31-adverse"])
def test_pmg_unbalanced_and_zero_variance_refused(_case):
    with pytest.raises(PmgError) as error:
        fit_pmg([[1.0, 2.0], [3.0]], [[[1.0], [2.0]]], p=1, q=0)
    assert error.value.code == "invalid_shape"
    with pytest.raises(PmgError) as error:
        fit_pmg(np.ones((2, 15)), np.ones((2, 15, 1)), p=1, q=0)
    assert error.value.code in {"sigma_boundary", "rank_deficient", "insufficient_sample"}
