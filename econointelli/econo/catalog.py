"""Stable model registry shared by the worker and hosted capability projection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Variant:
    id: str
    label: str
    data_type: str
    group: str
    family: str


_GROUPS = (
    ('cross_section', 'Classical', 'linear', (
        ('ols', 'OLS'), ('wls', 'WLS'), ('iv_2sls', '2SLS'), ('iv_liml', 'IV'),
    )),
    ('cross_section', 'Qualitative', 'linear', (
        ('logit', 'Logit'), ('probit', 'Probit'), ('tobit', 'Tobit', 'r'),
    )),
    ('cross_section', 'Count', 'linear', (
        ('poisson', 'Poisson'), ('negative_binomial_nb2', 'Negative Binomial'),
    )),
    ('cross_section', 'Quantile Regression', 'linear', (('quantile_regression', 'Quantile Regression'),)),
    ('time_series', 'Univariate', 'series', (
        ('ar', 'AR'), ('ma', 'MA'), ('arma', 'ARMA'), ('arima', 'ARIMA'), ('sarima', 'SARIMA'),
    )),
    ('time_series', 'Volatility', 'series', (
        ('arch', 'ARCH'), ('garch', 'GARCH'), ('tarch', 'TARCH'), ('egarch', 'EGARCH'), ('gjr_garch', 'GJR-GARCH'),
    )),
    ('time_series', 'Multivariate', 'series', (
        ('var', 'VAR'), ('svar', 'SVAR'), ('varx', 'VARX'), ('vecm', 'VECM'),
        ('structural_vecm', 'Structural VECM', 'r'),
    )),
    ('panel', 'Static', 'linear', (
        ('pooled_ols', 'Pooled OLS'), ('fixed_effects', 'Fixed Effects'), ('random_effects', 'Random Effects'),
    )),
    ('panel', 'Dynamic', 'linear', (
        ('panel_var', 'Panel VAR', 'r'), ('arellano_bond', 'Arellano-Bond GMM'),
        ('panel_ardl_pmg', 'Panel ARDL', 'pmg'), ('panel_logit_dynamic_cre', 'Panel Logit', 'r'),
    )),
)
CATALOG = tuple(Variant(entry[0], entry[1], kind, group, entry[2] if len(entry) == 3 else family)
                for kind, group, family, entries in _GROUPS for entry in entries)
BY_ID = {variant.id: variant for variant in CATALOG}
PYTHON_FAMILIES = {'linear': 'econo.estimators.linear', 'series': 'econo.estimators.series',
                   'r': 'econo.estimators.r_bridge', 'pmg': 'econo.estimators.pmg'}
VOLATILITY = frozenset(v.id for v in CATALOG if v.group == 'Volatility')
SYSTEMS = frozenset(v.id for v in CATALOG if v.group == 'Multivariate')
INTEGRATED = frozenset({'arima', 'sarima', 'vecm', 'structural_vecm', 'panel_ardl_pmg'})
