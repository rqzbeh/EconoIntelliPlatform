"""Normalized Statistical Fit seam; raw engine objects never leave the worker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


class FitFailure(ValueError):
    """An expected refusal or engine failure with a public, data-free message."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class FitRefusal(FitFailure):
    """The supplied sample or declaration cannot support this variant."""


class AdapterUnavailable(FitFailure):
    """The requested adapter/runtime is not available; not a data finding."""


class FitExecutionError(FitFailure):
    """Eligible estimation could not be completed."""


@dataclass(slots=True)
class FitResult:
    """A finite fit summary plus optional private diagnostic inputs.

    `sample_id` is the input sample ID. `row_ids` identifies the actual
    fitted observations. The pipeline assigns the exact fitted sample ID
    when rows or representation differ. Arrays are aligned to `row_ids`.
    `summary()` excludes raw engine objects, residuals, and designs.
    """

    variant_id: str
    engine: str
    sample_id: str
    row_ids: tuple[str, ...]
    coefficients: dict[str, float] = field(default_factory=dict)
    # Unavailable uncertainty is null, never a fabricated zero standard error.
    standard_errors: dict[str, float | None] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    convergence: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    residuals: np.ndarray | None = None
    standardized_residuals: np.ndarray | None = None
    design: np.ndarray | None = None
    covariance: np.ndarray | None = None
    native: Any = None
    design_names: tuple[str, ...] = ()
    fit_id: str | None = None
    fitted_sample_id: str | None = None

    @property
    def nobs(self) -> int:
        return len(self.row_ids)

    def summary(self) -> dict[str, Any]:
        """Return public data only; callers still validate finite JSON values."""
        return {
            "fit_id": self.fit_id,
            "model_variant_id": self.variant_id,
            "effective_sample_id": self.fitted_sample_id or self.sample_id,
            "engine": self.engine,
            "nobs": self.nobs,
            "coefficients": dict(self.coefficients),
            "standard_errors": dict(self.standard_errors),
            "metrics": dict(self.metrics),
            "convergence": dict(self.convergence),
            "warnings": list(self.warnings),
        }
