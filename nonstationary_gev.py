from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


INVALID_FILL_VALUE = -1.0
SUMMARY_QUANTILES = np.array([0.25, 0.5, 0.75], dtype=float)
PERCENTILES = SUMMARY_QUANTILES * 100.0
_SHAPE_EPSILON = 1e-6
_BOUNDARY_TOLERANCE = 1e-4
_PARAMETER_NAMES = (
    "loc_intercept",
    "loc_slope",
    "log_scale_intercept",
    "log_scale_slope",
    "shape",
)
_PARAMETER_BOUNDS = (
    (None, None),
    (None, None),
    (np.log(1e-6), None),
    (-2.0, 2.0),
    (-0.5, 0.5),
)


@dataclass(frozen=True)
class WindowChangeSummary:
    future_return_levels: np.ndarray
    future_equivalent_return_periods: np.ndarray


@dataclass(frozen=True)
class NonstationaryGEVDiagnostic:
    status: str
    sample_size: int
    covariate_std: float | None = None
    objective: float | None = None
    boundary_hits: tuple[str, ...] = ()
    fit: "NonstationaryGEVFit | None" = None

    @property
    def success(self) -> bool:
        return self.status == "success" and self.fit is not None


@dataclass(frozen=True)
class NonstationaryGEVFit:
    loc_intercept: float
    loc_slope: float
    log_scale_intercept: float
    log_scale_slope: float
    shape: float
    covariate_mean: float
    covariate_std: float

    def parameter_vector(self) -> np.ndarray:
        return np.array(
            [
                self.loc_intercept,
                self.loc_slope,
                self.log_scale_intercept,
                self.log_scale_slope,
                self.shape,
                self.covariate_mean,
                self.covariate_std,
            ],
            dtype=float,
        )

    @classmethod
    def from_parameter_vector(cls, values: Any) -> "NonstationaryGEVFit":
        params = np.asarray(values, dtype=float)
        if params.shape != (7,):
            raise ValueError(f"Expected seven fitted parameters, got {params.shape}")
        return cls(*[float(value) for value in params])

    def normalized_covariate(self, covariate: Any) -> np.ndarray:
        return (np.asarray(covariate, dtype=float) - self.covariate_mean) / self.covariate_std

    def location(self, covariate: Any) -> np.ndarray:
        c = self.normalized_covariate(covariate)
        return self.loc_intercept + self.loc_slope * c

    def scale(self, covariate: Any) -> np.ndarray:
        c = self.normalized_covariate(covariate)
        return np.exp(self.log_scale_intercept + self.log_scale_slope * c)

    def cdf(self, value: Any, covariate: Any) -> Any:
        x = np.asarray(value, dtype=float)
        loc = self.location(covariate)
        scale = self.scale(covariate)
        y = (x - loc) / scale

        if abs(self.shape) < _SHAPE_EPSILON:
            result = np.exp(-np.exp(-y))
        else:
            t = 1.0 + self.shape * y
            result = np.full(np.broadcast_shapes(np.shape(t), np.shape(y)), np.nan, dtype=float)
            valid = t > 0.0
            result[valid] = np.exp(-(t[valid] ** (-1.0 / self.shape)))
            result[~valid] = 0.0 if self.shape > 0.0 else 1.0

        if np.ndim(result) == 0:
            return float(result)
        return result

    def return_level(self, return_period: Any, covariate: Any) -> Any:
        period = np.asarray(return_period, dtype=float)
        q = 1.0 - 1.0 / period
        loc = self.location(covariate)
        scale = self.scale(covariate)

        if abs(self.shape) < _SHAPE_EPSILON:
            result = loc - scale * np.log(-np.log(q))
        else:
            result = loc + (scale / self.shape) * ((-np.log(q)) ** (-self.shape) - 1.0)

        if np.ndim(result) == 0:
            return float(result)
        return np.asarray(result, dtype=float)

    def equivalent_return_period(self, historical_return_level: Any, covariate: Any) -> Any:
        probability = 1.0 - np.asarray(self.cdf(historical_return_level, covariate), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = 1.0 / probability
        result = np.where(probability > 0.0, result, np.inf)
        if np.ndim(result) == 0:
            return float(result)
        return result


def summarize_return_level_quantiles(
    fit: NonstationaryGEVFit,
    return_periods: np.ndarray,
    years: np.ndarray,
) -> np.ndarray:
    annual = np.stack(
        [
            np.asarray(fit.return_level(return_periods, year), dtype=float)
            for year in np.asarray(years, dtype=float)
        ],
        axis=0,
    )
    with np.errstate(invalid="ignore"):
        return np.nanpercentile(annual, PERCENTILES, axis=0)


def summarize_window_change(
    fit: NonstationaryGEVFit,
    return_periods: np.ndarray,
    historical_return_levels: np.ndarray,
    window_covariates: np.ndarray,
) -> WindowChangeSummary:
    annual_return_levels = []
    annual_equivalent_periods = []
    for covariate in np.asarray(window_covariates, dtype=float):
        annual_return_levels.append(np.asarray(fit.return_level(return_periods, covariate), dtype=float))
        annual_equivalent_periods.append(
            np.asarray(fit.equivalent_return_period(historical_return_levels, covariate), dtype=float)
        )

    with np.errstate(invalid="ignore"):
        return WindowChangeSummary(
            future_return_levels=np.nanpercentile(np.stack(annual_return_levels, axis=0), PERCENTILES, axis=0),
            future_equivalent_return_periods=np.nanpercentile(
                np.stack(annual_equivalent_periods, axis=0),
                PERCENTILES,
                axis=0,
            ),
        )


def fit_nonstationary_gev(sample: Any, covariate: Any) -> NonstationaryGEVFit | None:
    return diagnose_nonstationary_gev(sample, covariate).fit


def diagnose_nonstationary_gev(sample: Any, covariate: Any) -> NonstationaryGEVDiagnostic:
    values = np.asarray(sample, dtype=float)
    raw_covariate = np.asarray(covariate, dtype=float)
    if values.shape != raw_covariate.shape:
        raise ValueError("sample and covariate must have the same shape")
    sample_size = int(values.size)
    if values.size < 20:
        return NonstationaryGEVDiagnostic(status="too_few_values", sample_size=sample_size)
    if values.max() >= 1e10 or not np.isfinite(values).all():
        return NonstationaryGEVDiagnostic(status="invalid_sample", sample_size=sample_size)
    if not np.isfinite(raw_covariate).all():
        return NonstationaryGEVDiagnostic(status="invalid_covariate", sample_size=sample_size)

    covariate_mean = float(np.mean(raw_covariate))
    covariate_std = float(np.std(raw_covariate))
    if covariate_std <= 0.0:
        return NonstationaryGEVDiagnostic(
            status="constant_covariate",
            sample_size=sample_size,
            covariate_std=covariate_std,
        )
    normalized_covariate = (raw_covariate - covariate_mean) / covariate_std

    try:
        from scipy.optimize import minimize
    except ImportError:
        return NonstationaryGEVDiagnostic(
            status="missing_scipy",
            sample_size=sample_size,
            covariate_std=covariate_std,
        )

    initial_scale = max(float(np.std(values)), 1e-3)
    initial = np.array([float(np.mean(values)), 0.0, np.log(initial_scale), 0.0, 0.0])
    result = minimize(
        _negative_log_likelihood,
        initial,
        args=(values, normalized_covariate),
        method="L-BFGS-B",
        bounds=_PARAMETER_BOUNDS,
    )
    objective = float(result.fun) if np.isfinite(result.fun) else None
    if not result.success:
        return NonstationaryGEVDiagnostic(
            status="optimization_failed",
            sample_size=sample_size,
            covariate_std=covariate_std,
            objective=objective,
        )
    if not np.isfinite(result.fun):
        return NonstationaryGEVDiagnostic(
            status="nonfinite_objective",
            sample_size=sample_size,
            covariate_std=covariate_std,
        )

    loc_intercept, loc_slope, log_scale_intercept, log_scale_slope, shape = result.x
    fit = NonstationaryGEVFit(
        loc_intercept=float(loc_intercept),
        loc_slope=float(loc_slope),
        log_scale_intercept=float(log_scale_intercept),
        log_scale_slope=float(log_scale_slope),
        shape=float(shape),
        covariate_mean=covariate_mean,
        covariate_std=covariate_std,
    )
    return NonstationaryGEVDiagnostic(
        status="success",
        sample_size=sample_size,
        covariate_std=covariate_std,
        objective=objective,
        boundary_hits=_parameter_boundary_hits(result.x, _PARAMETER_BOUNDS),
        fit=fit,
    )


def _parameter_boundary_hits(
    params: np.ndarray,
    bounds: tuple[tuple[float | None, float | None], ...],
    tolerance: float = _BOUNDARY_TOLERANCE,
) -> tuple[str, ...]:
    hits = []
    for name, value, (lower, upper) in zip(_PARAMETER_NAMES, params, bounds):
        if lower is not None and abs(float(value) - lower) <= tolerance:
            hits.append(f"{name}_lower")
        if upper is not None and abs(float(value) - upper) <= tolerance:
            hits.append(f"{name}_upper")
    return tuple(hits)


def _negative_log_likelihood(params: np.ndarray, values: np.ndarray, covariate: np.ndarray) -> float:
    loc_intercept, loc_slope, log_scale_intercept, log_scale_slope, shape = params
    location = loc_intercept + loc_slope * covariate
    scale = np.exp(log_scale_intercept + log_scale_slope * covariate)
    log_pdf = _gev_logpdf(values, location, scale, shape)
    if not np.isfinite(log_pdf).all():
        return 1e100
    return float(-np.sum(log_pdf))


def _gev_logpdf(values: np.ndarray, location: np.ndarray, scale: np.ndarray, shape: float) -> np.ndarray:
    if np.any(scale <= 0.0):
        return np.full(values.shape, np.nan)

    y = (values - location) / scale
    if abs(shape) < _SHAPE_EPSILON:
        with np.errstate(over="ignore"):
            return -np.log(scale) - y - np.exp(-y)

    t = 1.0 + shape * y
    if np.any(t <= 0.0):
        return np.full(values.shape, np.nan)
    return -np.log(scale) - (1.0 / shape + 1.0) * np.log(t) - t ** (-1.0 / shape)
