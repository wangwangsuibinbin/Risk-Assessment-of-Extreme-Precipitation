from __future__ import annotations

import math
from typing import Any

import numpy as np


RETURN_PERIODS = np.array([1.1, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0])

DESIGN_RETURN_PERIODS = {
    "MV": {
        1: 10.0,
        2: 10.0,
        3: 50.0,
        4: 100.0,
    },
    "LV": {
        1: 2.0,
        2: 2.0,
        3: 10.0,
        4: 30.0,
    },
}


def equivalent_return_period_quantile_for_rpei(quantile: float) -> float:
    mapping = {0.25: 0.75, 0.5: 0.5, 0.75: 0.25}
    try:
        return mapping[float(quantile)]
    except KeyError as error:
        raise ValueError(f"Unsupported RPEI quantile: {quantile}") from error


def normalize_asset_type(asset_type: Any) -> str | None:
    if isinstance(asset_type, str):
        asset = asset_type.upper()
        return asset if asset in DESIGN_RETURN_PERIODS else None
    if float(asset_type) == 1.0:
        return "MV"
    if float(asset_type) == 2.0:
        return "LV"
    return None


def design_return_period(income_group: Any, asset_type: Any) -> float:
    asset = normalize_asset_type(asset_type)
    if asset is None:
        return math.nan
    try:
        income = int(float(income_group))
    except (TypeError, ValueError):
        return math.nan
    return DESIGN_RETURN_PERIODS[asset].get(income, math.nan)


def design_band_index(income_group: Any, asset_type: Any) -> int | None:
    design_rt = design_return_period(income_group, asset_type)
    if math.isnan(design_rt):
        return None
    matches = np.where(np.isclose(RETURN_PERIODS, design_rt))[0]
    if matches.size == 0:
        return None
    return int(matches[0])


def return_period_erosion_index(future_return_period: Any, design_return_period: Any) -> Any:
    future = np.asarray(future_return_period, dtype=float)
    design = np.asarray(design_return_period, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rpei = (design - future) / design
    rpei = np.where((design > 0) & np.isfinite(future), rpei, np.nan)
    if rpei.ndim == 0:
        return float(rpei)
    return rpei


def rpei_from_return_period_bands(new_return_periods: np.ndarray, income_group: Any, asset_type: Any) -> float:
    idx = design_band_index(income_group, asset_type)
    if idx is None:
        return math.nan
    future_rt = float(new_return_periods[idx])
    if future_rt == -1.0:
        return math.nan
    return return_period_erosion_index(future_rt, design_return_period(income_group, asset_type))


def exposed_mask(rpei: Any, threshold: float = 0.25) -> np.ndarray:
    values = np.asarray(rpei, dtype=float)
    return np.isfinite(values) & (values >= threshold)


def adaptation_indicator(future_precipitation: Any, historical_precipitation: Any) -> Any:
    future = np.asarray(future_precipitation, dtype=float)
    historical = np.asarray(historical_precipitation, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        capf = future / historical
    capf = np.where((historical > 0) & np.isfinite(future), capf, np.nan)
    if capf.ndim == 0:
        return float(capf)
    return capf


def capf_from_precipitation_bands(
    future_precipitation: np.ndarray,
    historical_precipitation: np.ndarray,
    income_group: Any,
    asset_type: Any,
) -> float:
    idx = design_band_index(income_group, asset_type)
    if idx is None:
        return math.nan
    future = float(future_precipitation[idx])
    historical = float(historical_precipitation[idx])
    if future == -1.0 or historical == -1.0:
        return math.nan
    return adaptation_indicator(future, historical)


def valid_values(values: Any, lower: float | None = None, upper: float | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    mask = np.isfinite(array) & (array != -1.0)
    if lower is not None:
        mask &= array >= lower
    if upper is not None:
        mask &= array <= upper
    return array[mask]


def summarize_valid(
    values: Any, lower: float | None = None, upper: float | None = None
) -> dict[str, float | int]:
    valid = valid_values(values, lower=lower, upper=upper)
    if valid.size == 0:
        return {
            "valid_count": 0,
            "mean": math.nan,
            "median": math.nan,
            "p10": math.nan,
            "p25": math.nan,
            "p75": math.nan,
            "p90": math.nan,
            "minimum": math.nan,
            "maximum": math.nan,
            "std": math.nan,
        }
    return {
        "valid_count": int(valid.size),
        "mean": float(np.mean(valid)),
        "median": float(np.median(valid)),
        "p10": float(np.percentile(valid, 10)),
        "p25": float(np.percentile(valid, 25)),
        "p75": float(np.percentile(valid, 75)),
        "p90": float(np.percentile(valid, 90)),
        "minimum": float(np.min(valid)),
        "maximum": float(np.max(valid)),
        "std": float(np.std(valid)),
    }
