from __future__ import annotations

import argparse
import csv
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from indicators import (
    DESIGN_RETURN_PERIODS,
    RETURN_PERIODS,
    adaptation_indicator,
    return_period_erosion_index,
)
from model_config import (
    FIT_YEARS,
    FUTURE_WINDOWS,
    MODELS,
    SCENARIOS,
    full_period_output_root,
    historical_reference_name,
    inclusive_period_label,
    parameter_raster_name,
)
from raster_utils import read_raster, write_raster_like


SHAPE_EPSILON = 1e-6
METRIC_CONFIG = {
    "rpei": {"threshold": 0.25, "comparison": "ge", "bins": np.linspace(-1.0, 1.0, 41)},
    "capf": {"threshold": 1.2, "comparison": "gt", "bins": np.linspace(0.0, 3.0, 61)},
}


def _validate_parameter_raster(parameter_raster: np.ndarray) -> np.ndarray:
    params = np.asarray(parameter_raster, dtype=float)
    if params.ndim != 3 or params.shape[0] != 7:
        raise ValueError(f"Expected a seven-band parameter raster, got shape {params.shape}")
    return params


def invalid_parameter_mask(parameter_raster: np.ndarray) -> np.ndarray:
    params = _validate_parameter_raster(parameter_raster)
    return (
        np.any(~np.isfinite(params), axis=0)
        | np.all(params == -1.0, axis=0)
        | (params[6] <= 0.0)
    )


def normalized_covariate(parameter_raster: np.ndarray, year: float) -> np.ndarray:
    params = _validate_parameter_raster(parameter_raster)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (float(year) - params[5]) / params[6]


def evaluate_return_levels(
    parameter_raster: np.ndarray,
    return_periods: np.ndarray,
    year: float,
) -> np.ndarray:
    params = _validate_parameter_raster(parameter_raster)
    c = normalized_covariate(params, year)
    invalid = invalid_parameter_mask(params)
    safe_c = np.where(invalid, 0.0, c)
    location = params[0] + params[1] * safe_c
    with np.errstate(over="ignore"):
        scale = np.exp(params[2] + params[3] * safe_c)
    shape = params[4]
    q = (1.0 - 1.0 / np.asarray(return_periods, dtype=float))[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gumbel = location[None, :, :] - scale[None, :, :] * np.log(-np.log(q))
        shaped = location[None, :, :] + (scale[None, :, :] / shape[None, :, :]) * (
            (-np.log(q)) ** (-shape[None, :, :]) - 1.0
        )
    levels = np.where(np.abs(shape)[None, :, :] < SHAPE_EPSILON, gumbel, shaped)
    levels[:, invalid] = np.nan
    return levels


def evaluate_equivalent_return_periods(
    parameter_raster: np.ndarray,
    historical_reference: np.ndarray,
    year: float,
) -> np.ndarray:
    params = _validate_parameter_raster(parameter_raster)
    historical = np.asarray(historical_reference, dtype=float)
    if historical.ndim != 3:
        raise ValueError(f"Expected a banded historical-reference raster, got shape {historical.shape}")
    c = normalized_covariate(params, year)
    invalid_parameters = invalid_parameter_mask(params)
    safe_c = np.where(invalid_parameters, 0.0, c)
    location = params[0] + params[1] * safe_c
    with np.errstate(over="ignore"):
        scale = np.exp(params[2] + params[3] * safe_c)
    shape = params[4]
    y = (historical - location[None, :, :]) / scale[None, :, :]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gumbel_cdf = np.exp(-np.exp(-y))
        support = 1.0 + shape[None, :, :] * y
        shaped_cdf = np.exp(-(support ** (-1.0 / shape[None, :, :])))
    shaped_cdf = np.where(
        support > 0.0,
        shaped_cdf,
        np.where(shape[None, :, :] > 0.0, 0.0, 1.0),
    )
    cdf = np.where(np.abs(shape)[None, :, :] < SHAPE_EPSILON, gumbel_cdf, shaped_cdf)
    with np.errstate(divide="ignore", invalid="ignore"):
        periods = 1.0 / (1.0 - cdf)
    invalid = invalid_parameters[None, :, :] | ~np.isfinite(historical) | (historical == -1.0)
    periods[invalid] = np.nan
    periods[~np.isfinite(periods)] = np.nan
    return periods


def design_return_period_grid(income: np.ndarray, asset_type: str) -> np.ndarray:
    income_array = np.asarray(income, dtype=float)
    result = np.full(income_array.shape, np.nan, dtype=float)
    for income_group, return_period in DESIGN_RETURN_PERIODS[asset_type].items():
        result[income_array == float(income_group)] = return_period
    return result


def design_band_index_grid(income: np.ndarray, asset_type: str) -> np.ndarray:
    design_periods = design_return_period_grid(income, asset_type)
    result = np.full(design_periods.shape, -1, dtype=int)
    for index, return_period in enumerate(RETURN_PERIODS):
        result[np.isclose(design_periods, return_period)] = index
    return result


def select_bands(bands: np.ndarray, indices: np.ndarray) -> np.ndarray:
    values = np.asarray(bands, dtype=float)
    band_indices = np.asarray(indices, dtype=int)
    if values.ndim != 3 or values.shape[1:] != band_indices.shape:
        raise ValueError(f"Band raster shape {values.shape} is incompatible with index grid {band_indices.shape}")
    valid = (band_indices >= 0) & (band_indices < values.shape[0])
    safe_indices = np.clip(band_indices, 0, values.shape[0] - 1)
    result = np.take_along_axis(values, safe_indices[None, :, :], axis=0)[0]
    result[~valid] = np.nan
    result[result == -1.0] = np.nan
    return result


def derive_indicator_grids_from_evaluations(
    future_precipitation: np.ndarray,
    future_return_periods: np.ndarray,
    historical_reference: np.ndarray,
    income: np.ndarray,
    asset_type: str,
    design_indices: np.ndarray | None = None,
    design_periods: np.ndarray | None = None,
    historical_selected: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    if design_indices is None:
        design_indices = design_band_index_grid(income, asset_type)
    if design_periods is None:
        design_periods = design_return_period_grid(income, asset_type)
    if historical_selected is None:
        historical_selected = select_bands(historical_reference, design_indices)
    precipitation_selected = select_bands(future_precipitation, design_indices)
    return_period_selected = select_bands(future_return_periods, design_indices)
    return {
        "capf": adaptation_indicator(precipitation_selected, historical_selected),
        "rpei": return_period_erosion_index(return_period_selected, design_periods),
    }


def derive_annual_indicator_grids(
    parameter_raster: np.ndarray,
    historical_reference: np.ndarray,
    income: np.ndarray,
    asset_type: str,
    year: float,
) -> dict[str, np.ndarray]:
    future_precipitation = evaluate_return_levels(parameter_raster, RETURN_PERIODS, year)
    future_return_periods = evaluate_equivalent_return_periods(parameter_raster, historical_reference, year)
    return derive_indicator_grids_from_evaluations(
        future_precipitation,
        future_return_periods,
        historical_reference,
        income,
        asset_type,
    )


def summarize_spatial_values(
    values: np.ndarray,
    asset_length: np.ndarray,
    threshold: float,
    comparison: str,
) -> dict[str, float | int]:
    indicator = np.asarray(values, dtype=float)
    lengths = np.asarray(asset_length, dtype=float)
    valid = np.isfinite(indicator) & np.isfinite(lengths) & (lengths > 0.0)
    valid_values = indicator[valid]
    valid_lengths = lengths[valid]
    if valid_values.size == 0:
        return {
            "spatial_p25": math.nan,
            "spatial_p50": math.nan,
            "spatial_p75": math.nan,
            "weighted_exposed_ratio": math.nan,
            "valid_grid_count": 0,
            "valid_asset_length": 0.0,
        }
    if comparison == "ge":
        exposed = valid_values >= threshold
    elif comparison == "gt":
        exposed = valid_values > threshold
    else:
        raise ValueError(f"Unsupported comparison: {comparison}")
    total_length = float(np.sum(valid_lengths))
    return {
        "spatial_p25": float(np.percentile(valid_values, 25)),
        "spatial_p50": float(np.percentile(valid_values, 50)),
        "spatial_p75": float(np.percentile(valid_values, 75)),
        "weighted_exposed_ratio": float(np.sum(valid_lengths[exposed]) / total_length) if total_length > 0 else math.nan,
        "valid_grid_count": int(valid_values.size),
        "valid_asset_length": total_length,
    }


def linear_slope_grid(years: np.ndarray, values: np.ndarray) -> np.ndarray:
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    if y.ndim != 3 or y.shape[0] != x.size:
        raise ValueError(f"Expected values shaped (year, row, column), got {y.shape}")
    x_grid = x[:, None, None]
    valid = np.isfinite(y)
    count = np.sum(valid, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_x = np.sum(np.where(valid, x_grid, 0.0), axis=0) / count
        mean_y = np.sum(np.where(valid, y, 0.0), axis=0) / count
        numerator = np.sum(np.where(valid, (x_grid - mean_x) * (y - mean_y), 0.0), axis=0)
        denominator = np.sum(np.where(valid, (x_grid - mean_x) ** 2, 0.0), axis=0)
        slope = numerator / denominator
    slope[(count < 2) | (denominator <= 0.0)] = np.nan
    return slope


def histogram_fractions(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    valid = np.asarray(values, dtype=float)
    valid = valid[np.isfinite(valid)]
    if valid.size == 0:
        return np.full(len(bins) - 1, np.nan)
    counts, _ = np.histogram(valid, bins=np.asarray(bins, dtype=float))
    return counts.astype(float) / valid.size


def aggregate_model_grids(grids: list[np.ndarray]) -> np.ndarray:
    if not grids:
        raise ValueError("At least one model grid is required")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(np.stack(grids, axis=0), axis=0)


def _write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({field for row in rows for field in row})
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _window_for_year(year: int) -> tuple[int, int] | None:
    for window in FUTURE_WINDOWS:
        if window[0] <= year < window[1]:
            return window
    return None


def generate_plot_data(
    root: Path,
    input_root: Path,
    output_dir: Path,
    ref_tif: Path,
    supplementary: bool = False,
) -> None:
    income = read_raster(input_root / "data" / "income_group.tif")[:600, :]
    asset_lengths = {asset: read_raster(input_root / f"{asset}.tif") for asset in ("MV", "LV")}
    asset_context = {
        asset: {
            "length": asset_length,
            "valid": np.isfinite(asset_length) & (asset_length > 0.0),
            "design_indices": design_band_index_grid(income, asset),
            "design_periods": design_return_period_grid(income, asset),
        }
        for asset, asset_length in asset_lengths.items()
    }
    summary_rows: list[dict[str, Any]] = []
    heatmap_rows: list[dict[str, Any]] = []

    for scenario in SCENARIOS:
        model_data = {}
        for model in MODELS:
            model_dir = root / "results_for_gev" / "by_model" / model
            historical_reference = read_raster(model_dir / historical_reference_name(scenario, model))
            model_data[model] = {
                "parameters": read_raster(model_dir / parameter_raster_name(scenario, model)),
                "historical_reference": historical_reference,
                "historical_selected": {
                    asset: select_bands(historical_reference, context["design_indices"])
                    for asset, context in asset_context.items()
                },
            }
        slope_buffers: dict[tuple[str, str, tuple[int, int]], list[np.ndarray]] = {}
        slope_years: dict[tuple[str, str, tuple[int, int]], list[float]] = {}
        for year in range(FIT_YEARS[0], FIT_YEARS[1]):
            by_asset_metric = {
                asset: {"rpei": [], "capf": []}
                for asset in asset_context
            }
            for values in model_data.values():
                future_precipitation = evaluate_return_levels(values["parameters"], RETURN_PERIODS, float(year))
                future_return_periods = evaluate_equivalent_return_periods(
                    values["parameters"],
                    values["historical_reference"],
                    float(year),
                )
                for asset_type, context in asset_context.items():
                    annual = derive_indicator_grids_from_evaluations(
                        future_precipitation,
                        future_return_periods,
                        values["historical_reference"],
                        income,
                        asset_type,
                        design_indices=context["design_indices"],
                        design_periods=context["design_periods"],
                        historical_selected=values["historical_selected"][asset_type],
                    )
                    for metric in by_asset_metric[asset_type]:
                        by_asset_metric[asset_type][metric].append(annual[metric])
            window = _window_for_year(year)
            for asset_type, by_metric in by_asset_metric.items():
                context = asset_context[asset_type]
                asset_length = context["length"]
                for metric, grids in by_metric.items():
                    ensemble = aggregate_model_grids(grids)
                    ensemble = np.where(context["valid"], ensemble, np.nan)
                    config = METRIC_CONFIG[metric]
                    summary_rows.append(
                        {
                            "metric": metric,
                            "asset_type": asset_type,
                            "scenario": scenario,
                            "year": year,
                            **summarize_spatial_values(
                                ensemble,
                                asset_length,
                                threshold=float(config["threshold"]),
                                comparison=str(config["comparison"]),
                            ),
                        }
                    )
                    if supplementary:
                        bins = np.asarray(config["bins"], dtype=float)
                        for index, fraction in enumerate(histogram_fractions(ensemble, bins)):
                            heatmap_rows.append(
                                {
                                    "metric": metric,
                                    "asset_type": asset_type,
                                    "scenario": scenario,
                                    "year": year,
                                    "bin_lower": float(bins[index]),
                                    "bin_upper": float(bins[index + 1]),
                                    "grid_fraction": float(fraction),
                                }
                            )
                    if window is not None:
                        key = (asset_type, metric, window)
                        slope_buffers.setdefault(key, []).append(ensemble)
                        slope_years.setdefault(key, []).append(float(year))
            if window is not None and year == window[1] - 1:
                for asset_type in asset_context:
                    for metric in METRIC_CONFIG:
                        key = (asset_type, metric, window)
                        slope = linear_slope_grid(
                            np.asarray(slope_years.pop(key)),
                            np.stack(slope_buffers.pop(key), axis=0),
                        )
                        slope_path = (
                            root
                            / "results_for_slopes"
                            / metric
                            / f"{asset_type}_under_{scenario}_{inclusive_period_label(*window)}_slope.tif"
                        )
                        write_raster_like(slope, ref_tif, slope_path)

    _write_csv(summary_rows, output_dir / "annual_spatial_summary.csv")
    if supplementary:
        _write_csv(heatmap_rows, output_dir / "annual_distribution_heatmap.csv")


def main() -> None:
    script_root = Path(__file__).resolve().parent
    default_root = full_period_output_root(script_root)
    parser = argparse.ArgumentParser(description="Generate annual plotting data from persisted full-period GEV parameters.")
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--input-root", type=Path, default=script_root)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ref-tif", type=Path, default=script_root / "data" / "ref.tif")
    parser.add_argument("--supplementary", action="store_true")
    args = parser.parse_args()
    generate_plot_data(
        args.root,
        args.input_root,
        args.output_dir or args.root / "plot_data",
        args.ref_tif,
        supplementary=args.supplementary,
    )


if __name__ == "__main__":
    main()
