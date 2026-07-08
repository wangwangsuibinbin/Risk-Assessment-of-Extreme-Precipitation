from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from scipy import stats

from local_deps import add_project_deps

add_project_deps()

from indicators import RETURN_PERIODS
from model_config import (
    FIT_YEARS,
    FUTURE_WINDOWS,
    HISTORICAL_REFERENCE_YEARS,
    HISTORICAL_SOURCE_YEARS,
    HISTORICAL_YEARS,
    MODELS,
    QUANTILES,
    SCENARIOS,
    SCENARIO_SOURCE_YEARS,
    SCENARIO_YEARS,
    full_period_output_root,
    gev_model_output_dir,
    historical_reference_name,
    parameter_raster_name,
    period_label,
    precipitation_result_name,
    return_period_result_name,
    rx1d_model_dir,
)
from nonstationary_gev import diagnose_nonstationary_gev, summarize_return_level_quantiles, summarize_window_change
from progress import iter_progress
from raster_utils import read_raster, write_raster_like


YEAR_RE = re.compile(r"(?P<year>\d{4})(?=\.tif$)")


@dataclass(frozen=True)
class NonstationaryPointResult:
    values: np.ndarray
    status: str
    boundary_hits: tuple[str, ...] = ()


NONSTATIONARY_STATUSES = (
    "success",
    "invalid_sample",
    "invalid_historical_return_levels",
    "too_few_values",
    "invalid_covariate",
    "constant_covariate",
    "missing_scipy",
    "optimization_failed",
    "nonfinite_objective",
    "fit_missing",
    "nonfinite_output",
)
NONSTATIONARY_BOUNDARY_HITS = (
    "log_scale_intercept_lower",
    "log_scale_slope_lower",
    "log_scale_slope_upper",
    "shape_lower",
    "shape_upper",
)


def parse_year(path: Path) -> int:
    match = YEAR_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot parse year from filename: {path.name}")
    return int(match.group("year"))


def list_year_files(
    folder: Path,
    start_year: int,
    end_year: int,
    require_complete: bool = False,
) -> list[Path]:
    files_by_year = {}
    for path in folder.glob("*.tif"):
        year = parse_year(path)
        if start_year <= year < end_year:
            if year in files_by_year:
                raise ValueError(f"Duplicate Rx1d raster for {year} in {folder}")
            files_by_year[year] = path
    if not files_by_year:
        raise FileNotFoundError(f"No tif files found in {folder} for years [{start_year}, {end_year})")
    if require_complete:
        missing = sorted(set(range(start_year, end_year)) - set(files_by_year))
        if missing:
            raise FileNotFoundError(f"Missing years in {folder}: {missing}")
    return [files_by_year[year] for year in sorted(files_by_year)]


def read_model_rx1d(
    data_root: Path,
    model: str,
    scenario: str,
    start_year: int,
    end_year: int,
    sort_values: bool = True,
    require_complete: bool = False,
) -> np.ndarray:
    folder = rx1d_model_dir(data_root, model) / scenario
    files = list_year_files(folder, start_year, end_year, require_complete=require_complete)
    arrays = [read_raster(path) for path in files]
    data = np.asarray(arrays, dtype=float)
    if sort_values:
        return np.sort(data, axis=0)
    return data


def read_continuous_scenario_rx1d(
    data_root: Path,
    model: str,
    scenario: str,
) -> tuple[np.ndarray, np.ndarray]:
    historical = read_model_rx1d(
        data_root,
        model,
        "historical",
        *HISTORICAL_SOURCE_YEARS,
        sort_values=False,
        require_complete=True,
    )
    scenario_values = read_model_rx1d(
        data_root,
        model,
        scenario,
        *SCENARIO_SOURCE_YEARS,
        sort_values=False,
        require_complete=True,
    )
    years = np.arange(FIT_YEARS[0], FIT_YEARS[1], dtype=float)
    values = np.concatenate((historical, scenario_values), axis=0)
    if values.shape[0] != years.size:
        raise ValueError(f"Expected {years.size} annual values for {model} {scenario}, got {values.shape[0]}")
    return years, values


def _lmoments_gev():
    try:
        from lmoments3 import distr
    except ImportError:
        import distr

    return distr.gev


def fit_gev_at_point(point_data: np.ndarray) -> np.ndarray:
    point_data = np.asarray(point_data, dtype=float)
    if point_data.max() >= 1e10 or not np.isfinite(point_data).all():
        return np.full(len(RETURN_PERIODS), -1.0)

    ranseq = np.arange(10e-9, (3 * 10e-8 + 10e-9), 10e-9)
    try:
        gev = _lmoments_gev()
        gevfit = gev.lmom_fit(point_data + ranseq)
        fitted_gev = gev(**gevfit)
        _, p_value = stats.kstest(point_data, fitted_gev.cdf)
        if p_value > 0.05:
            return fitted_gev.ppf(1.0 - 1.0 / RETURN_PERIODS)
    except Exception:
        pass
    try:
        shape, loc, scale = stats.genextreme.fit(point_data + ranseq)
        _, p_value = stats.kstest(point_data, stats.genextreme.cdf, args=(shape, loc, scale))
        if p_value > 0.05 and scale > 0.0:
            return stats.genextreme.ppf(1.0 - 1.0 / RETURN_PERIODS, shape, loc, scale)
    except Exception:
        pass
    return np.full(len(RETURN_PERIODS), -1.0)


def fit_future_against_historical_point(point_data: np.ndarray) -> np.ndarray:
    future_sample = np.asarray(point_data[:30], dtype=float)
    historical_return_levels = np.asarray(point_data[-len(RETURN_PERIODS) :], dtype=float)
    if point_data.max() >= 1e10 or not np.isfinite(point_data).all():
        return np.full(len(RETURN_PERIODS) * 2, -1.0)

    ranseq = np.arange(10e-9, (3 * 10e-8 + 10e-9), 10e-9)
    gev = _lmoments_gev()
    try:
        gevfit = gev.lmom_fit(future_sample + ranseq)
        fitted_gev = gev(**gevfit)
        _, p_value = stats.kstest(future_sample, fitted_gev.cdf)
        if p_value > 0.05:
            future_return_levels = fitted_gev.ppf(1.0 - 1.0 / RETURN_PERIODS)
            future_return_periods = 1.0 / (1.0 - fitted_gev.cdf(historical_return_levels))
            future_return_periods[np.isinf(future_return_periods)] = 1.0
            return np.concatenate((future_return_levels, future_return_periods))
    except Exception:
        pass
    return np.full(len(RETURN_PERIODS) * 2, -1.0)


def apply_pointwise(data: np.ndarray, function, output_bands: int) -> np.ndarray:
    result = np.empty((output_bands, data.shape[1], data.shape[2]), dtype=float)
    for i in iter_progress(range(data.shape[1])):
        for j in range(data.shape[2]):
            result[:, i, j] = function(data[:, i, j])
    return result


def apply_pointwise_with_diagnostics(
    data: np.ndarray,
    function,
    output_bands: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    status_counts: Counter[str] = Counter()
    boundary_hit_counts: Counter[str] = Counter()

    def capture_diagnostics(point_data: np.ndarray) -> np.ndarray:
        point_result = function(point_data)
        status_counts[point_result.status] += 1
        boundary_hit_counts.update(point_result.boundary_hits)
        return point_result.values

    result = apply_pointwise(data, capture_diagnostics, output_bands)
    total_cell_count = int(data.shape[1] * data.shape[2])
    return result, summarize_nonstationary_diagnostics(total_cell_count, status_counts, boundary_hit_counts)


def summarize_nonstationary_diagnostics(
    total_cell_count: int,
    status_counts: Counter[str],
    boundary_hit_counts: Counter[str],
) -> dict[str, float | int]:
    valid_cell_count = int(status_counts.get("success", 0))
    summary: dict[str, float | int] = {
        "candidate_cell_count": int(total_cell_count),
        "valid_cell_count": valid_cell_count,
        "valid_cell_fraction": valid_cell_count / total_cell_count if total_cell_count else 0.0,
    }
    for status in NONSTATIONARY_STATUSES:
        summary[f"status_{status}_count"] = int(status_counts.get(status, 0))
    for status, count in sorted(status_counts.items()):
        summary.setdefault(f"status_{status}_count", int(count))
    for boundary_hit in NONSTATIONARY_BOUNDARY_HITS:
        summary[f"boundary_{boundary_hit}_count"] = int(boundary_hit_counts.get(boundary_hit, 0))
    for boundary_hit, count in sorted(boundary_hit_counts.items()):
        summary.setdefault(f"boundary_{boundary_hit}_count", int(count))
    return summary


def nonstationary_diagnostic_summary_path(output_dir: Path, model: str, scenario: str) -> Path:
    return output_dir / "diagnostics" / f"nonstationary_gev_{model}_{scenario}.csv"


def write_nonstationary_diagnostic_summary(
    output_dir: Path,
    model: str,
    scenario: str,
    diagnostic_summary: dict[str, float | int],
) -> None:
    row = {"model": model, "scenario": scenario, **diagnostic_summary}
    fixed_fields = ["model", "scenario", "candidate_cell_count", "valid_cell_count", "valid_cell_fraction"]
    extra_fields = sorted(field for field in row if field not in fixed_fields)
    output_path = nonstationary_diagnostic_summary_path(output_dir, model, scenario)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fixed_fields + extra_fields)
        writer.writeheader()
        writer.writerow(row)


def write_raster(array: np.ndarray, ref_tif: Path, output_path: Path) -> None:
    write_raster_like(array, ref_tif, output_path)


def scenario_outputs_exist(
    output_dir: Path,
    model: str,
    scenario: str,
    ranges: tuple[tuple[int, int], ...],
) -> bool:
    for start_year, end_year in ranges:
        period = period_label(start_year, end_year)
        if not (output_dir / f"{scenario}pre{period}_{model}.tif").exists():
            return False
        if not (output_dir / f"newRT_under_{scenario}_{period}_{model}.tif").exists():
            return False
    return True


def scenario_year_bounds(scenario_years: dict[str, tuple[tuple[int, int], ...]], scenario: str) -> tuple[int, int]:
    ranges = scenario_years[scenario]
    return min(start_year for start_year, _ in ranges), max(end_year for _, end_year in ranges)


def scenario_year_arrays(ranges: tuple[tuple[int, int], ...]) -> tuple[np.ndarray, list[np.ndarray]]:
    window_years = [np.arange(start_year, end_year, dtype=float) for start_year, end_year in ranges]
    return np.concatenate(window_years), window_years


def full_period_output_layout(
    return_period_count: int,
    windows: tuple[tuple[int, int], ...] = FUTURE_WINDOWS,
    quantiles: tuple[float, ...] = QUANTILES,
) -> dict:
    offset = 0
    layout = {"parameters": slice(offset, offset + 7)}
    offset += 7
    layout["historical_reference"] = slice(offset, offset + return_period_count)
    offset += return_period_count
    for window in windows:
        for quantile in quantiles:
            layout[("precipitation", window, quantile)] = slice(offset, offset + return_period_count)
            offset += return_period_count
            layout[("return_period", window, quantile)] = slice(offset, offset + return_period_count)
            offset += return_period_count
    layout["band_count"] = offset
    return layout


def full_period_outputs_exist(
    output_dir: Path,
    model: str,
    scenario: str,
    windows: tuple[tuple[int, int], ...] = FUTURE_WINDOWS,
    quantiles: tuple[float, ...] = QUANTILES,
) -> bool:
    required = [
        output_dir / parameter_raster_name(scenario, model),
        output_dir / historical_reference_name(scenario, model),
    ]
    for window in windows:
        for quantile in quantiles:
            required.append(output_dir / precipitation_result_name(scenario, window, quantile, model))
            required.append(output_dir / return_period_result_name(scenario, window, quantile, model))
    return all(path.exists() for path in required)


def fit_full_period_scenario_point_with_diagnostic(
    point_data: np.ndarray,
    covariates: np.ndarray,
    historical_years: np.ndarray,
    window_covariates: list[np.ndarray],
    windows: tuple[tuple[int, int], ...] = FUTURE_WINDOWS,
    quantiles: tuple[float, ...] = QUANTILES,
) -> NonstationaryPointResult:
    layout = full_period_output_layout(len(RETURN_PERIODS), windows=windows, quantiles=quantiles)
    invalid = np.full(layout["band_count"], -1.0)
    diagnostic = diagnose_nonstationary_gev(point_data, covariates)
    if not diagnostic.success or diagnostic.fit is None:
        return NonstationaryPointResult(invalid, diagnostic.status, diagnostic.boundary_hits)

    fit = diagnostic.fit
    output = np.full(layout["band_count"], -1.0)
    output[layout["parameters"]] = fit.parameter_vector()
    historical_quantiles = summarize_return_level_quantiles(fit, RETURN_PERIODS, historical_years)
    historical_reference = historical_quantiles[1]
    output[layout["historical_reference"]] = historical_reference
    for window, years in zip(windows, window_covariates):
        summary = summarize_window_change(fit, RETURN_PERIODS, historical_reference, years)
        for index, quantile in enumerate(quantiles):
            output[layout[("precipitation", window, quantile)]] = summary.future_return_levels[index]
            output[layout[("return_period", window, quantile)]] = summary.future_equivalent_return_periods[index]
    if not np.isfinite(output).all():
        output[~np.isfinite(output)] = -1.0
        return NonstationaryPointResult(output, "nonfinite_output", diagnostic.boundary_hits)
    return NonstationaryPointResult(output, "success", diagnostic.boundary_hits)


def _fit_full_period_row(
    row_data: np.ndarray,
    covariates: np.ndarray,
    historical_years: np.ndarray,
    window_covariates: list[np.ndarray],
    windows: tuple[tuple[int, int], ...],
    quantiles: tuple[float, ...],
) -> tuple[np.ndarray, Counter[str], Counter[str]]:
    layout = full_period_output_layout(len(RETURN_PERIODS), windows=windows, quantiles=quantiles)
    values = np.empty((layout["band_count"], row_data.shape[1]), dtype=float)
    status_counts: Counter[str] = Counter()
    boundary_hit_counts: Counter[str] = Counter()
    for column in range(row_data.shape[1]):
        point_result = fit_full_period_scenario_point_with_diagnostic(
            row_data[:, column],
            covariates,
            historical_years,
            window_covariates,
            windows=windows,
            quantiles=quantiles,
        )
        values[:, column] = point_result.values
        status_counts[point_result.status] += 1
        boundary_hit_counts.update(point_result.boundary_hits)
    return values, status_counts, boundary_hit_counts


def apply_full_period_pointwise_with_diagnostics(
    data: np.ndarray,
    covariates: np.ndarray,
    historical_years: np.ndarray,
    window_covariates: list[np.ndarray],
    windows: tuple[tuple[int, int], ...] = FUTURE_WINDOWS,
    quantiles: tuple[float, ...] = QUANTILES,
    workers: int = 1,
) -> tuple[np.ndarray, dict[str, float | int]]:
    if workers < 1:
        raise ValueError("workers must be at least one")
    layout = full_period_output_layout(len(RETURN_PERIODS), windows=windows, quantiles=quantiles)
    result = np.empty((layout["band_count"], data.shape[1], data.shape[2]), dtype=float)
    status_counts: Counter[str] = Counter()
    boundary_hit_counts: Counter[str] = Counter()
    fit_row = partial(
        _fit_full_period_row,
        covariates=covariates,
        historical_years=historical_years,
        window_covariates=window_covariates,
        windows=windows,
        quantiles=quantiles,
    )
    rows = (data[:, row, :] for row in range(data.shape[1]))
    if workers == 1:
        row_results = map(fit_row, rows)
        for row, (values, row_statuses, row_boundaries) in enumerate(iter_progress(row_results)):
            result[:, row, :] = values
            status_counts.update(row_statuses)
            boundary_hit_counts.update(row_boundaries)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            row_results = executor.map(fit_row, rows, chunksize=1)
            for row, (values, row_statuses, row_boundaries) in enumerate(iter_progress(row_results)):
                result[:, row, :] = values
                status_counts.update(row_statuses)
                boundary_hit_counts.update(row_boundaries)
    total_cell_count = int(data.shape[1] * data.shape[2])
    return result, summarize_nonstationary_diagnostics(total_cell_count, status_counts, boundary_hit_counts)


def fit_nonstationary_scenario_against_historical_point(
    point_data: np.ndarray,
    covariates: np.ndarray,
    window_covariates: list[np.ndarray],
) -> np.ndarray:
    return fit_nonstationary_scenario_against_historical_point_with_diagnostic(
        point_data,
        covariates,
        window_covariates,
    ).values


def fit_nonstationary_scenario_against_historical_point_with_diagnostic(
    point_data: np.ndarray,
    covariates: np.ndarray,
    window_covariates: list[np.ndarray],
) -> NonstationaryPointResult:
    historical_return_levels = np.asarray(point_data[-len(RETURN_PERIODS) :], dtype=float)
    sample = np.asarray(point_data[: len(covariates)], dtype=float)
    output_bands = len(window_covariates) * len(RETURN_PERIODS) * 2
    invalid = np.full(output_bands, -1.0)
    if sample.max() >= 1e10 or historical_return_levels.max() >= 1e10:
        return NonstationaryPointResult(invalid, "invalid_sample")
    if not np.isfinite(sample).all() or not np.isfinite(historical_return_levels).all():
        return NonstationaryPointResult(invalid, "invalid_sample")
    if np.any(historical_return_levels == -1.0):
        return NonstationaryPointResult(invalid, "invalid_historical_return_levels")

    diagnostic = diagnose_nonstationary_gev(sample, covariates)
    if not diagnostic.success:
        return NonstationaryPointResult(invalid, diagnostic.status, diagnostic.boundary_hits)
    fit = diagnostic.fit
    if fit is None:
        return NonstationaryPointResult(invalid, "fit_missing")

    output = []
    for window in window_covariates:
        summary = summarize_window_change(fit, RETURN_PERIODS, historical_return_levels, window)
        output.extend(summary.future_return_levels)
        output.extend(summary.future_equivalent_return_periods)
    result = np.asarray(output, dtype=float)
    if not np.isfinite(result).all():
        result[~np.isfinite(result)] = -1.0
        return NonstationaryPointResult(result, "nonfinite_output", diagnostic.boundary_hits)
    return NonstationaryPointResult(result, "success", diagnostic.boundary_hits)


def fit_stationary_model(
    data_root: Path,
    output_root: Path,
    ref_tif: Path,
    model: str,
    scenarios: tuple[str, ...] | None = None,
) -> None:
    output_dir = gev_model_output_dir(output_root, model)

    historical_path = output_dir / f"historical_{model}.tif"
    if historical_path.exists():
        historical_return_levels = read_raster(historical_path)
    else:
        historical = read_model_rx1d(data_root, model, "historical", *HISTORICAL_YEARS)
        historical_return_levels = apply_pointwise(historical, fit_gev_at_point, len(RETURN_PERIODS))
        write_raster(historical_return_levels, ref_tif, historical_path)

    for scenario, ranges in SCENARIO_YEARS.items():
        if scenarios is not None and scenario not in scenarios:
            continue
        if scenario_outputs_exist(output_dir, model, scenario, ranges):
            continue
        for start_year, end_year in ranges:
            period = period_label(start_year, end_year)
            future = read_model_rx1d(data_root, model, scenario, start_year, end_year)
            inputs = np.concatenate((future, historical_return_levels), axis=0)
            fitted = apply_pointwise(inputs, fit_future_against_historical_point, len(RETURN_PERIODS) * 2)

            future_precipitation = fitted[: len(RETURN_PERIODS)]
            future_return_period = fitted[len(RETURN_PERIODS) :]

            write_raster(future_precipitation, ref_tif, output_dir / f"{scenario}pre{period}_{model}.tif")
            write_raster(
                future_return_period,
                ref_tif,
                output_dir / f"newRT_under_{scenario}_{period}_{model}.tif",
            )


def fit_nonstationary_model(
    data_root: Path,
    output_root: Path,
    ref_tif: Path,
    model: str,
    scenarios: tuple[str, ...] | None = None,
    workers: int = 1,
) -> None:
    output_dir = gev_model_output_dir(full_period_output_root(output_root), model)
    historical_years = np.arange(*HISTORICAL_REFERENCE_YEARS, dtype=float)
    window_covariates = [np.arange(*window, dtype=float) for window in FUTURE_WINDOWS]
    layout = full_period_output_layout(len(RETURN_PERIODS), windows=FUTURE_WINDOWS, quantiles=QUANTILES)

    for scenario in SCENARIOS:
        if scenarios is not None and scenario not in scenarios:
            continue
        diagnostic_path = nonstationary_diagnostic_summary_path(output_dir, model, scenario)
        if full_period_outputs_exist(
            output_dir,
            model,
            scenario,
            windows=FUTURE_WINDOWS,
            quantiles=QUANTILES,
        ) and diagnostic_path.exists():
            continue
        covariates, inputs = read_continuous_scenario_rx1d(data_root, model, scenario)
        fitted, diagnostic_summary = apply_full_period_pointwise_with_diagnostics(
            inputs,
            covariates,
            historical_years,
            window_covariates,
            windows=FUTURE_WINDOWS,
            quantiles=QUANTILES,
            workers=workers,
        )
        write_raster(fitted[layout["parameters"]], ref_tif, output_dir / parameter_raster_name(scenario, model))
        write_raster(
            fitted[layout["historical_reference"]],
            ref_tif,
            output_dir / historical_reference_name(scenario, model),
        )
        for window in FUTURE_WINDOWS:
            for quantile in QUANTILES:
                write_raster(
                    fitted[layout[("precipitation", window, quantile)]],
                    ref_tif,
                    output_dir / precipitation_result_name(scenario, window, quantile, model),
                )
                write_raster(
                    fitted[layout[("return_period", window, quantile)]],
                    ref_tif,
                    output_dir / return_period_result_name(scenario, window, quantile, model),
                )
        write_nonstationary_diagnostic_summary(output_dir, model, scenario, diagnostic_summary)


def fit_model(
    data_root: Path,
    output_root: Path,
    ref_tif: Path,
    model: str,
    method: str = "stationary",
    scenarios: tuple[str, ...] | None = None,
    workers: int = 1,
) -> None:
    if method == "stationary":
        fit_stationary_model(data_root, output_root, ref_tif, model, scenarios=scenarios)
        return
    if method == "nonstationary":
        fit_nonstationary_model(data_root, output_root, ref_tif, model, scenarios=scenarios, workers=workers)
        return
    raise ValueError(f"Unknown GEV fitting method: {method}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit GEV outputs separately for each CMIP6 model.")
    parser.add_argument("--data-root", type=Path, default=Path("D:/QQ/PhD/cmip6_split"))
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--ref-tif", type=Path, default=Path(__file__).resolve().parent / "data" / "ref.tif")
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--scenario", choices=SCENARIOS, action="append")
    parser.add_argument("--workers", type=int, default=1, help="Number of row workers for the nonstationary workflow.")
    parser.add_argument(
        "--method",
        choices=("stationary", "nonstationary"),
        default="stationary",
        help="GEV fitting method. The default keeps the original separate-period stationary workflow.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    models = args.model or MODELS
    scenarios = tuple(args.scenario) if args.scenario else None
    for model in models:
        fit_model(
            args.data_root,
            args.output_root,
            args.ref_tif,
            model,
            method=args.method,
            scenarios=scenarios,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
