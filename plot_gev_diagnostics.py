from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fit_gev_by_model import list_year_files
from model_config import (
    FIT_YEARS,
    HISTORICAL_SOURCE_YEARS,
    MODELS,
    SCENARIO_SOURCE_YEARS,
    full_period_output_root,
    parameter_raster_name,
    rx1d_model_dir,
)
from nonstationary_gev import NonstationaryGEVFit, diagnose_nonstationary_gev, _gev_logpdf
from full_period_plot_data import invalid_parameter_mask
from raster_utils import read_raster


REPRESENTATIVE_POINTS = (
    ("East Asia", 115.0, 35.0),
    ("South Asia", 78.0, 22.0),
    ("Europe", 10.0, 50.0),
    ("Eastern North America", -75.0, 40.0),
    ("Dry-region grid", 45.0, 25.0),
    ("Tropical grid", 105.0, 0.0),
)
RETURN_LEVEL_PERIODS = np.array([1.1, 2, 5, 10, 20, 30, 50, 100, 200], dtype=float)


@dataclass(frozen=True)
class StationaryFit:
    location: float
    log_scale: float
    shape: float
    objective: float

    def return_level(self, periods: np.ndarray) -> np.ndarray:
        q = 1.0 - 1.0 / np.asarray(periods, dtype=float)
        scale = math.exp(self.log_scale)
        if abs(self.shape) < 1e-6:
            return self.location - scale * np.log(-np.log(q))
        return self.location + (scale / self.shape) * ((-np.log(q)) ** (-self.shape) - 1.0)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_transform(path: Path) -> tuple[float, float, float, float, float, float]:
    from osgeo import gdal

    dataset = gdal.Open(str(path))
    if dataset is None:
        raise FileNotFoundError(path)
    return tuple(float(value) for value in dataset.GetGeoTransform())


def _read_cell(path: Path, row: int, column: int) -> float:
    from osgeo import gdal

    dataset = gdal.Open(str(path))
    if dataset is None:
        raise FileNotFoundError(path)
    value = dataset.GetRasterBand(1).ReadAsArray(int(column), int(row), 1, 1)
    return float(value[0, 0])


def _lonlat_to_rowcol(transform: tuple[float, float, float, float, float, float], lon: float, lat: float) -> tuple[int, int]:
    x_origin, x_size, _, y_origin, _, y_size = transform
    x = lon + 360.0 if lon < 0.0 else lon
    column = int((x - x_origin) / x_size)
    row = int((lat - y_origin) / y_size)
    return row, column


def _cell_center(transform: tuple[float, float, float, float, float, float], row: int, column: int) -> tuple[float, float]:
    x_origin, x_size, _, y_origin, _, y_size = transform
    lon = x_origin + (column + 0.5) * x_size
    if lon > 180.0:
        lon -= 360.0
    lat = y_origin + (row + 0.5) * y_size
    return lon, lat


def _nearest_valid(mask: np.ndarray, row: int, column: int, max_radius: int = 36) -> tuple[int, int]:
    row = int(np.clip(row, 0, mask.shape[0] - 1))
    column = int(np.clip(column, 0, mask.shape[1] - 1))
    if mask[row, column]:
        return row, column
    for radius in range(1, max_radius + 1):
        r0 = max(0, row - radius)
        r1 = min(mask.shape[0], row + radius + 1)
        c0 = max(0, column - radius)
        c1 = min(mask.shape[1], column + radius + 1)
        candidates = np.argwhere(mask[r0:r1, c0:c1])
        if candidates.size:
            candidates[:, 0] += r0
            candidates[:, 1] += c0
            distances = (candidates[:, 0] - row) ** 2 + (candidates[:, 1] - column) ** 2
            best = candidates[int(np.argmin(distances))]
            return int(best[0]), int(best[1])
    raise ValueError(f"No valid fitted cell found within {max_radius} cells of ({row}, {column})")


def _rx1d_paths(data_root: Path, model: str, scenario: str) -> list[Path]:
    historical = list_year_files(
        rx1d_model_dir(data_root, model) / "historical",
        *HISTORICAL_SOURCE_YEARS,
        require_complete=True,
    )
    future = list_year_files(
        rx1d_model_dir(data_root, model) / scenario,
        *SCENARIO_SOURCE_YEARS,
        require_complete=True,
    )
    return historical + future


def _read_cell_series(data_root: Path, model: str, scenario: str, row: int, column: int) -> tuple[np.ndarray, np.ndarray]:
    paths = _rx1d_paths(data_root, model, scenario)
    years = np.arange(FIT_YEARS[0], FIT_YEARS[1], dtype=float)
    if len(paths) != years.size:
        raise ValueError(f"Expected {years.size} Rx1d rasters, got {len(paths)}")
    values = np.asarray([_read_cell(path, row, column) for path in paths], dtype=float)
    valid = np.isfinite(values) & (values < 1e10)
    return years[valid], values[valid]


def _fit_stationary(sample: np.ndarray) -> StationaryFit:
    from scipy.optimize import minimize

    values = np.asarray(sample, dtype=float)
    initial_scale = max(float(np.std(values)), 1e-3)
    initial = np.array([float(np.mean(values)), math.log(initial_scale), 0.0])

    def objective(params: np.ndarray) -> float:
        location, log_scale, shape = params
        scale = math.exp(float(log_scale))
        log_pdf = _gev_logpdf(values, np.full(values.shape, location), np.full(values.shape, scale), float(shape))
        if not np.isfinite(log_pdf).all():
            return 1e100
        return float(-np.sum(log_pdf))

    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        bounds=((None, None), (math.log(1e-6), None), (-0.5, 0.5)),
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Stationary GEV failed: {result.message}")
    return StationaryFit(
        location=float(result.x[0]),
        log_scale=float(result.x[1]),
        shape=float(result.x[2]),
        objective=float(result.fun),
    )


def _gumbel_residuals(fit: NonstationaryGEVFit, years: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.stats import gumbel_r

    probabilities = np.asarray(fit.cdf(values, years), dtype=float)
    probabilities = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    observed = np.sort(-np.log(-np.log(probabilities)))
    expected = gumbel_r.ppf((np.arange(observed.size) + 0.5) / observed.size)
    return expected, observed


def _empirical_return_levels(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sorted_values = np.sort(np.asarray(values, dtype=float))[::-1]
    ranks = np.arange(1, sorted_values.size + 1, dtype=float)
    periods = (sorted_values.size + 1.0) / ranks
    return periods, sorted_values


def build_diagnostics(
    root: Path,
    data_root: Path,
    model: str,
    scenario: str,
    output_dir: Path,
    ref_tif: Path,
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_dir = root / "results_for_gev" / "by_model" / model
    params = read_raster(model_dir / parameter_raster_name(scenario, model))
    valid_mask = ~invalid_parameter_mask(params)
    transform = _read_transform(ref_tif)

    records: list[dict[str, Any]] = []
    diagnostics = []
    for region, target_lon, target_lat in REPRESENTATIVE_POINTS:
        row, column = _lonlat_to_rowcol(transform, target_lon, target_lat)
        row, column = _nearest_valid(valid_mask, row, column)
        actual_lon, actual_lat = _cell_center(transform, row, column)
        years, values = _read_cell_series(data_root, model, scenario, row, column)
        diagnostic = diagnose_nonstationary_gev(values, years)
        if not diagnostic.success or diagnostic.fit is None:
            raise RuntimeError(f"Nonstationary diagnostic failed for {region}: {diagnostic.status}")
        stationary = _fit_stationary(values)
        nonstationary = diagnostic.fit
        nonstationary_aic = 2.0 * 5.0 + 2.0 * float(diagnostic.objective)
        stationary_aic = 2.0 * 3.0 + 2.0 * stationary.objective
        nonstationary_bic = math.log(values.size) * 5.0 + 2.0 * float(diagnostic.objective)
        stationary_bic = math.log(values.size) * 3.0 + 2.0 * stationary.objective
        record = {
            "region": region,
            "row": row,
            "column": column,
            "longitude": f"{actual_lon:.3f}",
            "latitude": f"{actual_lat:.3f}",
            "sample_size": int(values.size),
            "stationary_aic": f"{stationary_aic:.3f}",
            "nonstationary_aic": f"{nonstationary_aic:.3f}",
            "delta_aic_stationary_minus_nonstationary": f"{stationary_aic - nonstationary_aic:.3f}",
            "stationary_bic": f"{stationary_bic:.3f}",
            "nonstationary_bic": f"{nonstationary_bic:.3f}",
            "delta_bic_stationary_minus_nonstationary": f"{stationary_bic - nonstationary_bic:.3f}",
        }
        records.append(record)
        diagnostics.append((record, years, values, stationary, nonstationary))

    figure_path = output_dir / "Supplementary_GEV_diagnostics.pdf"
    csv_path = output_dir / "Supplementary_GEV_diagnostics.csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 3, figsize=(13.8, 16.0), constrained_layout=True)
    for index, (record, years, values, stationary, nonstationary) in enumerate(diagnostics):
        row = 0 if index < 3 else 1
        column = index % 3
        ax = axes[row, column]
        expected, observed = _gumbel_residuals(nonstationary, years, values)
        ax.scatter(expected, observed, s=10, color="#2166AC", alpha=0.75)
        lims = [min(expected.min(), observed.min()), max(expected.max(), observed.max())]
        ax.plot(lims, lims, color="#374151", linewidth=0.9)
        ax.set_title(
            f"{record['region']}\nPIT Q-Q, Delta AIC={record['delta_aic_stationary_minus_nonstationary']}",
            fontsize=9,
        )
        ax.set_xlabel("Expected Gumbel quantile")
        ax.set_ylabel("Observed Gumbel residual")
        ax.grid(alpha=0.22)

        ax = axes[row + 2, column]
        empirical_periods, empirical_levels = _empirical_return_levels(values)
        ax.scatter(empirical_periods, empirical_levels, s=10, color="#4B5563", alpha=0.55, label="Empirical")
        ax.plot(
            RETURN_LEVEL_PERIODS,
            stationary.return_level(RETURN_LEVEL_PERIODS),
            color="#2166AC",
            linewidth=1.3,
            label="Stationary",
        )
        ax.plot(
            RETURN_LEVEL_PERIODS,
            nonstationary.return_level(RETURN_LEVEL_PERIODS, 2025.0),
            color="#1B9E77",
            linewidth=1.2,
            label="Nonstationary 2025",
        )
        ax.plot(
            RETURN_LEVEL_PERIODS,
            nonstationary.return_level(RETURN_LEVEL_PERIODS, 2100.0),
            color="#B2182B",
            linewidth=1.2,
            label="Nonstationary 2100",
        )
        ax.set_xscale("log")
        ax.set_title(f"{record['region']} return-level plot", fontsize=9)
        ax.set_xlabel("Return period (years)")
        ax.set_ylabel("Rx1d (mm day$^{-1}$)")
        ax.grid(alpha=0.22)
        if index == 0:
            ax.legend(fontsize=7, frameon=False)

    fig.savefig(figure_path, dpi=300)
    plt.close(fig)
    _write_csv(records, csv_path)
    return figure_path, csv_path


def main() -> None:
    script_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build representative GEV goodness-of-fit diagnostics.")
    parser.add_argument("--root", type=Path, default=full_period_output_root(script_root))
    parser.add_argument("--data-root", type=Path, default=Path("D:/QQ/PhD/cmip6_split"))
    parser.add_argument("--model", choices=MODELS, default="NorESM2-MM")
    parser.add_argument("--scenario", default="ssp585")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ref-tif", type=Path, default=script_root / "data" / "ref.tif")
    args = parser.parse_args()
    outputs = build_diagnostics(
        args.root,
        args.data_root,
        args.model,
        args.scenario,
        args.output_dir or args.root / "figures_manuscript" / "supplementary",
        args.ref_tif,
    )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
