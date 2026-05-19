from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from scipy import stats
from tqdm import tqdm

from indicators import RETURN_PERIODS
from model_config import HISTORICAL_YEARS, MODELS, SCENARIO_YEARS, gev_model_output_dir, period_label, rx1d_model_dir
from raster_utils import read_raster, write_raster_like


YEAR_RE = re.compile(r"(?P<year>\d{4})(?=\.tif$)")


def parse_year(path: Path) -> int:
    match = YEAR_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot parse year from filename: {path.name}")
    return int(match.group("year"))


def list_year_files(folder: Path, start_year: int, end_year: int) -> list[Path]:
    files = []
    for path in sorted(folder.glob("*.tif")):
        year = parse_year(path)
        if start_year <= year < end_year:
            files.append(path)
    if not files:
        raise FileNotFoundError(f"No tif files found in {folder} for years [{start_year}, {end_year})")
    return files


def read_model_rx1d(data_root: Path, model: str, scenario: str, start_year: int, end_year: int) -> np.ndarray:
    folder = rx1d_model_dir(data_root, model) / scenario
    files = list_year_files(folder, start_year, end_year)
    arrays = [read_raster(path) for path in files]
    data = np.asarray(arrays, dtype=float)
    return np.sort(data, axis=0)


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
    gev = _lmoments_gev()
    try:
        gevfit = gev.lmom_fit(point_data + ranseq)
        fitted_gev = gev(**gevfit)
        _, p_value = stats.kstest(point_data, fitted_gev.cdf)
        if p_value > 0.05:
            return fitted_gev.ppf(1.0 - 1.0 / RETURN_PERIODS)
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
    for i in tqdm(range(data.shape[1])):
        for j in range(data.shape[2]):
            result[:, i, j] = function(data[:, i, j])
    return result


def write_raster(array: np.ndarray, ref_tif: Path, output_path: Path) -> None:
    write_raster_like(array, ref_tif, output_path)


def fit_model(data_root: Path, output_root: Path, ref_tif: Path, model: str) -> None:
    output_dir = gev_model_output_dir(output_root, model)

    historical = read_model_rx1d(data_root, model, "historical", *HISTORICAL_YEARS)
    historical_return_levels = apply_pointwise(historical, fit_gev_at_point, len(RETURN_PERIODS))
    write_raster(historical_return_levels, ref_tif, output_dir / f"historical_{model}.tif")

    for scenario, ranges in SCENARIO_YEARS.items():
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit GEV outputs separately for each CMIP6 model.")
    parser.add_argument("--data-root", type=Path, default=Path("D:/QQ/PhD/cmip6_split"))
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--ref-tif", type=Path, default=Path(__file__).resolve().parent / "data" / "ref.tif")
    parser.add_argument("--model", choices=MODELS, action="append")
    args = parser.parse_args()

    models = args.model or MODELS
    for model in models:
        fit_model(args.data_root, args.output_root, args.ref_tif, model)


if __name__ == "__main__":
    main()
