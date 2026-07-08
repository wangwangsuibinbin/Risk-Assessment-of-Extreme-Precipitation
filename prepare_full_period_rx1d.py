from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np

from model_config import HISTORICAL_SOURCE_YEARS, MODELS, SCENARIOS, SCENARIO_SOURCE_YEARS
from raster_utils import write_raster_like


def required_year_ranges(scenarios: Iterable[str] = SCENARIOS) -> tuple[tuple[str, int, int], ...]:
    return (
        ("historical", *HISTORICAL_SOURCE_YEARS),
        *((scenario, *SCENARIO_SOURCE_YEARS) for scenario in scenarios),
    )


def nc_source_path(data_root: Path, model: str, scenario: str, year: int) -> Path:
    return data_root / model / f"pr_day_{model}_{scenario}_r1i1p1f1_gn_{year}.nc"


def rx1d_output_path(data_root: Path, model: str, scenario: str, year: int) -> Path:
    return data_root / f"{model}_Rx1d" / scenario / f"pr_day_{model}_{scenario}_r1i1p1f1_gn_{year}.tif"


def expected_rx1d_files(data_root: Path, model: str, scenarios: Iterable[str] = SCENARIOS) -> list[Path]:
    expected = []
    for scenario, start_year, end_year in required_year_ranges(scenarios):
        for year in range(start_year, end_year):
            expected.append(rx1d_output_path(data_root, model, scenario, year))
    return expected


def missing_rx1d_outputs(data_root: Path, model: str, scenarios: Iterable[str] = SCENARIOS) -> list[Path]:
    return [path for path in expected_rx1d_files(data_root, model, scenarios) if not path.exists()]


def ensure_rx1d_outputs_complete(data_root: Path, model: str, scenarios: Iterable[str] = SCENARIOS) -> None:
    missing = missing_rx1d_outputs(data_root, model, scenarios)
    if missing:
        preview = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(
            f"Missing {len(missing)} Rx1d output files after preparation. First missing files: {preview}"
        )


def missing_source_files(data_root: Path, model: str, scenarios: Iterable[str] = SCENARIOS) -> list[Path]:
    missing = []
    for scenario, start_year, end_year in required_year_ranges(scenarios):
        for year in range(start_year, end_year):
            path = nc_source_path(data_root, model, scenario, year)
            if not path.exists():
                missing.append(path)
    return missing


def read_annual_rx1d(source_path: Path) -> np.ndarray:
    try:
        from osgeo import gdal

        gdal.UseExceptions()
        dataset = gdal.Open(f'NETCDF:"{source_path}":pr')
        if dataset is None:
            raise RuntimeError(f"Could not open NetCDF precipitation variable: {source_path}")
        # GDAL exposes the NetCDF grid north-to-south, matching the reference GeoTIFF.
        annual_maximum = np.full((dataset.RasterYSize, dataset.RasterXSize), np.nan, dtype=float)
        for band_index in range(1, dataset.RasterCount + 1):
            daily = np.asarray(dataset.GetRasterBand(band_index).ReadAsArray(), dtype=float)
            annual_maximum = np.fmax(annual_maximum, daily)
        return annual_maximum * 86400.0
    except ImportError:
        pass

    try:
        from netCDF4 import Dataset
    except ImportError as error:
        raise RuntimeError("GDAL or netCDF4 is required to generate Rx1d rasters.") from error
    with Dataset(source_path) as dataset:
        precipitation = dataset.variables["pr"][:]
    annual_maximum = np.ma.filled(np.ma.max(precipitation, axis=0), np.nan)
    return np.asarray(annual_maximum[::-1, :], dtype=float) * 86400.0


def prepare_model_rx1d(
    data_root: Path,
    ref_tif: Path,
    model: str,
    scenarios: Iterable[str] = SCENARIOS,
) -> None:
    missing = missing_source_files(data_root, model, scenarios)
    if missing:
        preview = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(f"Missing {len(missing)} NetCDF source files. First missing files: {preview}")

    for scenario, start_year, end_year in required_year_ranges(scenarios):
        for year in range(start_year, end_year):
            output_path = rx1d_output_path(data_root, model, scenario, year)
            if output_path.exists():
                continue
            source_path = nc_source_path(data_root, model, scenario, year)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            print(output_path)
            write_raster_like(read_annual_rx1d(source_path), ref_tif, output_path)
    ensure_rx1d_outputs_complete(data_root, model, scenarios)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate missing continuous 1985-2100 Rx1d rasters from annual CMIP6 NetCDF files.")
    parser.add_argument("--data-root", type=Path, default=Path("D:/QQ/PhD/cmip6_split"))
    parser.add_argument("--ref-tif", type=Path, default=Path(__file__).resolve().parent / "data" / "ref.tif")
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--scenario", choices=SCENARIOS, action="append")
    parser.add_argument("--check-only", action="store_true", help="Only verify that expected Rx1d rasters exist.")
    args = parser.parse_args()
    scenarios = tuple(args.scenario) if args.scenario else SCENARIOS
    for model in args.model or MODELS:
        if args.check_only:
            ensure_rx1d_outputs_complete(args.data_root, model, scenarios=scenarios)
        else:
            prepare_model_rx1d(args.data_root, args.ref_tif, model, scenarios=scenarios)


if __name__ == "__main__":
    main()
