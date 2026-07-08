from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from local_deps import add_project_deps

add_project_deps()

from indicators import (
    RETURN_PERIODS,
    adaptation_indicator,
    capf_from_precipitation_bands,
    equivalent_return_period_quantile_for_rpei,
    return_period_erosion_index,
    rpei_from_return_period_bands,
)
from full_period_plot_data import design_band_index_grid, design_return_period_grid, select_bands
from model_config import (
    FUTURE_WINDOWS,
    MODELS,
    QUANTILES,
    SCENARIOS,
    full_period_output_root,
    historical_reference_name,
    indicator_result_name,
    precipitation_result_name,
    return_period_result_name,
)
from progress import iter_progress
from raster_utils import read_raster, write_raster_like


ASSET_TYPES = ("MV", "LV")


def apply_asset_indicator(income: np.ndarray, asset_type: str, bands: np.ndarray, function) -> np.ndarray:
    result = np.empty(income.shape, dtype=float)
    for i in iter_progress(range(income.shape[0])):
        for j in range(income.shape[1]):
            result[i, j] = function(bands[:, i, j], income[i, j], asset_type)
    return result


def derive_asset_grids(
    income: np.ndarray,
    asset_type: str,
    future_return_period: np.ndarray,
    future_precipitation: np.ndarray,
    historical_precipitation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    design_indices = design_band_index_grid(income, asset_type)
    selected_return_period = select_bands(future_return_period, design_indices)
    selected_future_precipitation = select_bands(future_precipitation, design_indices)
    selected_historical_precipitation = select_bands(historical_precipitation, design_indices)
    rpei = return_period_erosion_index(
        selected_return_period,
        design_return_period_grid(income, asset_type),
    )
    capf = adaptation_indicator(selected_future_precipitation, selected_historical_precipitation)
    return rpei, capf


def derive_for_model(input_root: Path, output_root: Path, ref_tif: Path, model: str) -> None:
    income = read_raster(input_root / "data" / "income_group.tif")[:600, :]
    asset_lengths = {asset_type: read_raster(input_root / f"{asset_type}.tif") for asset_type in ASSET_TYPES}
    revision_root = full_period_output_root(output_root)
    model_gev_dir = revision_root / "results_for_gev" / "by_model" / model

    for scenario in SCENARIOS:
        historical_precipitation = read_raster(model_gev_dir / historical_reference_name(scenario, model))
        for window in FUTURE_WINDOWS:
            for quantile in QUANTILES:
                precipitation = read_raster(
                    model_gev_dir / precipitation_result_name(scenario, window, quantile, model)
                )
                rt_quantile = equivalent_return_period_quantile_for_rpei(quantile)
                future_return_period = read_raster(
                    model_gev_dir / return_period_result_name(scenario, window, rt_quantile, model)
                )
                for asset_type in ASSET_TYPES:
                    asset_length = asset_lengths[asset_type]
                    rpei, capf = derive_asset_grids(
                        income,
                        asset_type,
                        future_return_period,
                        precipitation,
                        historical_precipitation,
                    )
                    valid_asset = np.isfinite(asset_length) & (asset_length > 0.0)
                    rpei = np.where(valid_asset, rpei, np.nan)
                    capf = np.where(valid_asset, capf, np.nan)
                    rpei_output = np.stack((asset_length, rpei))
                    rpei_path = (
                        revision_root
                        / "results_for_rpei"
                        / "f_normal"
                        / indicator_result_name(asset_type, scenario, window, quantile, model)
                    )
                    rpei_path.parent.mkdir(parents=True, exist_ok=True)
                    write_raster_like(rpei_output, ref_tif, rpei_path)

                    capf_path = (
                        revision_root
                        / "results_for_capf"
                        / "f_normal"
                        / indicator_result_name(asset_type, scenario, window, quantile, model)
                    )
                    capf_path.parent.mkdir(parents=True, exist_ok=True)
                    write_raster_like(capf, ref_tif, capf_path)


def derive_legacy_for_model(input_root: Path, output_root: Path, ref_tif: Path, model: str) -> None:
    """Retained only for callers that still need the original two-window products."""
    from model_config import SCENARIO_YEARS, period_label

    income = read_raster(input_root / "data" / "income_group.tif")[:600, :]
    historical_precipitation = read_raster(output_root / "results_for_gev" / "by_model" / model / f"historical_{model}.tif")
    for scenario, ranges in SCENARIO_YEARS.items():
        for start_year, end_year in ranges:
            period = period_label(start_year, end_year)
            model_gev_dir = output_root / "results_for_gev" / "by_model" / model
            future_return_period = read_raster(model_gev_dir / f"newRT_under_{scenario}_{period}_{model}.tif")
            future_precipitation = read_raster(model_gev_dir / f"{scenario}pre{period}_{model}.tif")
            for asset_type in ASSET_TYPES:
                asset_length = read_raster(input_root / f"{asset_type}.tif")

                rpei = apply_asset_indicator(
                    income,
                    asset_type,
                    future_return_period,
                    rpei_from_return_period_bands,
                )
                rpei_output = np.stack((asset_length, rpei))
                rpei_path = (
                    output_root
                    / "results_for_rpei"
                    / "f_normal"
                    / f"{asset_type}_under_{scenario}_{period}_{model}.tif"
                )
                rpei_path.parent.mkdir(parents=True, exist_ok=True)
                write_raster_like(rpei_output, ref_tif, rpei_path)

                capf = apply_asset_indicator(
                    income,
                    asset_type,
                    np.concatenate((future_precipitation, historical_precipitation), axis=0),
                    lambda bands, income_group, current_asset_type: capf_from_precipitation_bands(
                            bands[: len(RETURN_PERIODS)],
                            bands[len(RETURN_PERIODS) :],
                            income_group,
                            current_asset_type,
                        ),
                )
                capf_path = (
                    output_root
                    / "results_for_capf"
                    / "f_normal"
                    / f"{asset_type}_under_{scenario}_{period}_{model}.tif"
                )
                capf_path.parent.mkdir(parents=True, exist_ok=True)
                write_raster_like(capf, ref_tif, capf_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Derive P25/P50/P75 RPEI and CAPF rasters from full-period by-model GEV outputs."
    )
    parser.add_argument("--input-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--ref-tif", type=Path, default=Path(__file__).resolve().parent / "data" / "ref.tif")
    parser.add_argument("--model", choices=MODELS, action="append")
    args = parser.parse_args()

    for model in args.model or MODELS:
        derive_for_model(args.input_root, args.output_root, args.ref_tif, model)


if __name__ == "__main__":
    main()
