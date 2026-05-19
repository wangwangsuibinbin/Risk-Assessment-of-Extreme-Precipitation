from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from indicators import capf_from_precipitation_bands, rpei_from_return_period_bands
from model_config import MODELS, SCENARIO_YEARS, period_label
from raster_utils import read_raster, write_raster_like


ASSET_TYPES = ("MV", "LV")


def apply_asset_indicator(income: np.ndarray, asset_type: str, bands: np.ndarray, function) -> np.ndarray:
    result = np.empty(income.shape, dtype=float)
    for i in tqdm(range(income.shape[0])):
        for j in range(income.shape[1]):
            result[i, j] = function(bands[:, i, j], income[i, j], asset_type)
    return result


def derive_for_model(input_root: Path, output_root: Path, ref_tif: Path, model: str) -> None:
    income = read_raster(input_root / "data" / "income_group.tif")[:600, :]
    historical_precipitation = read_raster(
        output_root / "results_for_gev" / "by_model" / model / f"historical_{model}.tif"
    )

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
                        bands[:9], bands[9:], income_group, current_asset_type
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
        description="Derive positive RPEI and CAPF rasters from by-model GEV outputs."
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
