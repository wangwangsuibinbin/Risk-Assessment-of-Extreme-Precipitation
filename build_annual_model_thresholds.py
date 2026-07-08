from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from full_period_plot_data import (
    METRIC_CONFIG,
    design_band_index_grid,
    design_return_period_grid,
    derive_indicator_grids_from_evaluations,
    evaluate_equivalent_return_periods,
    evaluate_return_levels,
    select_bands,
    summarize_spatial_values,
)
from indicators import RETURN_PERIODS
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
from raster_utils import read_raster


ASSET_TYPES = ("MV", "LV")
PWIN_THRESHOLDS = (0.50, 0.75)


def _threshold_key(threshold: float) -> str:
    return f"{threshold:.2f}".replace(".", "p")


def _write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write for {output_path}")
    fieldnames = list(rows[0])
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _range(values: list[float]) -> str:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return "nan--nan"
    return f"{min(finite):.3f}--{max(finite):.3f}"


def _summarize_window_probability(
    pwin: np.ndarray,
    asset_length: np.ndarray,
    reference_pwin: np.ndarray | None = None,
) -> dict[str, float | int]:
    values = np.asarray(pwin, dtype=float)
    lengths = np.asarray(asset_length, dtype=float)
    valid = np.isfinite(values) & np.isfinite(lengths) & (lengths > 0.0)
    reference_values = None
    delta_values = None
    if reference_pwin is not None:
        reference = np.asarray(reference_pwin, dtype=float)
        valid &= np.isfinite(reference)
        reference_values = reference[valid]
        delta_values = values[valid] - reference_values
    if not np.any(valid):
        return {
            "pwin_p25": math.nan,
            "pwin_p50": math.nan,
            "pwin_p75": math.nan,
            "pwin_ref_p50": math.nan,
            "delta_pwin_p50": math.nan,
            "pwin_gt_0p50": math.nan,
            "pwin_gt_0p75": math.nan,
            "valid_grid_count": 0,
            "valid_asset_length": 0.0,
        }
    valid_values = values[valid]
    valid_lengths = lengths[valid]
    total_length = float(np.sum(valid_lengths))
    summary: dict[str, float | int] = {
        "pwin_p25": float(np.percentile(valid_values, 25)),
        "pwin_p50": float(np.percentile(valid_values, 50)),
        "pwin_p75": float(np.percentile(valid_values, 75)),
        "valid_grid_count": int(valid_values.size),
        "valid_asset_length": total_length,
    }
    if reference_values is not None and delta_values is not None:
        summary["pwin_ref_p50"] = float(np.percentile(reference_values, 50))
        summary["delta_pwin_p50"] = float(np.percentile(delta_values, 50))
    else:
        summary["pwin_ref_p50"] = math.nan
        summary["delta_pwin_p50"] = math.nan
    for threshold in PWIN_THRESHOLDS:
        key = f"pwin_gt_{_threshold_key(threshold)}"
        summary[key] = float(np.sum(valid_lengths[valid_values > threshold]) / total_length)
    return summary


def reference_window_probability_grid(design_periods: np.ndarray, window_years: int) -> np.ndarray:
    periods = np.asarray(design_periods, dtype=float)
    result = np.full(periods.shape, np.nan, dtype=float)
    valid = np.isfinite(periods) & (periods > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        result[valid] = 1.0 - np.power(1.0 - 1.0 / periods[valid], int(window_years))
    return result


def _window_key(year: int) -> tuple[int, int] | None:
    for window in FUTURE_WINDOWS:
        if window[0] <= year < window[1]:
            return window
    return None


def _model_summary_ranges(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["asset_type"]), str(row["scenario"]), str(row["period"]))
        grouped.setdefault(key, []).append(row)

    summary_rows: list[dict[str, str]] = []
    for asset_type, scenario, period in sorted(grouped):
        group = grouped[(asset_type, scenario, period)]
        summary_rows.append(
            {
                "asset_type": asset_type,
                "scenario": scenario,
                "period": period,
                "models": str(len({row["model"] for row in group})),
                "pwin_p50_range": _range([float(row["pwin_p50"]) for row in group]),
                "pwin_ref_p50_range": _range([float(row["pwin_ref_p50"]) for row in group]),
                "delta_pwin_p50_range": _range([float(row["delta_pwin_p50"]) for row in group]),
                "pwin_gt_0p50_range": _range([float(row["pwin_gt_0p50"]) for row in group]),
                "pwin_gt_0p75_range": _range([float(row["pwin_gt_0p75"]) for row in group]),
            }
        )
    return summary_rows


def build_outputs(root: Path, input_root: Path, output_dir: Path) -> tuple[Path, Path, Path]:
    root = Path(root)
    input_root = Path(input_root)
    output_dir = Path(output_dir)

    income = read_raster(input_root / "data" / "income_group.tif")[:600, :]
    asset_context = {}
    for asset_type in ASSET_TYPES:
        asset_length = read_raster(input_root / f"{asset_type}.tif")
        asset_context[asset_type] = {
            "length": asset_length,
            "valid": np.isfinite(asset_length) & (asset_length > 0.0),
            "design_indices": design_band_index_grid(income, asset_type),
            "design_periods": design_return_period_grid(income, asset_type),
        }

    annual_rows: list[dict[str, Any]] = []
    pwin_rows: list[dict[str, Any]] = []

    for scenario in SCENARIOS:
        for model in MODELS:
            model_dir = root / "results_for_gev" / "by_model" / model
            parameters = read_raster(model_dir / parameter_raster_name(scenario, model))
            historical_reference = read_raster(model_dir / historical_reference_name(scenario, model))
            historical_selected = {
                asset_type: select_bands(historical_reference, context["design_indices"])
                for asset_type, context in asset_context.items()
            }
            log_survival: dict[tuple[str, tuple[int, int]], np.ndarray] = {}
            valid_year_counts: dict[tuple[str, tuple[int, int]], np.ndarray] = {}
            for asset_type, context in asset_context.items():
                for window in FUTURE_WINDOWS:
                    key = (asset_type, window)
                    log_survival[key] = np.zeros_like(context["length"], dtype=float)
                    valid_year_counts[key] = np.zeros_like(context["length"], dtype=np.int16)

            for year in range(FIT_YEARS[0], FIT_YEARS[1]):
                future_precipitation = evaluate_return_levels(parameters, RETURN_PERIODS, float(year))
                future_return_periods = evaluate_equivalent_return_periods(
                    parameters,
                    historical_reference,
                    float(year),
                )
                window = _window_key(year)
                for asset_type, context in asset_context.items():
                    annual = derive_indicator_grids_from_evaluations(
                        future_precipitation,
                        future_return_periods,
                        historical_reference,
                        income,
                        asset_type,
                        design_indices=context["design_indices"],
                        design_periods=context["design_periods"],
                        historical_selected=historical_selected[asset_type],
                    )
                    for metric, config in METRIC_CONFIG.items():
                        summary = summarize_spatial_values(
                            annual[metric],
                            context["length"],
                            threshold=float(config["threshold"]),
                            comparison=str(config["comparison"]),
                        )
                        annual_rows.append(
                            {
                                "model": model,
                                "metric": metric,
                                "asset_type": asset_type,
                                "scenario": scenario,
                                "year": year,
                                "spatial_p25": f"{float(summary['spatial_p25']):.9g}",
                                "spatial_p50": f"{float(summary['spatial_p50']):.9g}",
                                "spatial_p75": f"{float(summary['spatial_p75']):.9g}",
                                "weighted_exposed_ratio": f"{float(summary['weighted_exposed_ratio']):.9g}",
                                "valid_grid_count": int(summary["valid_grid_count"]),
                                "valid_asset_length": f"{float(summary['valid_asset_length']):.9g}",
                            }
                        )
                    if window is not None:
                        selected_periods = select_bands(future_return_periods, context["design_indices"])
                        with np.errstate(divide="ignore", invalid="ignore"):
                            annual_probability = 1.0 / selected_periods
                        annual_probability = np.clip(annual_probability, 0.0, 1.0)
                        valid = (
                            context["valid"]
                            & np.isfinite(annual_probability)
                            & (annual_probability >= 0.0)
                            & (annual_probability <= 1.0)
                        )
                        key = (asset_type, window)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            log_increment = np.log1p(-annual_probability)
                        log_survival[key][valid] += log_increment[valid]
                        valid_year_counts[key][valid] += 1

            for asset_type, context in asset_context.items():
                for window in FUTURE_WINDOWS:
                    key = (asset_type, window)
                    period = inclusive_period_label(*window)
                    required_years = window[1] - window[0]
                    valid_window = valid_year_counts[key] == required_years
                    pwin = np.full_like(context["length"], np.nan, dtype=float)
                    pwin[valid_window] = 1.0 - np.exp(log_survival[key][valid_window])
                    pwin_ref = reference_window_probability_grid(context["design_periods"], required_years)
                    summary = _summarize_window_probability(pwin, context["length"], pwin_ref)
                    pwin_rows.append(
                        {
                            "model": model,
                            "asset_type": asset_type,
                            "scenario": scenario,
                            "period": period,
                            "pwin_p25": f"{float(summary['pwin_p25']):.9g}",
                            "pwin_p50": f"{float(summary['pwin_p50']):.9g}",
                            "pwin_p75": f"{float(summary['pwin_p75']):.9g}",
                            "pwin_ref_p50": f"{float(summary['pwin_ref_p50']):.9g}",
                            "delta_pwin_p50": f"{float(summary['delta_pwin_p50']):.9g}",
                            "pwin_gt_0p50": f"{float(summary['pwin_gt_0p50']):.9g}",
                            "pwin_gt_0p75": f"{float(summary['pwin_gt_0p75']):.9g}",
                            "valid_grid_count": int(summary["valid_grid_count"]),
                            "valid_asset_length": f"{float(summary['valid_asset_length']):.9g}",
                        }
                    )

    annual_path = output_dir / "annual_model_threshold_summary.csv"
    pwin_path = root / "tables" / "window_exceedance_probability_by_model.csv"
    pwin_summary_path = root / "tables" / "window_exceedance_probability_summary.csv"
    _write_csv(annual_rows, annual_path)
    _write_csv(pwin_rows, pwin_path)
    _write_csv(_model_summary_ranges(pwin_rows), pwin_summary_path)
    return annual_path, pwin_path, pwin_summary_path


def main() -> None:
    script_root = Path(__file__).resolve().parent
    default_root = full_period_output_root(script_root)
    parser = argparse.ArgumentParser(description="Build model-level annual threshold and Pwin summary tables.")
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--input-root", type=Path, default=script_root)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    outputs = build_outputs(args.root, args.input_root, args.output_dir or args.root / "plot_data")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
