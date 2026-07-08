from __future__ import annotations

import argparse
import csv
from pathlib import Path

from full_period_plot_data import summarize_spatial_values
from plot_full_period_figures import (
    ASSET_TYPES,
    DEFAULT_PERIODS,
    DEFAULT_QUANTILE,
    DEFAULT_SCENARIOS,
    _load_ensemble_grid,
    discover_models,
)
from raster_utils import read_raster


SENSITIVITY_CONFIG = {
    "rpei": {"thresholds": (0.20, 0.25, 0.30), "comparison": "ge"},
    "capf": {"thresholds": (1.10, 1.20, 1.30), "comparison": "gt"},
}


def build_threshold_sensitivity_rows(
    root: Path,
    input_root: Path,
) -> list[dict[str, str]]:
    root = Path(root)
    input_root = Path(input_root)
    asset_lengths = {
        asset_type: read_raster(input_root / f"{asset_type}.tif")
        for asset_type in ASSET_TYPES
    }

    rows: list[dict[str, str]] = []
    for metric, config in SENSITIVITY_CONFIG.items():
        comparison = str(config["comparison"])
        for scenario in DEFAULT_SCENARIOS:
            for asset_type in ASSET_TYPES:
                models = discover_models(root, metric, asset_type, scenario, quantile=DEFAULT_QUANTILE)
                if not models:
                    raise FileNotFoundError(f"No {metric} rasters for {asset_type} {scenario} {DEFAULT_QUANTILE}")
                for period in DEFAULT_PERIODS:
                    grid = _load_ensemble_grid(root, metric, asset_type, scenario, period, DEFAULT_QUANTILE, models)
                    for threshold in config["thresholds"]:
                        summary = summarize_spatial_values(
                            grid,
                            asset_lengths[asset_type],
                            threshold=float(threshold),
                            comparison=comparison,
                        )
                        rows.append(
                            {
                                "metric": metric,
                                "threshold": f"{threshold:.2f}",
                                "comparison": comparison,
                                "asset_type": asset_type,
                                "scenario": scenario,
                                "period": period,
                                "quantile": DEFAULT_QUANTILE,
                                "models": str(len(models)),
                                "weighted_exposed_ratio": f"{summary['weighted_exposed_ratio']:.6f}",
                                "spatial_p25": f"{summary['spatial_p25']:.6f}",
                                "spatial_p50": f"{summary['spatial_p50']:.6f}",
                                "spatial_p75": f"{summary['spatial_p75']:.6f}",
                                "valid_grid_count": str(summary["valid_grid_count"]),
                                "valid_asset_length": f"{summary['valid_asset_length']:.6f}",
                            }
                        )
    return rows


def write_threshold_sensitivity(root: Path, input_root: Path) -> Path:
    output_path = Path(root) / "tables" / "threshold_sensitivity.csv"
    rows = build_threshold_sensitivity_rows(root, input_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "metric",
        "threshold",
        "comparison",
        "asset_type",
        "scenario",
        "period",
        "quantile",
        "models",
        "weighted_exposed_ratio",
        "spatial_p25",
        "spatial_p50",
        "spatial_p75",
        "valid_grid_count",
        "valid_asset_length",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build RPEI/CAPF threshold-sensitivity summary.")
    parser.add_argument("--root", type=Path, default=Path("revision_full_period_nonstationary"))
    parser.add_argument("--input-root", type=Path, default=Path("."))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    print(write_threshold_sensitivity(args.root, args.input_root))


if __name__ == "__main__":
    main()
