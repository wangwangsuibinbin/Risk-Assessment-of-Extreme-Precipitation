from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from plot_revision_model_sensitivity import (
    METRIC_DIRS,
    METRIC_LABELS,
    SCENARIO_LABELS,
    aggregate_model_values,
    figure_path,
    imshow_map,
    map_axes,
    map_style,
    metric_values_from_raster,
    normalize_figure_format,
    raster_extent,
)
from raster_utils import read_raster


ASSET_TYPES = ("MV", "LV")
DEFAULT_SCENARIOS = ("ssp126", "ssp245", "ssp370", "ssp585")
DEFAULT_PERIODS = ("2026_2050", "2051_2075", "2076_2100")
DEFAULT_QUANTILE = "p50"
QUANTILES = ("p25", "p50", "p75")
PERIOD_LABELS = {
    "2026_2050": "2026-2050",
    "2051_2075": "2051-2075",
    "2076_2100": "2076-2100",
}
SHORT_PERIOD_LABELS = {
    "2026_2050": "26-50",
    "2051_2075": "51-75",
    "2076_2100": "76-00",
}
SHORT_SCENARIO_LABELS = {
    "ssp126": "SSP1",
    "ssp245": "SSP2",
    "ssp370": "SSP3",
    "ssp585": "SSP5",
}
RECOMMENDATION_LABELS = {
    0: "Monitor and review",
    1: "Local assessment recommended",
    2: "Priority local assessment",
}
RESULT_FILE_RE = re.compile(
    r"^(?P<asset>MV|LV)_under_(?P<scenario>ssp\d+)_(?P<period>\d{4}_\d{4})_"
    r"(?P<quantile>p25|p50|p75)_(?P<model>.+)\.tif$"
)
SLOPE_FILE_RE = re.compile(
    r"^(?P<asset>MV|LV)_under_(?P<scenario>ssp\d+)_(?P<period>\d{4}_\d{4})_slope\.tif$"
)


def result_raster_path(
    root: Path,
    metric: str,
    asset_type: str,
    scenario: str,
    period: str,
    quantile: str,
    model: str,
) -> Path:
    metric_key = metric.lower()
    if metric_key not in METRIC_DIRS:
        raise ValueError(f"Unknown metric: {metric}")
    return (
        Path(root)
        / METRIC_DIRS[metric_key]
        / "f_normal"
        / f"{asset_type}_under_{scenario}_{period}_{quantile}_{model}.tif"
    )


def discover_models(
    root: Path,
    metric: str,
    asset_type: str,
    scenario: str,
    periods: Iterable[str] = DEFAULT_PERIODS,
    quantile: str = DEFAULT_QUANTILE,
) -> tuple[str, ...]:
    result_dir = Path(root) / METRIC_DIRS[metric.lower()] / "f_normal"
    period_set = set(periods)
    models = set()
    for path in result_dir.glob(f"{asset_type}_under_{scenario}_*.tif"):
        match = RESULT_FILE_RE.match(path.name)
        if not match:
            continue
        groups = match.groupdict()
        if groups["period"] in period_set and groups["quantile"] == quantile:
            models.add(groups["model"])
    return tuple(sorted(models))


def violin_values(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def robust_display_limits(groups: Iterable[np.ndarray], metric: str) -> tuple[float, float]:
    valid_groups = [violin_values(values) for values in groups]
    valid_groups = [values for values in valid_groups if values.size]
    if not valid_groups:
        return (-1.0, 1.0) if metric == "rpei" else (0.0, 2.0)
    lower, upper = np.percentile(np.concatenate(valid_groups), [1.0, 99.0])
    bounds = (-1.0, 1.0) if metric == "rpei" else (0.0, 3.0)
    lower = max(bounds[0], float(lower))
    upper = min(bounds[1], float(upper))
    span = max(upper - lower, 0.1)
    return max(bounds[0], lower - 0.12 * span), min(bounds[1], upper + 0.12 * span)


def select_annual_series(
    rows: Iterable[dict[str, Any]],
    metric: str,
    asset_type: str,
    scenario: str,
) -> list[dict[str, Any]]:
    return sorted(
        (
            row
            for row in rows
            if row["metric"] == metric
            and row["asset_type"] == asset_type
            and row["scenario"] == scenario
        ),
        key=lambda row: int(row["year"]),
    )


def select_annual_model_band(
    rows: Iterable[dict[str, Any]],
    metric: str,
    asset_type: str,
    scenario: str,
) -> dict[str, np.ndarray]:
    selected = [
        row
        for row in rows
        if row["metric"] == metric
        and row["asset_type"] == asset_type
        and row["scenario"] == scenario
    ]
    years = sorted({int(row["year"]) for row in selected})
    if not years:
        return {}
    median_values = []
    minimum_values = []
    maximum_values = []
    for year in years:
        values = np.array(
            [
                float(row["weighted_exposed_ratio"])
                for row in selected
                if int(row["year"]) == year and np.isfinite(float(row["weighted_exposed_ratio"]))
            ],
            dtype=float,
        )
        if values.size == 0:
            median_values.append(np.nan)
            minimum_values.append(np.nan)
            maximum_values.append(np.nan)
        else:
            median_values.append(float(np.median(values)))
            minimum_values.append(float(np.min(values)))
            maximum_values.append(float(np.max(values)))
    return {
        "year": np.asarray(years, dtype=float),
        "median": np.asarray(median_values, dtype=float),
        "minimum": np.asarray(minimum_values, dtype=float),
        "maximum": np.asarray(maximum_values, dtype=float),
    }


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    numeric_fields = {
        "year",
        "spatial_p25",
        "spatial_p50",
        "spatial_p75",
        "weighted_exposed_ratio",
        "valid_grid_count",
        "valid_asset_length",
        "bin_lower",
        "bin_upper",
        "grid_fraction",
        "model_count",
    }
    with Path(path).open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    for row in rows:
        for field in numeric_fields & row.keys():
            row[field] = float(row[field])
        if "year" in row:
            row["year"] = int(row["year"])
    return rows


def _load_ensemble_grid(
    root: Path,
    metric: str,
    asset_type: str,
    scenario: str,
    period: str,
    quantile: str,
    models: Iterable[str],
) -> np.ndarray:
    model_grids = []
    for model in models:
        path = result_raster_path(root, metric, asset_type, scenario, period, quantile, model)
        if path.exists():
            model_grids.append(metric_values_from_raster(read_raster(path), metric))
    if not model_grids:
        raise FileNotFoundError(f"No {metric} rasters for {asset_type} {scenario} {period} {quantile}")
    return aggregate_model_values(model_grids, "median")


def recommendation_grid(rpei_grid: np.ndarray, capf_grid: np.ndarray) -> np.ndarray:
    rpei_values = np.asarray(rpei_grid, dtype=float)
    capf_values = np.asarray(capf_grid, dtype=float)
    if rpei_values.shape != capf_values.shape:
        raise ValueError("RPEI and CAPF grids must have the same shape.")

    valid = np.isfinite(rpei_values) & np.isfinite(capf_values)
    rpei_trigger = rpei_values >= 0.25
    capf_trigger = capf_values > 1.2
    classes = np.full(rpei_values.shape, np.nan, dtype=float)
    classes[valid] = 0.0
    classes[valid & (rpei_trigger | capf_trigger)] = 1.0
    classes[valid & rpei_trigger & capf_trigger] = 2.0
    return classes


def recommendation_map_style():
    from matplotlib.colors import BoundaryNorm, ListedColormap

    levels = [-0.5, 0.5, 1.5, 2.5]
    colors = ["#D7E8F0", "#F4A261", "#9B1C2A"]
    cmap = ListedColormap(colors)
    cmap.set_bad("#FFFFFF", alpha=0.0)
    norm = BoundaryNorm(levels, cmap.N)
    return cmap, norm, levels, "neither"


def _common_recommendation_models(root: Path, asset_type: str, scenario: str, quantile: str) -> tuple[str, ...]:
    rpei_models = set(discover_models(root, "rpei", asset_type, scenario, quantile=quantile))
    capf_models = set(discover_models(root, "capf", asset_type, scenario, quantile=quantile))
    models = tuple(sorted(rpei_models & capf_models))
    if not models:
        raise FileNotFoundError(f"No common RPEI/CAPF models for {asset_type} {scenario} {quantile}")
    return models


def _first_raster_path(
    root: Path,
    metric: str,
    asset_type: str,
    scenario: str,
    quantile: str,
    models: Iterable[str],
) -> Path:
    for period in DEFAULT_PERIODS:
        for model in models:
            path = result_raster_path(root, metric, asset_type, scenario, period, quantile, model)
            if path.exists():
                return path
    raise FileNotFoundError(f"No {metric} raster found for {asset_type} {scenario} {quantile}")


def spatial_panel_specs() -> list[tuple[str, str]]:
    return [(period, asset_type) for period in DEFAULT_PERIODS for asset_type in ASSET_TYPES]


def draw_spatial_maps(
    root: Path,
    metric: str,
    scenario: str,
    quantile: str,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models_by_asset = {
        asset: discover_models(root, metric, asset, scenario, quantile=quantile)
        for asset in ASSET_TYPES
    }
    for asset, models in models_by_asset.items():
        if not models:
            raise FileNotFoundError(f"No models discovered for {metric} {asset} {scenario} {quantile}")
    extent = raster_extent(_first_raster_path(root, metric, ASSET_TYPES[0], scenario, quantile, models_by_asset[ASSET_TYPES[0]]))
    cmap, norm, _levels, extend = map_style(metric)
    fig = plt.figure(figsize=(10.8, 8.0))
    fig.subplots_adjust(left=0.060, right=0.975, bottom=0.128, top=0.982, wspace=0.012, hspace=0.010)
    image = None
    for index, (period, asset_type) in enumerate(spatial_panel_specs()):
        ax, transform = map_axes(fig, 3, 2, index + 1)
        values = _load_ensemble_grid(
            root,
            metric,
            asset_type,
            scenario,
            period,
            quantile,
            models_by_asset[asset_type],
        )
        image = imshow_map(ax, values, extent, transform, cmap, norm)
        ax.tick_params(labelsize=8)
        if asset_type == "LV":
            ax.tick_params(left=False, labelleft=False)
        if period != DEFAULT_PERIODS[-1]:
            ax.tick_params(bottom=False, labelbottom=False)
    cbar_ax = fig.add_axes([0.20, 0.052, 0.60, 0.032])
    colorbar = fig.colorbar(image, cax=cbar_ax, orientation="horizontal", extend=extend)
    colorbar.set_label(f"Ensemble median {METRIC_LABELS[metric]}", fontsize=11)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def draw_recommendation_maps(
    root: Path,
    scenario: str,
    quantile: str,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models_by_asset = {
        asset: _common_recommendation_models(root, asset, scenario, quantile)
        for asset in ASSET_TYPES
    }
    extent = raster_extent(_first_raster_path(root, "rpei", ASSET_TYPES[0], scenario, quantile, models_by_asset[ASSET_TYPES[0]]))
    cmap, norm, _levels, extend = recommendation_map_style()
    fig = plt.figure(figsize=(10.8, 8.0))
    fig.subplots_adjust(left=0.060, right=0.975, bottom=0.148, top=0.982, wspace=0.012, hspace=0.010)
    image = None
    for index, (period, asset_type) in enumerate(spatial_panel_specs()):
        ax, transform = map_axes(fig, 3, 2, index + 1)
        rpei = _load_ensemble_grid(root, "rpei", asset_type, scenario, period, quantile, models_by_asset[asset_type])
        capf = _load_ensemble_grid(root, "capf", asset_type, scenario, period, quantile, models_by_asset[asset_type])
        image = imshow_map(ax, recommendation_grid(rpei, capf), extent, transform, cmap, norm)
        ax.tick_params(labelsize=8)
        if asset_type == "LV":
            ax.tick_params(left=False, labelleft=False)
        if period != DEFAULT_PERIODS[-1]:
            ax.tick_params(bottom=False, labelbottom=False)
    cbar_ax = fig.add_axes([0.12, 0.060, 0.76, 0.044])
    colorbar = fig.colorbar(image, cax=cbar_ax, orientation="horizontal", ticks=[0, 1, 2], extend=extend)
    colorbar.ax.set_xticklabels(["Monitor\nand review", "Local assessment\nrecommended", "Priority local\nassessment"], fontsize=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def draw_violin_figure(root: Path, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.3), sharex=True, constrained_layout=True)
    for row_index, metric in enumerate(("rpei", "capf")):
        for column, asset_type in enumerate(ASSET_TYPES):
            ax = axes[row_index, column]
            groups = []
            labels = []
            for scenario in DEFAULT_SCENARIOS:
                for period in DEFAULT_PERIODS:
                    models = discover_models(root, metric, asset_type, scenario)
                    groups.append(
                        violin_values(
                            _load_ensemble_grid(root, metric, asset_type, scenario, period, DEFAULT_QUANTILE, models)
                        )
                    )
                    labels.append(f"{SHORT_SCENARIO_LABELS.get(scenario, scenario.upper())}\n{SHORT_PERIOD_LABELS[period]}")
            positions = np.arange(1, len(groups) + 1)
            parts = ax.violinplot(groups, positions=positions, showextrema=False, widths=0.82)
            for body in parts["bodies"]:
                body.set_facecolor("#8DBECC" if metric == "rpei" else "#F4A33A")
                body.set_edgecolor("#1F2937")
                body.set_alpha(0.72)
            for position, values in zip(positions, groups):
                p25, p50, p75 = np.percentile(values, [25, 50, 75])
                ax.vlines(position, p25, p75, color="#1F2937", linewidth=1.2)
                ax.scatter([position], [p50], s=12, color="#B2182B", zorder=3)
            for separator in (3.5, 6.5, 9.5):
                ax.axvline(separator, color="#B0B7C3", linewidth=0.8, alpha=0.7)
            ax.set_ylim(*robust_display_limits(groups, metric))
            threshold = 0.25 if metric == "rpei" else 1.2
            ax.axhline(threshold, color="#374151", linestyle="--", linewidth=1.0, alpha=0.9)
            ax.set_ylabel(METRIC_LABELS[metric])
            ax.set_title(asset_type, fontsize=11, pad=3)
            ax.set_xticks(positions, labels, fontsize=7)
            ax.grid(axis="y", alpha=0.25)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _draw_year_separators(ax) -> None:
    for year in (2025.5, 2050.5, 2075.5):
        ax.axvline(year, color="#6B7280", linewidth=0.7, linestyle="--", alpha=0.8)


def draw_annual_timeseries(rows: list[dict[str, Any]], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.4), sharex=True, constrained_layout=True)
    colors = ("#2166AC", "#1B9E77", "#E66101", "#B2182B")
    for row_index, metric in enumerate(("rpei", "capf")):
        for column, asset_type in enumerate(ASSET_TYPES):
            ax = axes[row_index, column]
            for scenario, color in zip(DEFAULT_SCENARIOS, colors):
                series = select_annual_series(rows, metric, asset_type, scenario)
                years = np.array([item["year"] for item in series])
                p25 = np.array([item["spatial_p25"] for item in series])
                p50 = np.array([item["spatial_p50"] for item in series])
                p75 = np.array([item["spatial_p75"] for item in series])
                ax.plot(years, p50, color=color, linewidth=1.3, label=SCENARIO_LABELS.get(scenario, scenario.upper()))
                ax.fill_between(years, p25, p75, color=color, alpha=0.12)
            _draw_year_separators(ax)
            ax.set_title(f"{asset_type} {METRIC_LABELS[metric]}", fontsize=11)
            ax.grid(alpha=0.2)
    axes[0, 0].legend(ncol=2, fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def draw_threshold_timeseries(
    rows: list[dict[str, Any]],
    model_rows: list[dict[str, Any]] | None,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.4), sharex=True, sharey=True, constrained_layout=True)
    colors = ("#2166AC", "#1B9E77", "#E66101", "#B2182B")
    for row_index, metric in enumerate(("rpei", "capf")):
        for column, asset_type in enumerate(ASSET_TYPES):
            ax = axes[row_index, column]
            for scenario, color in zip(DEFAULT_SCENARIOS, colors):
                band = select_annual_model_band(model_rows or [], metric, asset_type, scenario)
                if band:
                    ax.fill_between(
                        band["year"],
                        band["minimum"],
                        band["maximum"],
                        color=color,
                        alpha=0.13,
                        linewidth=0.0,
                    )
                    ax.plot(
                        band["year"],
                        band["median"],
                        color=color,
                        linewidth=1.45,
                        label=SCENARIO_LABELS.get(scenario, scenario.upper()),
                    )
                else:
                    series = select_annual_series(rows, metric, asset_type, scenario)
                    ax.plot(
                        [item["year"] for item in series],
                        [item["weighted_exposed_ratio"] for item in series],
                        color=color,
                        linewidth=1.3,
                        label=SCENARIO_LABELS.get(scenario, scenario.upper()),
                    )
            _draw_year_separators(ax)
            ax.set_title(f"{asset_type} {metric.upper()} threshold ratio", fontsize=11)
            ax.set_ylim(0.0, 1.0)
            ax.grid(alpha=0.2)
    axes[0, 0].legend(ncol=2, fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def draw_slope_maps(root: Path, metric: str, scenario: str, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first_path = root / "results_for_slopes" / metric / f"MV_under_{scenario}_{DEFAULT_PERIODS[0]}_slope.tif"
    extent = raster_extent(first_path)
    cmap, norm, _levels, extend = map_style(metric, difference=True)
    fig = plt.figure(figsize=(15.4, 7.4))
    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.14, top=0.89, wspace=0.025, hspace=0.10)
    image = None
    for row, asset_type in enumerate(ASSET_TYPES):
        for column, period in enumerate(DEFAULT_PERIODS):
            ax, transform = map_axes(fig, 2, 3, row * 3 + column + 1)
            values = read_raster(root / "results_for_slopes" / metric / f"{asset_type}_under_{scenario}_{period}_slope.tif")
            image = imshow_map(ax, values, extent, transform, cmap, norm)
            ax.set_title(f"({chr(97 + row * 3 + column)}) {asset_type}, {PERIOD_LABELS[period]}", loc="left", fontsize=12)
    cbar_ax = fig.add_axes([0.22, 0.065, 0.56, 0.026])
    colorbar = fig.colorbar(image, cax=cbar_ax, orientation="horizontal", extend=extend)
    colorbar.set_label(f"Annual {METRIC_LABELS[metric]} slope", fontsize=11)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def draw_heatmap(rows: list[dict[str, Any]], metric: str, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.5), sharex=True, sharey=True, constrained_layout=True)
    image = None
    for row, asset_type in enumerate(ASSET_TYPES):
        for column, scenario in enumerate(DEFAULT_SCENARIOS):
            ax = axes[row, column]
            selected = [
                item for item in rows
                if item["metric"] == metric and item["asset_type"] == asset_type and item["scenario"] == scenario
            ]
            years = sorted({int(item["year"]) for item in selected})
            bin_lowers = sorted({float(item["bin_lower"]) for item in selected})
            grid = np.full((len(bin_lowers), len(years)), np.nan)
            year_index = {year: index for index, year in enumerate(years)}
            bin_index = {value: index for index, value in enumerate(bin_lowers)}
            for item in selected:
                grid[bin_index[float(item["bin_lower"])]][year_index[int(item["year"])]] = float(item["grid_fraction"])
            image = ax.imshow(grid, origin="lower", aspect="auto", extent=(min(years), max(years), min(bin_lowers), max(bin_lowers)))
            _draw_year_separators(ax)
            ax.set_title(f"{asset_type}, {SCENARIO_LABELS.get(scenario, scenario.upper())}", fontsize=10)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Grid-cell fraction", shrink=0.75)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _save_formats(draw, output_dir: Path, stem: str, output_format: str, also_jpeg: bool, *args) -> list[Path]:
    formats = [normalize_figure_format(output_format)]
    if also_jpeg and "jpeg" not in formats:
        formats.append("jpeg")
    outputs = []
    for figure_format in formats:
        output_path = figure_path(output_dir, stem, figure_format)
        draw(*args, output_path=output_path)
        outputs.append(output_path)
    return outputs


def make_figures(
    root: Path,
    plot_data_dir: Path,
    output_dir: Path,
    output_format: str = "pdf",
    also_jpeg: bool = False,
    supplementary: bool = False,
) -> list[Path]:
    outputs = []
    for metric in ("rpei", "capf"):
        for scenario in DEFAULT_SCENARIOS:
            quantiles = QUANTILES if supplementary else (DEFAULT_QUANTILE,)
            for quantile in quantiles:
                outputs.extend(
                    _save_formats(
                        draw_spatial_maps,
                        output_dir,
                        f"{metric.upper()}_{scenario}_{quantile}",
                        output_format,
                        also_jpeg,
                        root,
                        metric,
                        scenario,
                        quantile,
                    )
                )
    summary_rows = read_csv_rows(plot_data_dir / "annual_spatial_summary.csv")
    model_threshold_path = plot_data_dir / "annual_model_threshold_summary.csv"
    model_threshold_rows = read_csv_rows(model_threshold_path) if model_threshold_path.exists() else None
    for scenario in DEFAULT_SCENARIOS:
        outputs.extend(
            _save_formats(
                draw_recommendation_maps,
                output_dir,
                f"Construction_recommendations_{scenario}_{DEFAULT_QUANTILE}",
                output_format,
                also_jpeg,
                root,
                scenario,
                DEFAULT_QUANTILE,
            )
        )
    outputs.extend(_save_formats(draw_violin_figure, output_dir, "grid_cell_distribution_violin", output_format, also_jpeg, root))
    outputs.extend(_save_formats(draw_annual_timeseries, output_dir, "annual_indicator_timeseries", output_format, also_jpeg, summary_rows))
    outputs.extend(
        _save_formats(
            draw_threshold_timeseries,
            output_dir,
            "annual_threshold_exceedance",
            output_format,
            also_jpeg,
            summary_rows,
            model_threshold_rows,
        )
    )
    if supplementary:
        supplementary_dir = output_dir / "supplementary"
        for metric in ("rpei", "capf"):
            for scenario in DEFAULT_SCENARIOS:
                outputs.extend(
                    _save_formats(
                        draw_slope_maps,
                        supplementary_dir,
                        f"{metric.upper()}_slope_{scenario}",
                        output_format,
                        also_jpeg,
                        root,
                        metric,
                        scenario,
                    )
                )
        heatmap_rows = read_csv_rows(plot_data_dir / "annual_distribution_heatmap.csv")
        for metric in ("rpei", "capf"):
            outputs.extend(
                _save_formats(
                    draw_heatmap,
                    supplementary_dir,
                    f"{metric.upper()}_heatmap",
                    output_format,
                    also_jpeg,
                    heatmap_rows,
                    metric,
                )
            )
    return outputs


def main() -> None:
    script_root = Path(__file__).resolve().parent
    default_root = script_root / "revision_full_period_nonstationary"
    parser = argparse.ArgumentParser(description="Plot spatial and temporal full-period nonstationary GEV figures.")
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--plot-data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--format", choices=("pdf", "jpeg", "png", "svg"), default="pdf")
    parser.add_argument("--also-jpeg", action="store_true")
    parser.add_argument("--supplementary", action="store_true")
    args = parser.parse_args()
    outputs = make_figures(
        args.root,
        args.plot_data_dir or args.root / "plot_data",
        args.output_dir or args.root / "figures",
        output_format=args.format,
        also_jpeg=args.also_jpeg,
        supplementary=args.supplementary,
    )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
