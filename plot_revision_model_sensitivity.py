from __future__ import annotations

import argparse
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from raster_utils import read_raster


SCENARIO_LABELS = {
    "ssp126": "SSP1-2.6",
    "ssp245": "SSP2-4.5",
    "ssp370": "SSP3-7.0",
    "ssp585": "SSP5-8.5",
}

PERIOD_LABELS = {
    "20302060": "2030-2060",
    "20702100": "2070-2100",
}

METRIC_DIRS = {
    "rpei": "results_for_rpei",
    "capf": "results_for_capf",
}

METRIC_LABELS = {
    "rpei": "Return Period Erosion Index (RPEI)",
    "capf": "Climate-Adjusted Precipitation Factor (CAPF)",
}

ASSET_TYPES = ("MV", "LV")
DEFAULT_SCENARIOS = ("ssp245", "ssp585")
DEFAULT_PERIODS = ("20302060", "20702100")
DEFAULT_FIGURE_FORMAT = "pdf"
RESULT_FILE_RE = re.compile(
    r"^(?P<asset>MV|LV)_under_(?P<scenario>ssp\d+)_(?P<period>\d+)_(?P<model>.+)\.tif$"
)
PROBABILITY_THRESHOLDS = {
    "rpei": 0.25,
    "capf": 1.2,
}


@dataclass(frozen=True)
class PanelSpec:
    scenario: str
    period: str
    title: str


def build_panel_specs(scenarios: Iterable[str], periods: Iterable[str]) -> list[PanelSpec]:
    specs: list[PanelSpec] = []
    for scenario in scenarios:
        for period in periods:
            scenario_label = SCENARIO_LABELS.get(scenario, scenario.upper())
            period_label = PERIOD_LABELS.get(period, period)
            specs.append(PanelSpec(scenario=scenario, period=period, title=f"{scenario_label}, {period_label}"))
    return specs


def result_raster_path(
    root: Path,
    metric: str,
    asset_type: str,
    scenario: str,
    period: str,
    model: str,
) -> Path:
    metric_key = metric.lower()
    if metric_key not in METRIC_DIRS:
        raise ValueError(f"Unknown metric: {metric}")
    return (
        root
        / METRIC_DIRS[metric_key]
        / "f_normal"
        / f"{asset_type}_under_{scenario}_{period}_{model}.tif"
    )


def discover_models(
    root: Path,
    metric: str,
    asset_type: str,
    scenarios: Iterable[str] = DEFAULT_SCENARIOS,
    periods: Iterable[str] = DEFAULT_PERIODS,
) -> tuple[str, ...]:
    result_dir = root / METRIC_DIRS[metric.lower()] / "f_normal"
    scenario_set = set(scenarios)
    period_set = set(periods)
    models: set[str] = set()
    for path in result_dir.glob(f"{asset_type}_under_*.tif"):
        match = RESULT_FILE_RE.match(path.name)
        if not match:
            continue
        groups = match.groupdict()
        if groups["asset"] != asset_type:
            continue
        if groups["scenario"] not in scenario_set or groups["period"] not in period_set:
            continue
        models.add(groups["model"])
    return tuple(sorted(models))


def normalize_figure_format(output_format: str) -> str:
    figure_format = output_format.lower().lstrip(".")
    if figure_format == "jpg":
        return "jpeg"
    if figure_format not in {"pdf", "jpeg", "png", "svg"}:
        raise ValueError(f"Unsupported figure format: {output_format}")
    return figure_format


def figure_path(output_dir: Path, stem: str, output_format: str = DEFAULT_FIGURE_FORMAT) -> Path:
    return output_dir / f"{stem}.{normalize_figure_format(output_format)}"


def metric_values_from_raster(raster: np.ndarray, metric: str) -> np.ndarray:
    metric_key = metric.lower()
    values = np.asarray(raster, dtype=float)
    if metric_key == "rpei":
        if values.ndim == 3:
            if values.shape[0] < 2:
                raise ValueError("RPEI raster must include the indicator band.")
            values = values[1]
        values = values.copy()
        values[(values == -1.0) | (values < -10.0) | (values > 1.0)] = np.nan
        return values
    if metric_key == "capf":
        if values.ndim == 3:
            values = values[0]
        values = values.copy()
        values[(values == -1.0) | (values < 0.0) | (values > 10.0)] = np.nan
        return values
    raise ValueError(f"Unknown metric: {metric}")


def aggregate_model_values(
    model_values: Iterable[np.ndarray],
    statistic: str,
    threshold: float | None = None,
) -> np.ndarray:
    stack = np.stack([np.asarray(values, dtype=float) for values in model_values], axis=0)
    statistic_key = statistic.lower()
    if statistic_key == "median":
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            return np.nanmedian(stack, axis=0)
    if statistic_key == "iqr":
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            return np.nanpercentile(stack, 75, axis=0) - np.nanpercentile(stack, 25, axis=0)
    if statistic_key == "probability":
        if threshold is None:
            raise ValueError("Probability aggregation requires a threshold.")
        valid = np.isfinite(stack)
        denominator = np.sum(valid, axis=0)
        numerator = np.sum((stack > threshold) & valid, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            probability = numerator / denominator
        probability[denominator == 0] = np.nan
        return probability
    raise ValueError(f"Unknown ensemble statistic: {statistic}")


def model_difference(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_values = np.asarray(left, dtype=float)
    right_values = np.asarray(right, dtype=float)
    diff = left_values - right_values
    diff[~(np.isfinite(left_values) & np.isfinite(right_values))] = np.nan
    return diff


def raster_extent(path: Path) -> tuple[float, float, float, float]:
    try:
        import rasterio

        with rasterio.open(path) as dataset:
            bounds = dataset.bounds
        return (bounds.left, bounds.right, bounds.bottom, bounds.top)
    except ImportError:
        from osgeo import gdal

        dataset = gdal.Open(str(path))
        if dataset is None:
            raise FileNotFoundError(path)
        transform = dataset.GetGeoTransform()
        width = dataset.RasterXSize
        height = dataset.RasterYSize
        left = transform[0]
        top = transform[3]
        right = left + transform[1] * width
        bottom = top + transform[5] * height
        return (min(left, right), max(left, right), min(bottom, top), max(bottom, top))


def map_axes(fig, rows: int, cols: int, index: int):
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cf
    except ImportError:
        ax = fig.add_subplot(rows, cols, index)
        return ax, None

    projection = ccrs.PlateCarree()
    ax = fig.add_subplot(rows, cols, index, projection=projection)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    ax.add_feature(cf.COASTLINE, linewidth=0.35)
    return ax, ccrs.PlateCarree()


def imshow_map(ax, values: np.ndarray, extent, transform, cmap, norm):
    plot_values = np.asarray(values)
    plot_extent = extent
    if extent[0] >= 0.0 and extent[1] > 180.0 and plot_values.ndim >= 2:
        plot_values = np.roll(plot_values, plot_values.shape[-1] // 2, axis=-1)
        plot_extent = (-180.0, 180.0, extent[2], extent[3])
    kwargs = {}
    if transform is not None:
        kwargs["transform"] = transform
    return ax.imshow(
        plot_values,
        origin="upper",
        extent=plot_extent,
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        **kwargs,
    )


def map_style(metric: str, difference: bool = False, statistic: str = "median"):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    if difference:
        levels = [-0.6, -0.4, -0.25, -0.1, -0.05, 0.05, 0.1, 0.25, 0.4, 0.6]
        colors = [
            "#05354C",
            "#2166AC",
            "#67A9CF",
            "#D1E5F0",
            "#F7F7F7",
            "#FDDBC7",
            "#EF8A62",
            "#B2182B",
            "#67001F",
        ]
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(levels, cmap.N)
        return cmap, norm, levels, "both"

    if statistic == "probability":
        levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        colors = ["#D9EAF2", "#B3DEF1", "#EFF6D8", "#F4B96D", "#9B1C2A"]
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(levels, cmap.N)
        return cmap, norm, levels, "neither"

    if statistic == "iqr":
        if metric == "rpei":
            levels = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
        else:
            levels = [0.0, 0.03, 0.06, 0.1, 0.2, 0.35, 0.5, 1.0]
        colors = ["#F7F7F7", "#D9EAF2", "#B3DEF1", "#C7E8AD", "#F6E6A6", "#F4B96D", "#9B1C2A"]
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(levels, cmap.N)
        return cmap, norm, levels, "max"

    if metric == "rpei":
        levels = [-0.25, 0.0, 0.10, 0.25, 0.40, 0.60, 0.80, 1.00]
        colors = ["#4E9CB4", "#E6E6E6", "#F4C06A", "#F08A38", "#D9482F", "#A50F15", "#7F0000"]
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(levels, cmap.N)
        return cmap, norm, levels, "both"

    if metric == "capf":
        levels = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0]
        colors = ["#4E9CB4", "#BFD6DF", "#E6E6E6", "#F4C06A", "#E66B2E", "#A50F15", "#7F0000"]
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(levels, cmap.N)
        return cmap, norm, levels, "both"

    raise ValueError(f"Unknown metric: {metric}")


def threshold_label(threshold: float) -> str:
    return str(threshold).replace(".", "p")


def ensemble_label(metric: str, statistic: str, threshold: float | None = None) -> str:
    metric_label = METRIC_LABELS[metric]
    if statistic == "median":
        return f"Ensemble median {metric_label}"
    if statistic == "iqr":
        return f"Inter-model IQR of {metric_label}"
    if statistic == "probability":
        if threshold is None:
            raise ValueError("Probability label requires a threshold.")
        return f"Fraction of models with {metric_label} > {threshold:g}"
    raise ValueError(f"Unknown ensemble statistic: {statistic}")


def first_available_raster_path(
    root: Path,
    metric: str,
    asset_type: str,
    panels: list[PanelSpec],
    models: Iterable[str],
) -> Path:
    for panel in panels:
        for model in models:
            path = result_raster_path(root, metric, asset_type, panel.scenario, panel.period, model)
            if path.exists():
                return path
    raise FileNotFoundError(f"No raster files found for {metric} {asset_type}.")


def load_panel_model_values(
    root: Path,
    metric: str,
    asset_type: str,
    panel: PanelSpec,
    models: Iterable[str],
) -> list[np.ndarray]:
    values = []
    for model in models:
        path = result_raster_path(root, metric, asset_type, panel.scenario, panel.period, model)
        if path.exists():
            values.append(metric_values_from_raster(read_raster(path), metric))
    if not values:
        raise FileNotFoundError(f"No model rasters found for {asset_type} {metric} {panel.scenario} {panel.period}.")
    return values


def load_panel_method_difference_values(
    nonstationary_root: Path,
    stationary_root: Path,
    metric: str,
    asset_type: str,
    panel: PanelSpec,
    models: Iterable[str],
) -> list[np.ndarray]:
    values = []
    for model in models:
        nonstationary_path = result_raster_path(
            nonstationary_root,
            metric,
            asset_type,
            panel.scenario,
            panel.period,
            model,
        )
        stationary_path = result_raster_path(
            stationary_root,
            metric,
            asset_type,
            panel.scenario,
            panel.period,
            model,
        )
        if nonstationary_path.exists() and stationary_path.exists():
            nonstationary_values = metric_values_from_raster(read_raster(nonstationary_path), metric)
            stationary_values = metric_values_from_raster(read_raster(stationary_path), metric)
            values.append(model_difference(nonstationary_values, stationary_values))
    if not values:
        raise FileNotFoundError(
            f"No paired method rasters found for {asset_type} {metric} {panel.scenario} {panel.period}."
        )
    return values


def draw_ensemble_map_panels(
    root: Path,
    output_path: Path,
    metric: str,
    asset_type: str,
    panels: list[PanelSpec],
    statistic: str,
    threshold: float | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = discover_models(root, metric, asset_type, (panel.scenario for panel in panels), (panel.period for panel in panels))
    if not models:
        raise FileNotFoundError(f"No models discovered for {metric} {asset_type}.")

    first_path = first_available_raster_path(root, metric, asset_type, panels, models)
    extent = raster_extent(first_path)
    cmap, norm, _levels, extend = map_style(metric, statistic=statistic)

    plt.rcParams["font.family"] = "Times New Roman"
    fig = plt.figure(figsize=(16, 8))
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.16, top=0.88, wspace=0.04, hspace=0.20)
    image = None

    for index, panel in enumerate(panels):
        ax, transform = map_axes(fig, 2, 2, index + 1)
        panel_values = load_panel_model_values(root, metric, asset_type, panel, models)
        values = aggregate_model_values(panel_values, statistic, threshold=threshold)
        image = imshow_map(
            ax,
            values,
            extent,
            transform,
            cmap=cmap,
            norm=norm,
        )
        ax.set_title(f"({chr(97 + index)}) {panel.title}", fontsize=15, loc="left", pad=4)

    cbar_ax = fig.add_axes([0.20, 0.07, 0.60, 0.035])
    colorbar = fig.colorbar(image, cax=cbar_ax, orientation="horizontal", extend=extend)
    colorbar.set_label(ensemble_label(metric, statistic, threshold), fontsize=14)
    colorbar.ax.tick_params(labelsize=12)

    fig.suptitle(
        f"{asset_type} - {ensemble_label(metric, statistic, threshold)} (n={len(models)} GCMs)",
        fontsize=18,
        y=0.97,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def draw_ensemble_asset_comparison_panels(
    root: Path,
    output_path: Path,
    metric: str,
    panels: list[PanelSpec],
    statistic: str,
    threshold: float | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    asset_models = {
        asset_type: discover_models(
            root,
            metric,
            asset_type,
            (panel.scenario for panel in panels),
            (panel.period for panel in panels),
        )
        for asset_type in ASSET_TYPES
    }
    for asset_type, models in asset_models.items():
        if not models:
            raise FileNotFoundError(f"No models discovered for {metric} {asset_type}.")

    first_path = first_available_raster_path(root, metric, ASSET_TYPES[0], panels, asset_models[ASSET_TYPES[0]])
    extent = raster_extent(first_path)
    cmap, norm, _levels, extend = map_style(metric, statistic=statistic)

    plt.rcParams["font.family"] = "Times New Roman"
    cols = 2
    rows = len(ASSET_TYPES) * 2
    fig = plt.figure(figsize=(16, 14.2))
    fig.subplots_adjust(left=0.065, right=0.965, bottom=0.09, top=0.92, wspace=0.045, hspace=0.26)
    image = None

    for asset_index, asset_type in enumerate(ASSET_TYPES):
        models = asset_models[asset_type]
        for col_index, panel in enumerate(panels):
            row_index = asset_index * 2 + col_index // cols
            panel_index = row_index * cols + col_index % cols
            ax, transform = map_axes(fig, rows, cols, panel_index + 1)
            panel_values = load_panel_model_values(root, metric, asset_type, panel, models)
            values = aggregate_model_values(panel_values, statistic, threshold=threshold)
            image = imshow_map(ax, values, extent, transform, cmap=cmap, norm=norm)
            if asset_index == 0:
                ax.set_title(f"({chr(97 + col_index)}) {panel.title}", fontsize=14, loc="left", pad=4)
            if col_index % cols == 0:
                ax.text(
                    -0.07,
                    0.5,
                    asset_type,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=16,
                    fontweight="bold",
                )

    cbar_ax = fig.add_axes([0.20, 0.035, 0.60, 0.020])
    colorbar = fig.colorbar(image, cax=cbar_ax, orientation="horizontal", extend=extend)
    colorbar.set_label(ensemble_label(metric, statistic, threshold), fontsize=13)
    colorbar.ax.tick_params(labelsize=11)

    fig.suptitle(f"{ensemble_label(metric, statistic, threshold)} (MV and LV; n=20 GCMs)", fontsize=17, y=0.975)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def draw_method_difference_map_panels(
    nonstationary_root: Path,
    stationary_root: Path,
    output_path: Path,
    metric: str,
    asset_type: str,
    panels: list[PanelSpec],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nonstationary_models = set(
        discover_models(nonstationary_root, metric, asset_type, (panel.scenario for panel in panels), (panel.period for panel in panels))
    )
    stationary_models = set(
        discover_models(stationary_root, metric, asset_type, (panel.scenario for panel in panels), (panel.period for panel in panels))
    )
    models = tuple(sorted(nonstationary_models & stationary_models))
    if not models:
        raise FileNotFoundError(f"No paired models discovered for {metric} {asset_type}.")

    first_path = first_available_raster_path(nonstationary_root, metric, asset_type, panels, models)
    extent = raster_extent(first_path)
    cmap, norm, _levels, extend = map_style(metric, difference=True)

    plt.rcParams["font.family"] = "Times New Roman"
    fig = plt.figure(figsize=(16, 8))
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.16, top=0.88, wspace=0.04, hspace=0.20)
    image = None

    for index, panel in enumerate(panels):
        ax, transform = map_axes(fig, 2, 2, index + 1)
        panel_values = load_panel_method_difference_values(
            nonstationary_root,
            stationary_root,
            metric,
            asset_type,
            panel,
            models,
        )
        values = aggregate_model_values(panel_values, "median")
        image = imshow_map(
            ax,
            values,
            extent,
            transform,
            cmap=cmap,
            norm=norm,
        )
        ax.set_title(f"({chr(97 + index)}) {panel.title}", fontsize=15, loc="left", pad=4)

    cbar_ax = fig.add_axes([0.20, 0.07, 0.60, 0.035])
    colorbar = fig.colorbar(image, cax=cbar_ax, orientation="horizontal", extend=extend)
    colorbar.set_label(f"{METRIC_LABELS[metric]} difference (nonstationary minus stationary)", fontsize=14)
    colorbar.ax.tick_params(labelsize=12)

    fig.suptitle(
        f"{asset_type} - {METRIC_LABELS[metric]} difference (nonstationary minus stationary; n={len(models)} paired GCMs)",
        fontsize=18,
        y=0.97,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def draw_method_difference_asset_comparison_panels(
    nonstationary_root: Path,
    stationary_root: Path,
    output_path: Path,
    metric: str,
    panels: list[PanelSpec],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paired_models: dict[str, tuple[str, ...]] = {}
    for asset_type in ASSET_TYPES:
        nonstationary_models = set(
            discover_models(
                nonstationary_root,
                metric,
                asset_type,
                (panel.scenario for panel in panels),
                (panel.period for panel in panels),
            )
        )
        stationary_models = set(
            discover_models(
                stationary_root,
                metric,
                asset_type,
                (panel.scenario for panel in panels),
                (panel.period for panel in panels),
            )
        )
        models = tuple(sorted(nonstationary_models & stationary_models))
        if not models:
            raise FileNotFoundError(f"No paired models discovered for {metric} {asset_type}.")
        paired_models[asset_type] = models

    first_path = first_available_raster_path(nonstationary_root, metric, ASSET_TYPES[0], panels, paired_models[ASSET_TYPES[0]])
    extent = raster_extent(first_path)
    cmap, norm, _levels, extend = map_style(metric, difference=True)

    plt.rcParams["font.family"] = "Times New Roman"
    cols = 2
    rows = len(ASSET_TYPES) * 2
    fig = plt.figure(figsize=(16, 14.2))
    fig.subplots_adjust(left=0.065, right=0.965, bottom=0.09, top=0.92, wspace=0.045, hspace=0.26)
    image = None

    for asset_index, asset_type in enumerate(ASSET_TYPES):
        models = paired_models[asset_type]
        for col_index, panel in enumerate(panels):
            row_index = asset_index * 2 + col_index // cols
            panel_index = row_index * cols + col_index % cols
            ax, transform = map_axes(fig, rows, cols, panel_index + 1)
            panel_values = load_panel_method_difference_values(
                nonstationary_root,
                stationary_root,
                metric,
                asset_type,
                panel,
                models,
            )
            values = aggregate_model_values(panel_values, "median")
            image = imshow_map(ax, values, extent, transform, cmap=cmap, norm=norm)
            if asset_index == 0:
                ax.set_title(f"({chr(97 + col_index)}) {panel.title}", fontsize=14, loc="left", pad=4)
            if col_index % cols == 0:
                ax.text(
                    -0.07,
                    0.5,
                    asset_type,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=16,
                    fontweight="bold",
                )

    cbar_ax = fig.add_axes([0.20, 0.035, 0.60, 0.020])
    colorbar = fig.colorbar(image, cax=cbar_ax, orientation="horizontal", extend=extend)
    colorbar.set_label(f"{METRIC_LABELS[metric]} difference (nonstationary minus stationary)", fontsize=13)
    colorbar.ax.tick_params(labelsize=11)

    fig.suptitle(
        f"{METRIC_LABELS[metric]} difference (nonstationary minus stationary; MV and LV)",
        fontsize=17,
        y=0.975,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def draw_map_panels(
    root: Path,
    output_path: Path,
    metric: str,
    asset_type: str,
    panels: list[PanelSpec],
    model: str | None = None,
    difference_models: tuple[str, str] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if model is None and difference_models is None:
        raise ValueError("Either model or difference_models must be provided.")

    first_model = model or difference_models[0]
    first_path = result_raster_path(root, metric, asset_type, panels[0].scenario, panels[0].period, first_model)
    extent = raster_extent(first_path)
    cmap, norm, _levels, extend = map_style(metric, difference=difference_models is not None)

    plt.rcParams["font.family"] = "Times New Roman"
    fig = plt.figure(figsize=(16, 8))
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.16, top=0.88, wspace=0.04, hspace=0.20)
    image = None

    for index, panel in enumerate(panels):
        ax, transform = map_axes(fig, 2, 2, index + 1)

        if difference_models is None:
            path = result_raster_path(root, metric, asset_type, panel.scenario, panel.period, model)
            values = metric_values_from_raster(read_raster(path), metric)
        else:
            left_path = result_raster_path(root, metric, asset_type, panel.scenario, panel.period, difference_models[0])
            right_path = result_raster_path(root, metric, asset_type, panel.scenario, panel.period, difference_models[1])
            left_values = metric_values_from_raster(read_raster(left_path), metric)
            right_values = metric_values_from_raster(read_raster(right_path), metric)
            values = model_difference(left_values, right_values)

        image = imshow_map(
            ax,
            values,
            extent,
            transform,
            cmap=cmap,
            norm=norm,
        )
        ax.set_title(f"({chr(97 + index)}) {panel.title}", fontsize=15, loc="left", pad=4)

    cbar_ax = fig.add_axes([0.20, 0.07, 0.60, 0.035])
    label = METRIC_LABELS[metric]
    if difference_models is not None:
        label = f"{label} difference ({difference_models[0]} minus {difference_models[1]})"
    colorbar = fig.colorbar(image, cax=cbar_ax, orientation="horizontal", extend=extend)
    colorbar.set_label(label, fontsize=14)
    colorbar.ax.tick_params(labelsize=12)

    title_parts = [asset_type, METRIC_LABELS[metric]]
    if model is not None:
        title_parts.append(model)
    else:
        title_parts.append(f"{difference_models[0]} minus {difference_models[1]}")
    fig.suptitle(" - ".join(title_parts), fontsize=18, y=0.97)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def draw_summary_figure(summary_csv: Path, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    data = pd.read_csv(summary_csv)
    data = data[
        data["scenario"].isin(DEFAULT_SCENARIOS)
        & data["period"].astype(str).isin(DEFAULT_PERIODS)
        & data["asset_type"].isin(ASSET_TYPES)
    ].copy()
    data["period"] = data["period"].astype(str)
    data["panel"] = data.apply(
        lambda row: f"{SCENARIO_LABELS.get(row['scenario'], row['scenario'].upper())}\n"
        f"{PERIOD_LABELS.get(row['period'], row['period'])}",
        axis=1,
    )

    panels = [
        f"{SCENARIO_LABELS[scenario]}\n{PERIOD_LABELS[period]}"
        for scenario in DEFAULT_SCENARIOS
        for period in DEFAULT_PERIODS
    ]
    metrics = [
        ("exposed_ratio", "Exposed asset ratio", 100.0),
        ("capf_median", "Median CAPF", 1.0),
    ]

    plt.rcParams["font.family"] = "Times New Roman"
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.84, wspace=0.20, hspace=0.35)

    x = np.arange(1, len(panels) + 1)
    for col, asset_type in enumerate(ASSET_TYPES):
        asset_data = data[data["asset_type"] == asset_type]
        for row_index, (metric, label, multiplier) in enumerate(metrics):
            ax = axes[row_index, col]
            grouped_values = []
            for panel in panels:
                values = asset_data.loc[asset_data["panel"] == panel, metric].dropna().astype(float).to_numpy()
                grouped_values.append(values * multiplier)
            ax.boxplot(
                grouped_values,
                positions=x,
                widths=0.55,
                patch_artist=True,
                showmeans=True,
                boxprops={"facecolor": "#B3DEF1", "edgecolor": "black", "linewidth": 1.0},
                medianprops={"color": "#9B1C2A", "linewidth": 1.4},
                meanprops={"marker": "o", "markerfacecolor": "#F4B96D", "markeredgecolor": "black", "markersize": 4},
                whiskerprops={"color": "black", "linewidth": 1.0},
                capprops={"color": "black", "linewidth": 1.0},
            )
            for position, values in zip(x, grouped_values):
                if values.size:
                    jitter = np.linspace(-0.12, 0.12, values.size)
                    ax.scatter(position + jitter, values, s=18, color="#325D80", edgecolor="white", linewidth=0.3, zorder=3)
            ax.set_title(f"({chr(97 + row_index * 2 + col)}) {asset_type}", fontsize=14, loc="left")
            ax.set_ylabel(label if multiplier == 1.0 else f"{label} (%)", fontsize=12)
            ax.set_xticks(x)
            ax.set_xticklabels(panels, fontsize=10)
            ax.tick_params(axis="y", labelsize=10)
            for spine in ax.spines.values():
                spine.set_linewidth(1.1)

    model_count = int(data["run"].nunique())
    fig.suptitle(f"Multi-model uncertainty summary (n={model_count} GCMs)", fontsize=16, y=0.96)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def make_ensemble_figures(root: Path, output_dir: Path, output_format: str = DEFAULT_FIGURE_FORMAT) -> list[Path]:
    panels = build_panel_specs(DEFAULT_SCENARIOS, DEFAULT_PERIODS)
    output_paths: list[Path] = []
    figure_format = normalize_figure_format(output_format)

    for metric in ("rpei", "capf"):
        for asset_type in ASSET_TYPES:
            for statistic in ("median", "iqr", "probability"):
                threshold = PROBABILITY_THRESHOLDS[metric] if statistic == "probability" else None
                if statistic == "probability":
                    suffix = f"probability_gt_{threshold_label(threshold)}"
                elif statistic == "iqr":
                    suffix = "intermodel_iqr"
                else:
                    suffix = "ensemble_median"
                output_path = figure_path(output_dir, f"{metric.upper()}_{asset_type}_{suffix}", figure_format)
                draw_ensemble_map_panels(
                    root,
                    output_path,
                    metric,
                    asset_type,
                    panels,
                    statistic,
                    threshold=threshold,
                )
                output_paths.append(output_path)

    summary_csv = root / "tables" / "model_sensitivity_global_summary.csv"
    if summary_csv.exists():
        summary_path = figure_path(output_dir, "ensemble_uncertainty_summary", figure_format)
        draw_summary_figure(summary_csv, summary_path)
        output_paths.append(summary_path)
    return output_paths


def make_combined_asset_ensemble_figures(
    root: Path,
    output_dir: Path,
    output_format: str = DEFAULT_FIGURE_FORMAT,
) -> list[Path]:
    panels = build_panel_specs(DEFAULT_SCENARIOS, DEFAULT_PERIODS)
    output_paths: list[Path] = []
    figure_format = normalize_figure_format(output_format)

    for metric in ("rpei", "capf"):
        for statistic in ("median", "iqr", "probability"):
            threshold = PROBABILITY_THRESHOLDS[metric] if statistic == "probability" else None
            if statistic == "probability":
                suffix = f"probability_gt_{threshold_label(threshold)}"
            elif statistic == "iqr":
                suffix = "intermodel_iqr"
            else:
                suffix = "ensemble_median"
            output_path = figure_path(output_dir, f"{metric.upper()}_{suffix}", figure_format)
            draw_ensemble_asset_comparison_panels(
                root,
                output_path,
                metric,
                panels,
                statistic,
                threshold=threshold,
            )
            output_paths.append(output_path)

    return output_paths


def make_method_difference_figures(
    nonstationary_root: Path,
    stationary_root: Path,
    output_dir: Path,
    output_format: str = DEFAULT_FIGURE_FORMAT,
) -> list[Path]:
    panels = build_panel_specs(DEFAULT_SCENARIOS, DEFAULT_PERIODS)
    output_paths: list[Path] = []
    figure_format = normalize_figure_format(output_format)

    for metric in ("rpei", "capf"):
        for asset_type in ASSET_TYPES:
            output_path = figure_path(output_dir, f"{metric.upper()}_{asset_type}_nonstationary_minus_stationary", figure_format)
            draw_method_difference_map_panels(
                nonstationary_root,
                stationary_root,
                output_path,
                metric,
                asset_type,
                panels,
            )
            output_paths.append(output_path)
    return output_paths


def make_combined_asset_method_difference_figures(
    nonstationary_root: Path,
    stationary_root: Path,
    output_dir: Path,
    output_format: str = DEFAULT_FIGURE_FORMAT,
) -> list[Path]:
    panels = build_panel_specs(DEFAULT_SCENARIOS, DEFAULT_PERIODS)
    output_paths: list[Path] = []
    figure_format = normalize_figure_format(output_format)

    for metric in ("rpei", "capf"):
        output_path = figure_path(output_dir, f"{metric.upper()}_nonstationary_minus_stationary", figure_format)
        draw_method_difference_asset_comparison_panels(
            nonstationary_root,
            stationary_root,
            output_path,
            metric,
            panels,
        )
        output_paths.append(output_path)
    return output_paths


def summarize_method_difference_rows(
    nonstationary_root: Path,
    stationary_root: Path,
    panels: Iterable[PanelSpec] | None = None,
    metrics: Iterable[str] = ("rpei", "capf"),
    asset_types: Iterable[str] = ASSET_TYPES,
) -> list[dict[str, object]]:
    panel_list = list(panels) if panels is not None else build_panel_specs(DEFAULT_SCENARIOS, DEFAULT_PERIODS)
    rows: list[dict[str, object]] = []

    for metric in metrics:
        for asset_type in asset_types:
            nonstationary_models = set(
                discover_models(
                    nonstationary_root,
                    metric,
                    asset_type,
                    (panel.scenario for panel in panel_list),
                    (panel.period for panel in panel_list),
                )
            )
            stationary_models = set(
                discover_models(
                    stationary_root,
                    metric,
                    asset_type,
                    (panel.scenario for panel in panel_list),
                    (panel.period for panel in panel_list),
                )
            )
            models = tuple(sorted(nonstationary_models & stationary_models))
            for panel in panel_list:
                differences = load_panel_method_difference_values(
                    nonstationary_root,
                    stationary_root,
                    metric,
                    asset_type,
                    panel,
                    models,
                )
                finite_values = np.concatenate(
                    [np.asarray(values, dtype=float).ravel() for values in differences]
                )
                finite_values = finite_values[np.isfinite(finite_values)]
                if finite_values.size:
                    q25 = float(np.nanpercentile(finite_values, 25))
                    q75 = float(np.nanpercentile(finite_values, 75))
                    median = float(np.nanmedian(finite_values))
                    positive_fraction = float(np.mean(finite_values > 0.0))
                    negative_fraction = float(np.mean(finite_values < 0.0))
                    zero_fraction = float(np.mean(finite_values == 0.0))
                    mean_delta = float(np.nanmean(finite_values))
                else:
                    q25 = q75 = median = positive_fraction = negative_fraction = zero_fraction = mean_delta = np.nan
                rows.append(
                    {
                        "metric": metric,
                        "asset_type": asset_type,
                        "scenario": panel.scenario,
                        "period": panel.period,
                        "paired_model_count": len(models),
                        "valid_value_count": int(finite_values.size),
                        "median_delta": median,
                        "mean_delta": mean_delta,
                        "q25_delta": q25,
                        "q75_delta": q75,
                        "iqr_delta": q75 - q25 if np.isfinite(q25) and np.isfinite(q75) else np.nan,
                        "positive_fraction": positive_fraction,
                        "negative_fraction": negative_fraction,
                        "zero_fraction": zero_fraction,
                    }
                )
    return rows


def write_method_difference_summary(
    nonstationary_root: Path,
    stationary_root: Path,
    output_path: Path,
) -> Path:
    import pandas as pd

    rows = summarize_method_difference_rows(nonstationary_root, stationary_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def make_single_model_supplement_figures(
    root: Path, output_dir: Path, output_format: str = DEFAULT_FIGURE_FORMAT
) -> list[Path]:
    panels = build_panel_specs(DEFAULT_SCENARIOS, DEFAULT_PERIODS)
    output_paths: list[Path] = []
    figure_format = normalize_figure_format(output_format)
    supplement_dir = output_dir / "single_model_supplement"

    for metric in ("rpei", "capf"):
        for asset_type in ASSET_TYPES:
            models = discover_models(root, metric, asset_type, DEFAULT_SCENARIOS, DEFAULT_PERIODS)
            for model in models:
                output_path = figure_path(supplement_dir, f"{metric.upper()}_{asset_type}_{model}", figure_format)
                draw_map_panels(root, output_path, metric, asset_type, panels, model=model)
                output_paths.append(output_path)
    return output_paths


def make_all_figures(root: Path, output_dir: Path, output_format: str = DEFAULT_FIGURE_FORMAT) -> list[Path]:
    return make_ensemble_figures(root, output_dir, output_format)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot model sensitivity figures for manuscript revision.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent / "revision_model_sensitivity",
        help="Root folder containing revision model sensitivity outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Folder for generated figures. Defaults to <root>/figures.",
    )
    parser.add_argument(
        "--format",
        choices=("pdf", "jpeg", "jpg", "png", "svg"),
        default=DEFAULT_FIGURE_FORMAT,
        help="Output figure format. Defaults to pdf for vector submission figures.",
    )
    parser.add_argument(
        "--also-jpeg",
        action="store_true",
        help="Also generate JPEG previews next to the primary output figures.",
    )
    parser.add_argument(
        "--single-model-supplement",
        action="store_true",
        help="Also generate per-model supplementary maps. Main figures remain ensemble-first.",
    )
    parser.add_argument(
        "--stationary-root",
        type=Path,
        default=None,
        help="Stationary baseline root used to generate nonstationary-minus-stationary difference maps.",
    )
    parser.add_argument(
        "--method-difference",
        action="store_true",
        help="Generate paired nonstationary-minus-stationary method difference maps.",
    )
    parser.add_argument(
        "--method-difference-summary",
        action="store_true",
        help="Write a CSV table summarizing paired nonstationary-minus-stationary global differences.",
    )
    parser.add_argument(
        "--combined-assets",
        action="store_true",
        help="Generate MV/LV comparison figures with one shared colorbar instead of separate asset figures.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or args.root / "figures"
    if args.combined_assets:
        outputs = make_combined_asset_ensemble_figures(args.root, output_dir, args.format)
    else:
        outputs = make_ensemble_figures(args.root, output_dir, args.format)
    if args.method_difference or args.method_difference_summary:
        if args.stationary_root is None:
            raise ValueError("--method-difference/--method-difference-summary requires --stationary-root.")
    if args.method_difference:
        if args.combined_assets:
            outputs.extend(make_combined_asset_method_difference_figures(args.root, args.stationary_root, output_dir, args.format))
        else:
            outputs.extend(make_method_difference_figures(args.root, args.stationary_root, output_dir, args.format))
    if args.method_difference_summary:
        outputs.append(
            write_method_difference_summary(
                args.root,
                args.stationary_root,
                args.root / "tables" / "method_difference_global_summary.csv",
            )
        )
    if args.single_model_supplement:
        outputs.extend(make_single_model_supplement_figures(args.root, output_dir, args.format))
    if args.also_jpeg and normalize_figure_format(args.format) != "jpeg":
        if args.combined_assets:
            outputs.extend(make_combined_asset_ensemble_figures(args.root, output_dir, "jpeg"))
        else:
            outputs.extend(make_ensemble_figures(args.root, output_dir, "jpeg"))
        if args.method_difference:
            if args.stationary_root is None:
                raise ValueError("--method-difference requires --stationary-root.")
            if args.combined_assets:
                outputs.extend(make_combined_asset_method_difference_figures(args.root, args.stationary_root, output_dir, "jpeg"))
            else:
                outputs.extend(make_method_difference_figures(args.root, args.stationary_root, output_dir, "jpeg"))
        if args.single_model_supplement:
            outputs.extend(make_single_model_supplement_figures(args.root, output_dir, "jpeg"))
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
