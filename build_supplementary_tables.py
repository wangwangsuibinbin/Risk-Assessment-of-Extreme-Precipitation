from __future__ import annotations

import argparse
import csv
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from full_period_plot_data import (
    design_band_index_grid,
    design_return_period_grid,
    derive_indicator_grids_from_evaluations,
    evaluate_equivalent_return_periods,
    evaluate_return_levels,
    select_bands,
    summarize_spatial_values,
)
from indicators import RETURN_PERIODS
from model_config import MODELS, SCENARIOS, historical_reference_name, parameter_raster_name
from raster_utils import read_raster


SCENARIO_LABELS = {
    "ssp126": "SSP1-2.6",
    "ssp245": "SSP2-4.5",
    "ssp370": "SSP3-7.0",
    "ssp585": "SSP5-8.5",
}
PERIOD_LABELS = {
    "2026_2050": "2026--2050",
    "2051_2075": "2051--2075",
    "2076_2100": "2076--2100",
}
ASSET_TYPES = ("MV", "LV")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def _write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write for {output_path}")
    fieldnames = list(rows[0])
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _finite(values: list[float]) -> list[float]:
    return [float(value) for value in values if math.isfinite(float(value))]


def _range(values: list[float], digits: int = 3) -> str:
    finite = _finite(values)
    if not finite:
        return "nan--nan"
    return f"{min(finite):.{digits}f}--{max(finite):.{digits}f}"


def _format_fraction(value: float) -> str:
    if not math.isfinite(float(value)):
        return "nan"
    return f"{float(value):.3f}"


def _latex_escape(value: Any) -> str:
    text = str(value)
    return text.replace("_", r"\_")


def _latex_table(
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[Any]],
    column_spec: str,
    note: str | None = None,
) -> str:
    body = [" & ".join(_latex_escape(cell) for cell in row) + r" \\" for row in rows]
    note_block = []
    if note:
        note_block = [
            r"\par",
            r"\begin{minipage}{0.98\textwidth}",
            rf"\tablenote{{{note}}}",
            r"\end{minipage}",
        ]
    return "\n".join(
        [
            r"\par\begingroup\centering",
            r"\captionsetup{type=table}",
            rf"\captionof*{{table}}{{{caption}}}",
            r"\nopagebreak[4]",
            r"\begingroup",
            r"\supplementarytablefont",
            r"\renewcommand{\arraystretch}{0.88}",
            r"\begin{adjustbox}{max width=\textwidth}",
            rf"\begin{{tabular}}{{{column_spec}}}",
            r"\toprule",
            " & ".join(headers) + r" \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\endgroup",
            *note_block,
            r"\par\endgroup",
        ]
    )


def build_s1_full_window_summary(root: Path) -> tuple[list[dict[str, str]], list[list[str]]]:
    source_rows = _read_csv(root / "tables" / "model_sensitivity_global_summary.csv")
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in source_rows:
        if row.get("quantile") != "p50":
            continue
        key = (row["asset_type"], row["scenario"], row["period"])
        grouped.setdefault(key, []).append(row)

    csv_rows: list[dict[str, str]] = []
    latex_rows: list[list[str]] = []
    for asset_type in ASSET_TYPES:
        for scenario in SCENARIOS:
            for period in PERIOD_LABELS:
                group = grouped[(asset_type, scenario, period)]
                row = {
                    "asset_type": asset_type,
                    "scenario": scenario,
                    "period": period,
                    "models": str(len({item["run"] for item in group})),
                    "rpei_exceedance_ratio_range": _range([float(item["exposed_ratio"]) for item in group]),
                    "rpei_median_range": _range([float(item["rpei_median"]) for item in group]),
                    "capf_median_range": _range([float(item["capf_median"]) for item in group]),
                }
                csv_rows.append(row)
                latex_rows.append(
                    [
                        asset_type,
                        SCENARIO_LABELS[scenario],
                        PERIOD_LABELS[period],
                        row["models"],
                        row["rpei_exceedance_ratio_range"],
                        row["rpei_median_range"],
                        row["capf_median_range"],
                    ]
                )
    return csv_rows, latex_rows


def _asset_total_lengths(input_root: Path) -> dict[str, float]:
    totals = {}
    for asset_type in ASSET_TYPES:
        values = read_raster(input_root / f"{asset_type}.tif")
        valid = np.asarray(values, dtype=float)
        totals[asset_type] = float(np.nansum(valid[np.isfinite(valid) & (valid > 0.0)]))
    return totals


def build_s2_gev_diagnostics(root: Path, input_root: Path) -> tuple[list[dict[str, str]], list[list[str]], dict[str, float]]:
    diagnostic_rows = []
    for path in sorted((root / "results_for_gev" / "by_model").glob("*/diagnostics/nonstationary_gev_*.csv")):
        row = _read_csv(path)[0]
        candidate = float(row["candidate_cell_count"])
        success = float(row["status_success_count"])
        boundary_count = sum(float(row[field]) for field in row if field.startswith("boundary_"))
        diagnostic_rows.append(
            {
                "model": row["model"],
                "scenario": row["scenario"],
                "candidate_cell_count": row["candidate_cell_count"],
                "valid_cell_count": row["valid_cell_count"],
                "valid_cell_fraction": f"{float(row['valid_cell_fraction']):.6f}",
                "success_fraction": f"{success / candidate:.6f}" if candidate > 0 else "nan",
                "boundary_hit_fraction": f"{boundary_count / success:.6f}" if success > 0 else "nan",
                "optimization_failed_count": row["status_optimization_failed_count"],
                "nonfinite_objective_count": row["status_nonfinite_objective_count"],
                "nonfinite_output_count": row["status_nonfinite_output_count"],
            }
        )

    totals = _asset_total_lengths(input_root)
    source_rows = _read_csv(root / "tables" / "model_sensitivity_global_summary.csv")
    retained: dict[tuple[str, str, str], list[float]] = {}
    for row in source_rows:
        if row.get("quantile") != "p50":
            continue
        ratio = float(row["total_valid_length"]) / totals[row["asset_type"]]
        key = (row["asset_type"], row["scenario"], row["run"])
        retained.setdefault(key, []).append(ratio)

    summary_rows: list[dict[str, str]] = []
    latex_rows: list[list[str]] = []
    for scenario in SCENARIOS:
        group = [row for row in diagnostic_rows if row["scenario"] == scenario]
        mv_ratios = [np.median(retained[("MV", scenario, model)]) for model in MODELS]
        lv_ratios = [np.median(retained[("LV", scenario, model)]) for model in MODELS]
        row = {
            "scenario": scenario,
            "models": str(len(group)),
            "valid_cell_fraction_range": _range([float(item["valid_cell_fraction"]) for item in group]),
            "success_fraction_range": _range([float(item["success_fraction"]) for item in group]),
            "boundary_hit_fraction_range": _range([float(item["boundary_hit_fraction"]) for item in group]),
            "retained_mv_length_ratio_range": _range([float(value) for value in mv_ratios]),
            "retained_lv_length_ratio_range": _range([float(value) for value in lv_ratios]),
        }
        summary_rows.append(row)
        latex_rows.append(
            [
                SCENARIO_LABELS[scenario],
                row["models"],
                row["valid_cell_fraction_range"],
                row["success_fraction_range"],
                row["boundary_hit_fraction_range"],
                row["retained_mv_length_ratio_range"],
                row["retained_lv_length_ratio_range"],
            ]
        )

    _write_csv(diagnostic_rows, root / "tables" / "supplementary_table_s2_gev_diagnostics_by_model.csv")
    core = {
        "valid_min": min(float(row["valid_cell_fraction"]) for row in diagnostic_rows),
        "valid_max": max(float(row["valid_cell_fraction"]) for row in diagnostic_rows),
        "boundary_max": max(float(row["boundary_hit_fraction"]) for row in diagnostic_rows),
        "success_min": min(float(row["success_fraction"]) for row in diagnostic_rows),
        "success_max": max(float(row["success_fraction"]) for row in diagnostic_rows),
    }
    return summary_rows, latex_rows, core


def build_s3_reference_sensitivity(root: Path, input_root: Path) -> tuple[list[dict[str, str]], list[list[str]]]:
    income = read_raster(input_root / "data" / "income_group.tif")[:600, :]
    asset_lengths = {
        asset_type: read_raster(input_root / f"{asset_type}.tif")
        for asset_type in ASSET_TYPES
    }
    design_indices = {
        asset_type: design_band_index_grid(income, asset_type)
        for asset_type in ASSET_TYPES
    }

    by_model_rows: list[dict[str, str]] = []
    for model in MODELS:
        model_dir = root / "results_for_gev" / "by_model" / model
        for asset_type in ASSET_TYPES:
            reference_grids = []
            for scenario in SCENARIOS:
                reference = read_raster(model_dir / historical_reference_name(scenario, model))
                reference_grids.append(select_bands(reference, design_indices[asset_type]))
            stack = np.stack(reference_grids, axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                reference_median = np.nanmedian(stack, axis=0)
                spread = (np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)) / reference_median
            valid = (
                np.isfinite(spread)
                & np.isfinite(reference_median)
                & (reference_median > 0.0)
                & np.isfinite(asset_lengths[asset_type])
                & (asset_lengths[asset_type] > 0.0)
            )
            values = spread[valid]
            by_model_rows.append(
                {
                    "model": model,
                    "asset_type": asset_type,
                    "median_relative_spread": f"{float(np.percentile(values, 50)):.6f}",
                    "p75_relative_spread": f"{float(np.percentile(values, 75)):.6f}",
                    "p90_relative_spread": f"{float(np.percentile(values, 90)):.6f}",
                    "valid_grid_count": str(int(values.size)),
                }
            )

    summary_rows: list[dict[str, str]] = []
    latex_rows: list[list[str]] = []
    for asset_type in ASSET_TYPES:
        group = [row for row in by_model_rows if row["asset_type"] == asset_type]
        row = {
            "asset_type": asset_type,
            "models": str(len(group)),
            "median_relative_spread_range": _range([float(item["median_relative_spread"]) for item in group]),
            "p75_relative_spread_range": _range([float(item["p75_relative_spread"]) for item in group]),
            "p90_relative_spread_range": _range([float(item["p90_relative_spread"]) for item in group]),
        }
        summary_rows.append(row)
        latex_rows.append(
            [
                asset_type,
                row["models"],
                row["median_relative_spread_range"],
                row["p75_relative_spread_range"],
                row["p90_relative_spread_range"],
            ]
        )

    _write_csv(by_model_rows, root / "tables" / "supplementary_table_s3_reference_sensitivity_by_model.csv")
    return summary_rows, latex_rows


def build_s3b_reference_window_sensitivity(root: Path, input_root: Path) -> tuple[list[dict[str, str]], list[list[str]]]:
    scenario = "ssp585"
    period = "2076_2100"
    future_years = range(2076, 2101)
    reference_years = range(1985, 2015)

    income = read_raster(input_root / "data" / "income_group.tif")[:600, :]
    asset_lengths = {asset_type: read_raster(input_root / f"{asset_type}.tif") for asset_type in ASSET_TYPES}
    design_indices = {asset_type: design_band_index_grid(income, asset_type) for asset_type in ASSET_TYPES}
    design_periods = {asset_type: design_return_period_grid(income, asset_type) for asset_type in ASSET_TYPES}

    source_rows = _read_csv(root / "tables" / "model_sensitivity_global_summary.csv")
    main_lookup = {
        (row["run"], row["asset_type"]): row
        for row in source_rows
        if row.get("quantile") == "p50" and row["scenario"] == scenario and row["period"] == period
    }

    by_model_rows: list[dict[str, str]] = []
    for model in MODELS:
        model_dir = root / "results_for_gev" / "by_model" / model
        parameters = read_raster(model_dir / parameter_raster_name(scenario, model))
        reference_stack = [
            evaluate_return_levels(parameters, RETURN_PERIODS, float(year))
            for year in reference_years
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            historical_1985_2014 = np.nanmedian(np.stack(reference_stack, axis=0), axis=0)

        for asset_type in ASSET_TYPES:
            historical_selected = select_bands(historical_1985_2014, design_indices[asset_type])
            annual_rpei = []
            annual_capf = []
            for year in future_years:
                future_precipitation = evaluate_return_levels(parameters, RETURN_PERIODS, float(year))
                future_return_periods = evaluate_equivalent_return_periods(
                    parameters,
                    historical_1985_2014,
                    float(year),
                )
                annual = derive_indicator_grids_from_evaluations(
                    future_precipitation,
                    future_return_periods,
                    historical_1985_2014,
                    income,
                    asset_type,
                    design_indices=design_indices[asset_type],
                    design_periods=design_periods[asset_type],
                    historical_selected=historical_selected,
                )
                annual_rpei.append(annual["rpei"])
                annual_capf.append(annual["capf"])

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                rpei_p50 = np.nanpercentile(np.stack(annual_rpei, axis=0), 50, axis=0)
                capf_p50 = np.nanpercentile(np.stack(annual_capf, axis=0), 50, axis=0)
            rpei_summary = summarize_spatial_values(
                rpei_p50,
                asset_lengths[asset_type],
                threshold=0.25,
                comparison="ge",
            )
            capf_summary = summarize_spatial_values(
                capf_p50,
                asset_lengths[asset_type],
                threshold=1.2,
                comparison="gt",
            )
            main = main_lookup[(model, asset_type)]
            by_model_rows.append(
                {
                    "model": model,
                    "asset_type": asset_type,
                    "scenario": scenario,
                    "period": period,
                    "main_length_ratio": f"{float(main['exposed_ratio']):.6f}",
                    "reference_1985_2014_length_ratio": f"{float(rpei_summary['weighted_exposed_ratio']):.6f}",
                    "main_median_rpei": f"{float(main['rpei_median']):.6f}",
                    "reference_1985_2014_median_rpei": f"{float(rpei_summary['spatial_p50']):.6f}",
                    "main_median_capf": f"{float(main['capf_median']):.6f}",
                    "reference_1985_2014_median_capf": f"{float(capf_summary['spatial_p50']):.6f}",
                }
            )

    summary_rows: list[dict[str, str]] = []
    latex_rows: list[list[str]] = []
    for asset_type in ASSET_TYPES:
        group = [row for row in by_model_rows if row["asset_type"] == asset_type]
        row = {
            "asset_type": asset_type,
            "models": str(len(group)),
            "main_length_ratio_range": _range([float(item["main_length_ratio"]) for item in group]),
            "reference_1985_2014_length_ratio_range": _range(
                [float(item["reference_1985_2014_length_ratio"]) for item in group]
            ),
            "main_median_rpei_range": _range([float(item["main_median_rpei"]) for item in group]),
            "reference_1985_2014_median_rpei_range": _range(
                [float(item["reference_1985_2014_median_rpei"]) for item in group]
            ),
            "main_median_capf_range": _range([float(item["main_median_capf"]) for item in group]),
            "reference_1985_2014_median_capf_range": _range(
                [float(item["reference_1985_2014_median_capf"]) for item in group]
            ),
        }
        summary_rows.append(row)
        latex_rows.append(
            [
                asset_type,
                row["models"],
                row["main_length_ratio_range"],
                row["reference_1985_2014_length_ratio_range"],
                row["main_median_rpei_range"],
                row["reference_1985_2014_median_rpei_range"],
                row["main_median_capf_range"],
                row["reference_1985_2014_median_capf_range"],
            ]
        )

    _write_csv(
        by_model_rows,
        root / "tables" / "supplementary_table_s3b_reference_window_sensitivity_by_model.csv",
    )
    return summary_rows, latex_rows


def build_s4_threshold_sensitivity(root: Path) -> tuple[list[dict[str, str]], list[list[str]]]:
    rows = _read_csv(root / "tables" / "threshold_sensitivity.csv")
    grouped: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        key = (row["metric"], row["asset_type"], row["threshold"])
        grouped.setdefault(key, []).append(float(row["weighted_exposed_ratio"]))

    summary_rows: list[dict[str, str]] = []
    latex_rows: list[list[str]] = []
    for metric in ("rpei", "capf"):
        for asset_type in ASSET_TYPES:
            thresholds = sorted({key[2] for key in grouped if key[0] == metric and key[1] == asset_type}, key=float)
            for threshold in thresholds:
                key = (metric, asset_type, threshold)
                row = {
                    "metric": metric.upper(),
                    "asset_type": asset_type,
                    "threshold": threshold,
                    "weighted_exposed_ratio_range": _range(grouped[key]),
                }
                summary_rows.append(row)
                latex_rows.append([row["metric"], asset_type, threshold, row["weighted_exposed_ratio_range"]])
    return summary_rows, latex_rows


def build_s5_pwin(root: Path) -> tuple[list[dict[str, str]], list[list[str]]]:
    summary_path = root / "tables" / "window_exceedance_probability_summary.csv"
    rows = _read_csv(summary_path)
    latex_rows: list[list[str]] = []
    for asset_type in ASSET_TYPES:
        for scenario in SCENARIOS:
            for period in PERIOD_LABELS:
                match = [
                    row for row in rows
                    if row["asset_type"] == asset_type and row["scenario"] == scenario and row["period"] == period
                ][0]
                latex_rows.append(
                    [
                        asset_type,
                        SCENARIO_LABELS[scenario],
                        PERIOD_LABELS[period],
                        match["models"],
                        match["pwin_p50_range"],
                        match.get("pwin_ref_p50_range", "nan--nan"),
                        match.get("delta_pwin_p50_range", "nan--nan"),
                        match["pwin_gt_0p50_range"],
                        match["pwin_gt_0p75_range"],
                    ]
                )
    return rows, latex_rows


def write_supplementary_tex(
    output_path: Path,
    s1_rows: list[list[str]],
    s2_rows: list[list[str]],
    s3_rows: list[list[str]],
    s3b_rows: list[list[str]],
    s4_rows: list[list[str]],
    s5_rows: list[list[str]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sections = [
        r"\section*{Supplementary information}",
        (
            "Supplementary tables are generated from the revised five-GCM continuous "
            "nonstationary workflow. Ranges denote the minimum and maximum across the "
            "five GCMs unless stated otherwise. All supplementary tables use the same "
            "compact table font. The notes below each table define the denominator and "
            "the interpretation of the reported ranges."
        ),
        "\n".join(
            [
                r"\begin{figure}[!htbp]",
                r"\centering",
                r"\includegraphics[width=\textwidth]{Supplementary_GEV_diagnostics.pdf}",
                (
                    r"\captionof*{figure}{Supplementary Figure S1. Representative GEV goodness-of-fit "
                    r"diagnostics for six NorESM2-MM SSP5-8.5 grid cells. The top two rows show "
                    r"PIT-based Gumbel Q-Q plots. The bottom two rows show empirical return-level "
                    r"plots with stationary and nonstationary fitted curves. Delta AIC is stationary "
                    r"minus nonstationary, so positive values favour the nonstationary model. The "
                    r"source CSV also reports BIC values.}"
                ),
                r"\end{figure}",
            ]
        ),
        _latex_table(
            "Supplementary Table S1. Full three-window P50 source summaries. The length ratio is the valid mapped infrastructure-length fraction with RPEI $\\geq 0.25$.",
            "tab:supp-s1",
            ["Asset", "SSP", "Window", "Models", "Length ratio", "Median RPEI", "Median CAPF"],
            s1_rows,
            "lllllll",
            note=(
                r"Length ratio is weighted by valid mapped infrastructure length and uses the "
                r"baseline threshold RPEI $\geq 0.25$. Median RPEI and CAPF are unweighted "
                r"spatial medians across valid infrastructure grid cells. Each range is the "
                r"minimum--maximum across the five GCMs."
            ),
        ),
        _latex_table(
            "Supplementary Table S2. GEV diagnostic summary by SSP. Boundary-hit fractions are calculated among successful fits. Retained-length ratios use the valid infrastructure length retained by the P50 outputs.",
            "tab:supp-s2",
            ["SSP", "Models", "Valid cells", "Successful fits", "Boundary hits", "MV retained", "LV retained"],
            s2_rows,
            "lllllll",
            note=(
                r"Valid cells are accepted GEV parameter sets divided by the 600 by 1440 project "
                r"candidate grid cells. Retained MV and LV values are the fractions of mapped "
                r"infrastructure length that remain in valid fitted cells."
            ),
        ),
        _latex_table(
            "Supplementary Table S3. Sensitivity of the 1985--2025 near-current reference to SSP-specific continuous fits. Values are grid-cell relative spreads across the four SSP-specific reference rasters for the same GCM.",
            "tab:supp-s3",
            ["Asset", "Models", "Median spread", "P75 spread", "P90 spread"],
            s3_rows,
            "lllll",
            note=(
                r"Spread is computed across the four SSP-specific near-current reference rasters "
                r"within each GCM and then summarized over valid infrastructure grid cells. The "
                r"table reports the five-GCM range of those spatial summaries."
            ),
        ),
        _latex_table(
            "Supplementary Table S3b. Reference-window sensitivity for SSP5-8.5 in 2076--2100.",
            "tab:supp-s3b",
            [
                "Asset",
                "Models",
                "Main length ratio",
                "1985--2014 length ratio",
                "Main RPEI",
                "1985--2014 RPEI",
                "Main CAPF",
                "1985--2014 CAPF",
            ],
            s3b_rows,
            "llllllll",
            note=(
                r"Main values use the 1985--2025 reference. Sensitivity values use a 1985--2014 "
                r"reference with the same fit, window, threshold, and five-GCM summary structure."
            ),
        ),
        _latex_table(
            "Supplementary Table S4. Threshold-sensitivity summary. This is a compact range table; each range spans all SSPs and all three future windows.",
            "tab:supp-s4",
            ["Metric", "Asset", "Threshold", "Length-ratio range"],
            s4_rows,
            "llll",
            note=(
                r"Length-ratio ranges are weighted by valid mapped infrastructure length. Because "
                r"this is a compact screening table, each range pools all four SSPs and all three "
                r"future windows for the listed metric, asset class, and threshold."
            ),
        ),
        _latex_table(
            "Supplementary Table S5. Window exceedance probability of the reference design event. Length ratios are weighted by valid mapped infrastructure length.",
            "tab:supp-s5",
            [
                "Asset",
                "SSP",
                "Window",
                "Models",
                "Median $P^{\\mathrm{win}}$",
                "$P^{\\mathrm{win}}_{\\mathrm{ref}}$",
                "$\\Delta P^{\\mathrm{win}}$",
                "$P^{\\mathrm{win}}>0.50$",
                "$P^{\\mathrm{win}}>0.75$",
            ],
            s5_rows,
            "lllllllll",
            note=(
                r"$P^{\mathrm{win}}$ is the fitted 25-year cumulative exceedance probability of "
                r"the reference design event. $P^{\mathrm{win}}_{\mathrm{ref}}=1-(1-1/T^d)^{25}$ "
                r"is the stationary design-period benchmark, and $\Delta P^{\mathrm{win}}$ is "
                r"the difference between the fitted value and that benchmark."
            ),
        ),
    ]
    output_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def build_all(root: Path, input_root: Path, paper_source: Path) -> dict[str, Any]:
    s1_csv, s1_tex = build_s1_full_window_summary(root)
    s2_csv, s2_tex, diagnostic_core = build_s2_gev_diagnostics(root, input_root)
    s3_csv, s3_tex = build_s3_reference_sensitivity(root, input_root)
    s3b_csv, s3b_tex = build_s3b_reference_window_sensitivity(root, input_root)
    s4_csv, s4_tex = build_s4_threshold_sensitivity(root)
    s5_csv, s5_tex = build_s5_pwin(root)

    _write_csv(s1_csv, root / "tables" / "supplementary_table_s1_full_p50_summary.csv")
    _write_csv(s2_csv, root / "tables" / "supplementary_table_s2_gev_diagnostics_summary.csv")
    _write_csv(s3_csv, root / "tables" / "supplementary_table_s3_reference_sensitivity_summary.csv")
    _write_csv(s3b_csv, root / "tables" / "supplementary_table_s3b_reference_window_sensitivity_summary.csv")
    _write_csv(s4_csv, root / "tables" / "supplementary_table_s4_threshold_sensitivity_compact.csv")
    _write_csv(s5_csv, root / "tables" / "supplementary_table_s5_window_exceedance_probability_summary.csv")
    write_supplementary_tex(
        paper_source / "supplementary_tables.tex",
        s1_tex,
        s2_tex,
        s3_tex,
        s3b_tex,
        s4_tex,
        s5_tex,
    )
    return {"diagnostic_core": diagnostic_core}


def main() -> None:
    script_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build supplementary tables for the revised manuscript.")
    parser.add_argument("--root", type=Path, default=script_root / "revision_full_period_nonstationary")
    parser.add_argument("--input-root", type=Path, default=script_root)
    parser.add_argument("--paper-source", type=Path, default=script_root.parent / "PaperShell" / "Source")
    args = parser.parse_args()
    result = build_all(args.root, args.input_root, args.paper_source)
    print(result)


if __name__ == "__main__":
    main()
