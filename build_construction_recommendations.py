from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ASSET_ORDER = {"MV": 0, "LV": 1}
SCENARIO_ORDER = {"ssp126": 0, "ssp245": 1, "ssp370": 2, "ssp585": 3}
PERIOD_ORDER = {"2026_2050": 0, "2051_2075": 1, "2076_2100": 2}
SCENARIO_LABELS = {
    "ssp126": "SSP1-2.6",
    "ssp245": "SSP2-4.5",
    "ssp370": "SSP3-7.0",
    "ssp585": "SSP5-8.5",
}
PERIOD_LABELS = {
    "2026_2050": "2026-2050",
    "2051_2075": "2051-2075",
    "2076_2100": "2076-2100",
}


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _range_text(values: Iterable[float]) -> str:
    numeric = list(values)
    return f"{min(numeric):.3f}--{max(numeric):.3f}"


def classify_recommendation(
    max_exposed_ratio: float,
    max_rpei_median: float,
    max_capf_median: float,
) -> tuple[str, str]:
    rpei_trigger = max_rpei_median >= 0.25
    capf_trigger = max_capf_median > 1.2
    exposure_trigger = max_exposed_ratio >= 0.5
    high_exposure = max_exposed_ratio >= 0.85

    if rpei_trigger and (capf_trigger or high_exposure):
        return (
            "Priority local assessment",
            "Prioritize site-level hydrologic checks, drainage capacity, asset elevation, and critical-asset review before selecting adaptation options.",
        )
    if rpei_trigger or capf_trigger or exposure_trigger:
        return (
            "Local assessment recommended",
            "Review local design rainfall, drainage, elevation, waterproofing, and route-diversity needs before construction or renewal.",
        )
    return (
        "Monitor and review",
        "Maintain monitoring and review local drainage and asset condition before renewal.",
    )


def build_recommendation_rows(summary_rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in summary_rows:
        if row.get("quantile") != "p50":
            continue
        groups[(row["asset_type"], row["scenario"], row["period"])].append(row)

    recommendation_rows: list[dict[str, str]] = []
    for (asset_type, scenario, period), rows in sorted(
        groups.items(),
        key=lambda item: (
            ASSET_ORDER.get(item[0][0], 99),
            SCENARIO_ORDER.get(item[0][1], 99),
            PERIOD_ORDER.get(item[0][2], 99),
        ),
    ):
        exposed_values = [_float(row, "exposed_ratio") for row in rows]
        rpei_values = [_float(row, "rpei_median") for row in rows]
        capf_values = [_float(row, "capf_median") for row in rows]
        level, recommendation = classify_recommendation(
            max_exposed_ratio=max(exposed_values),
            max_rpei_median=max(rpei_values),
            max_capf_median=max(capf_values),
        )
        recommendation_rows.append(
            {
                "asset_type": asset_type,
                "scenario": scenario,
                "scenario_label": SCENARIO_LABELS.get(scenario, scenario.upper()),
                "period": period,
                "period_label": PERIOD_LABELS.get(period, period),
                "models": str(len(rows)),
                "exposed_ratio_range": _range_text(exposed_values),
                "rpei_median_range": _range_text(rpei_values),
                "capf_median_range": _range_text(capf_values),
                "recommendation_level": level,
                "recommendation": recommendation,
            }
        )
    return recommendation_rows


def write_recommendations(root: Path) -> Path:
    root = Path(root)
    summary_path = root / "tables" / "model_sensitivity_global_summary.csv"
    output_path = root / "tables" / "construction_recommendations.csv"
    with summary_path.open(newline="", encoding="utf-8-sig") as csv_file:
        summary_rows = list(csv.DictReader(csv_file))
    recommendation_rows = build_recommendation_rows(summary_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "asset_type",
        "scenario",
        "scenario_label",
        "period",
        "period_label",
        "models",
        "exposed_ratio_range",
        "rpei_median_range",
        "capf_median_range",
        "recommendation_level",
        "recommendation",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(recommendation_rows)
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build planning-review table from full-period indicators.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("revision_full_period_nonstationary"),
        help="Full-period result root.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_path = write_recommendations(args.root)
    print(output_path)


if __name__ == "__main__":
    main()
