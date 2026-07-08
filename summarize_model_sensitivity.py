from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from indicators import exposed_mask, summarize_valid


@dataclass(frozen=True)
class ResultName:
    asset_type: str
    scenario: str
    period: str
    run: str
    metric: str
    quantile: str = "legacy"


FULL_PERIOD_ASSET_RESULT_RE = re.compile(
    r"^(?P<asset>MV|LV)_under_(?P<scenario>ssp\d+)_(?P<period>\d{4}_\d{4})_(?P<quantile>p25|p50|p75)_(?P<run>[^.]+)\.tif$"
)
ASSET_RESULT_RE = re.compile(
    r"^(?P<asset>MV|LV)_under_(?P<scenario>ssp\d+)_(?P<period>\d+)_(?P<run>[^.]+)\.tif$"
)
ASSET_EXPOSURE_RE = re.compile(
    r"^(?P<asset>MV|LV)_(?P<metric>AE|RE)_under_(?P<scenario>ssp\d+)_(?P<period>\d+)_(?P<run>[^.]+)\.tif$"
)
AGGREGATE_RESULT_RE = re.compile(
    r"^(?P<metric>amf|AE|RE)_under_(?P<scenario>ssp\d+)_(?P<period>\d+)_(?P<run>[^.]+)\.tif$"
)


def parse_result_name(name: str) -> ResultName:
    for regex in (FULL_PERIOD_ASSET_RESULT_RE, ASSET_EXPOSURE_RE, ASSET_RESULT_RE, AGGREGATE_RESULT_RE):
        match = regex.match(name)
        if not match:
            continue
        groups = match.groupdict()
        asset = groups.get("asset") or "ALL"
        metric = groups.get("metric") or "asset"
        return ResultName(
            asset_type=asset,
            scenario=groups["scenario"],
            period=groups["period"],
            run=groups["run"],
            metric=metric,
            quantile=groups.get("quantile") or "legacy",
        )
    raise ValueError(f"Unrecognized result filename: {name}")


def read_raster(path: Path) -> np.ndarray:
    try:
        from raster_utils import read_raster as read_with_fallback

        return read_with_fallback(path)
    except Exception as raster_error:
        raise RuntimeError(f"Could not read raster {path}.") from raster_error


def iter_tif_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(p for p in path.glob("*.tif") if ".aux" not in p.name)


def summarize_rpei_file(path: Path, already_positive: bool = False) -> dict[str, Any]:
    parsed = parse_result_name(path.name)
    data = read_raster(path)
    if data.ndim != 3 or data.shape[0] < 2:
        raise ValueError(f"RPEI source must have length and return-period-change bands: {path}")

    asset_length = data[0]
    source_indicator = data[1]
    rpei = source_indicator if already_positive else -source_indicator
    rpei[source_indicator == -1] = np.nan
    rpei_summary = summarize_valid(rpei, lower=-10.0, upper=1.0)

    valid_length = np.where(
        np.isfinite(rpei) & (rpei >= -10.0) & (rpei <= 1.0) & np.isfinite(asset_length),
        asset_length,
        0.0,
    )
    exposed_length = np.where(exposed_mask(rpei), valid_length, 0.0)
    total_length = float(np.nansum(valid_length))
    exposed_total = float(np.nansum(exposed_length))
    exposed_ratio = exposed_total / total_length if total_length > 0 else np.nan

    row = {
        "run": parsed.run,
        "scenario": parsed.scenario,
        "period": parsed.period,
        "asset_type": parsed.asset_type,
        "quantile": parsed.quantile,
        "source_file": str(path),
        "rpei_valid_count": rpei_summary["valid_count"],
        "rpei_mean": rpei_summary["mean"],
        "rpei_median": rpei_summary["median"],
        "rpei_p25": rpei_summary["p25"],
        "rpei_p75": rpei_summary["p75"],
        "rpei_p90": rpei_summary["p90"],
        "exposed_length": exposed_total,
        "total_valid_length": total_length,
        "exposed_ratio": exposed_ratio,
    }
    return row


def summarize_capf_file(path: Path) -> dict[str, Any]:
    parsed = parse_result_name(path.name)
    capf = read_raster(path)
    summary = summarize_valid(capf, lower=0.0, upper=10.0)
    return {
        "run": parsed.run,
        "scenario": parsed.scenario,
        "period": parsed.period,
        "asset_type": parsed.asset_type,
        "quantile": parsed.quantile,
        "capf_source_file": str(path),
        "capf_valid_count": summary["valid_count"],
        "capf_mean": summary["mean"],
        "capf_median": summary["median"],
        "capf_p25": summary["p25"],
        "capf_p75": summary["p75"],
        "capf_p90": summary["p90"],
    }


def merge_rows(left_rows: list[dict[str, Any]], right_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    key_fields = ("run", "scenario", "period", "asset_type", "quantile")
    for row in left_rows + right_rows:
        key = tuple(str(row[field]) for field in key_fields)
        merged.setdefault(key, {field: row[field] for field in key_fields})
        merged[key].update(row)
    return [merged[key] for key in sorted(merged)]


def build_summary(root: Path) -> list[dict[str, Any]]:
    rpei_dir = root / "results_for_rpei" / "f_normal"
    legacy_rt_dir = root / "results_for_rt_change" / "f_normal"
    capf_dir = root / "results_for_capf" / "f_normal"
    legacy_capf_dir = root / "results_for_amf" / "f_normal"

    rpei_rows = [
        summarize_rpei_file(path, already_positive=True)
        for path in iter_tif_files(rpei_dir)
        if path.name.startswith(("MV_under_", "LV_under_"))
    ]
    if not rpei_rows:
        rpei_rows = [
            summarize_rpei_file(path, already_positive=False)
            for path in iter_tif_files(legacy_rt_dir)
            if path.name.startswith(("MV_under_", "LV_under_"))
        ]

    capf_rows = [
        summarize_capf_file(path)
        for path in iter_tif_files(capf_dir)
        if path.name.startswith(("MV_under_", "LV_under_", "amf_under_"))
    ]
    if not capf_rows:
        capf_rows = [
            summarize_capf_file(path)
            for path in iter_tif_files(legacy_capf_dir)
            if path.name.startswith(("MV_under_", "LV_under_", "amf_under_"))
        ]
    return merge_rows(rpei_rows, capf_rows)


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize RPEI, exposure, and CAPF outputs for manuscript revision."
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "tables" / "model_sensitivity_global_summary.csv",
    )
    args = parser.parse_args()

    rows = build_summary(args.root)
    write_csv(rows, args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
