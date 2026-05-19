from __future__ import annotations

from pathlib import Path


MODELS = ("ACCESS-CM2", "ACCESS-ESM1-5")

SCENARIO_YEARS = {
    "ssp126": ((2030, 2060), (2070, 2100)),
    "ssp245": ((2030, 2060), (2070, 2100)),
    "ssp370": ((2030, 2060), (2070, 2100)),
    "ssp585": ((2030, 2060), (2070, 2100)),
}

HISTORICAL_YEARS = (1985, 2015)


def rx1d_model_dir(data_root: Path, model: str) -> Path:
    return data_root / f"{model}_Rx1d"


def period_label(start_year: int, end_year: int) -> str:
    return f"{start_year}{end_year}"


def model_result_name(asset_type: str, scenario: str, period: str, model: str) -> str:
    return f"{asset_type}_under_{scenario}_{period}_{model}.tif"


def gev_model_output_dir(output_root: Path, model: str) -> Path:
    return output_root / "results_for_gev" / "by_model" / model
