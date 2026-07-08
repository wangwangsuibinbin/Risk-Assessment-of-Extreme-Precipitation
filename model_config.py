from __future__ import annotations

from pathlib import Path


MODELS = (
    "ACCESS-CM2",
    "ACCESS-ESM1-5",
    "MPI-ESM1-2-HR",
    "MRI-ESM2-0",
    "NorESM2-MM",
)

LEGACY_SCENARIO_YEARS = {
    "ssp126": ((2030, 2060), (2070, 2100)),
    "ssp245": ((2030, 2060), (2070, 2100)),
    "ssp370": ((2030, 2060), (2070, 2100)),
    "ssp585": ((2030, 2060), (2070, 2100)),
}

SCENARIOS = tuple(LEGACY_SCENARIO_YEARS)
HISTORICAL_SOURCE_YEARS = (1985, 2015)
SCENARIO_SOURCE_YEARS = (2015, 2101)
FIT_YEARS = (1985, 2101)
HISTORICAL_REFERENCE_YEARS = (1985, 2026)
FUTURE_WINDOWS = ((2026, 2051), (2051, 2076), (2076, 2101))
QUANTILES = (0.25, 0.5, 0.75)

# Preserve the original stationary comparison workflow.
HISTORICAL_YEARS = HISTORICAL_SOURCE_YEARS
SCENARIO_YEARS = LEGACY_SCENARIO_YEARS


def rx1d_model_dir(data_root: Path, model: str) -> Path:
    return data_root / f"{model}_Rx1d"


def period_label(start_year: int, end_year: int) -> str:
    return f"{start_year}{end_year}"


def inclusive_period_label(start_year: int, end_year: int) -> str:
    return f"{start_year}_{end_year - 1}"


def quantile_label(quantile: float) -> str:
    labels = {0.25: "p25", 0.5: "p50", 0.75: "p75"}
    try:
        return labels[float(quantile)]
    except KeyError as error:
        raise ValueError(f"Unsupported quantile: {quantile}") from error


def historical_reference_name(scenario: str, model: str) -> str:
    return f"historical_ref_{scenario}_1985_2025_{model}.tif"


def parameter_raster_name(scenario: str, model: str) -> str:
    return f"nonstationary_params_{scenario}_{model}.tif"


def precipitation_result_name(
    scenario: str,
    window: tuple[int, int],
    quantile: float,
    model: str,
) -> str:
    return f"{scenario}_pre_{inclusive_period_label(*window)}_{quantile_label(quantile)}_{model}.tif"


def return_period_result_name(
    scenario: str,
    window: tuple[int, int],
    quantile: float,
    model: str,
) -> str:
    return f"newRT_under_{scenario}_{inclusive_period_label(*window)}_{quantile_label(quantile)}_{model}.tif"


def indicator_result_name(
    asset_type: str,
    scenario: str,
    window: tuple[int, int],
    quantile: float,
    model: str,
) -> str:
    return f"{asset_type}_under_{scenario}_{inclusive_period_label(*window)}_{quantile_label(quantile)}_{model}.tif"


def model_result_name(asset_type: str, scenario: str, period: str, model: str) -> str:
    return f"{asset_type}_under_{scenario}_{period}_{model}.tif"


def gev_model_output_dir(output_root: Path, model: str) -> Path:
    return output_root / "results_for_gev" / "by_model" / model


def full_period_output_root(output_root: Path) -> Path:
    return output_root / "revision_full_period_nonstationary"
