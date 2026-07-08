import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_config import (
    FIT_YEARS,
    FUTURE_WINDOWS,
    full_period_output_root,
    HISTORICAL_REFERENCE_YEARS,
    HISTORICAL_SOURCE_YEARS,
    MODELS,
    QUANTILES,
    SCENARIO_SOURCE_YEARS,
    historical_reference_name,
    inclusive_period_label,
    indicator_result_name,
    model_result_name,
    parameter_raster_name,
    precipitation_result_name,
    quantile_label,
    return_period_result_name,
    rx1d_model_dir,
)


class ModelConfigTests(unittest.TestCase):
    def test_available_models_match_rx1d_folders(self):
        self.assertEqual(
            MODELS,
            ("ACCESS-CM2", "ACCESS-ESM1-5", "MPI-ESM1-2-HR", "MRI-ESM2-0", "NorESM2-MM"),
        )
        self.assertEqual(rx1d_model_dir(Path("D:/QQ/PhD/cmip6_split"), "ACCESS-CM2"), Path("D:/QQ/PhD/cmip6_split/ACCESS-CM2_Rx1d"))
        self.assertEqual(
            rx1d_model_dir(Path("D:/QQ/PhD/cmip6_split"), "ACCESS-ESM1-5"),
            Path("D:/QQ/PhD/cmip6_split/ACCESS-ESM1-5_Rx1d"),
        )
        self.assertEqual(
            rx1d_model_dir(Path("D:/QQ/PhD/cmip6_split"), "NorESM2-MM"),
            Path("D:/QQ/PhD/cmip6_split/NorESM2-MM_Rx1d"),
        )

    def test_model_result_name_keeps_model_suffix_for_sensitivity_summary(self):
        self.assertEqual(
            model_result_name("MV", "ssp585", "20702100", "ACCESS-ESM1-5"),
            "MV_under_ssp585_20702100_ACCESS-ESM1-5.tif",
        )

    def test_full_period_configuration_uses_inclusive_1985_to_2100_design(self):
        self.assertEqual(HISTORICAL_SOURCE_YEARS, (1985, 2015))
        self.assertEqual(SCENARIO_SOURCE_YEARS, (2015, 2101))
        self.assertEqual(FIT_YEARS, (1985, 2101))
        self.assertEqual(HISTORICAL_REFERENCE_YEARS, (1985, 2026))
        self.assertEqual(FUTURE_WINDOWS, ((2026, 2051), (2051, 2076), (2076, 2101)))
        self.assertEqual(QUANTILES, (0.25, 0.5, 0.75))
        self.assertEqual(
            full_period_output_root(Path("cmip6")),
            Path("cmip6/revision_full_period_nonstationary"),
        )

    def test_full_period_filenames_use_inclusive_years_and_quantiles(self):
        self.assertEqual(inclusive_period_label(2026, 2051), "2026_2050")
        self.assertEqual(quantile_label(0.25), "p25")
        self.assertEqual(
            historical_reference_name("ssp245", "MODEL"),
            "historical_ref_ssp245_1985_2025_MODEL.tif",
        )
        self.assertEqual(parameter_raster_name("ssp245", "MODEL"), "nonstationary_params_ssp245_MODEL.tif")
        self.assertEqual(
            precipitation_result_name("ssp245", (2026, 2051), 0.5, "MODEL"),
            "ssp245_pre_2026_2050_p50_MODEL.tif",
        )
        self.assertEqual(
            return_period_result_name("ssp245", (2026, 2051), 0.75, "MODEL"),
            "newRT_under_ssp245_2026_2050_p75_MODEL.tif",
        )
        self.assertEqual(
            indicator_result_name("MV", "ssp245", (2026, 2051), 0.25, "MODEL"),
            "MV_under_ssp245_2026_2050_p25_MODEL.tif",
        )


if __name__ == "__main__":
    unittest.main()
