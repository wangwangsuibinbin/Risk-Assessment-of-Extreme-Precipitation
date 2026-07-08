import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from indicators import (
    adaptation_indicator,
    design_return_period,
    equivalent_return_period_quantile_for_rpei,
    exposed_mask,
    return_period_erosion_index,
    summarize_valid,
)
from summarize_model_sensitivity import merge_rows, parse_result_name


class RevisionIndicatorTests(unittest.TestCase):
    def test_design_return_period_uses_income_group_and_asset_type(self):
        self.assertEqual(design_return_period(1, "MV"), 10.0)
        self.assertEqual(design_return_period(2, "LV"), 2.0)
        self.assertEqual(design_return_period(3, "MV"), 50.0)
        self.assertEqual(design_return_period(4, "LV"), 30.0)
        self.assertTrue(math.isnan(design_return_period(9, "MV")))

    def test_rpei_is_positive_when_future_return_period_is_eroded(self):
        result = return_period_erosion_index(future_return_period=75.0, design_return_period=100.0)
        self.assertAlmostEqual(result, 0.25)

    def test_exposure_threshold_uses_positive_rpei(self):
        rpei = np.array([0.249, 0.25, 0.5, -0.1, np.nan])
        np.testing.assert_array_equal(exposed_mask(rpei), np.array([False, True, True, False, False]))

    def test_adaptation_indicator_is_future_over_historical_precipitation(self):
        result = adaptation_indicator(future_precipitation=140.0, historical_precipitation=100.0)
        self.assertAlmostEqual(result, 1.4)

    def test_rpei_quantiles_reverse_equivalent_return_period_quantiles(self):
        self.assertEqual(equivalent_return_period_quantile_for_rpei(0.25), 0.75)
        self.assertEqual(equivalent_return_period_quantile_for_rpei(0.50), 0.50)
        self.assertEqual(equivalent_return_period_quantile_for_rpei(0.75), 0.25)

    def test_derive_for_model_reads_reversed_rpei_quantiles(self):
        import derive_revision_indicators

        reads = []

        def fake_read_raster(path):
            reads.append(Path(path).name)
            if Path(path).name == "income_group.tif":
                return np.array([[4.0]])
            if Path(path).name in {"MV.tif", "LV.tif"}:
                return np.array([[1.0]])
            return np.ones((9, 1, 1), dtype=float)

        with (
            patch.object(derive_revision_indicators, "SCENARIOS", ("ssp245",)),
            patch.object(derive_revision_indicators, "FUTURE_WINDOWS", ((2026, 2051),)),
            patch.object(derive_revision_indicators, "QUANTILES", (0.25, 0.5, 0.75)),
            patch.object(derive_revision_indicators, "read_raster", side_effect=fake_read_raster),
            patch.object(derive_revision_indicators, "write_raster_like"),
            patch.object(derive_revision_indicators, "apply_asset_indicator", return_value=np.array([[0.5]])),
        ):
            derive_revision_indicators.derive_for_model(Path("."), Path("out"), Path("ref.tif"), "MODEL")

        self.assertIn("newRT_under_ssp245_2026_2050_p75_MODEL.tif", reads)
        self.assertIn("newRT_under_ssp245_2026_2050_p50_MODEL.tif", reads)
        self.assertIn("newRT_under_ssp245_2026_2050_p25_MODEL.tif", reads)
        self.assertIn("ssp245_pre_2026_2050_p25_MODEL.tif", reads)
        self.assertIn("ssp245_pre_2026_2050_p50_MODEL.tif", reads)
        self.assertIn("ssp245_pre_2026_2050_p75_MODEL.tif", reads)

    def test_vectorized_asset_grids_match_design_band_definitions(self):
        from derive_revision_indicators import derive_asset_grids
        from indicators import RETURN_PERIODS

        income = np.array([[1.0, 4.0]])
        historical = np.ones((len(RETURN_PERIODS), 1, 2), dtype=float) * 10.0
        future_precipitation = historical * 2.0
        future_return_period = np.stack(
            [np.full((1, 2), return_period / 2.0) for return_period in RETURN_PERIODS],
            axis=0,
        )
        rpei, capf = derive_asset_grids(
            income,
            "MV",
            future_return_period,
            future_precipitation,
            historical,
        )
        np.testing.assert_allclose(rpei, [[0.5, 0.5]])
        np.testing.assert_allclose(capf, [[2.0, 2.0]])

    def test_summarize_valid_ignores_negative_one_and_nan(self):
        summary = summarize_valid(np.array([1.0, 2.0, -1.0, np.nan, 5.0]))
        self.assertEqual(summary["valid_count"], 3)
        self.assertAlmostEqual(summary["mean"], 8.0 / 3.0)
        self.assertAlmostEqual(summary["median"], 2.0)
        self.assertAlmostEqual(summary["p90"], 4.4)

    def test_summarize_valid_can_apply_indicator_bounds(self):
        summary = summarize_valid(np.array([-99.0, -0.5, 0.25, 1.0, 5.0]), lower=-1.0, upper=1.0)
        self.assertEqual(summary["valid_count"], 3)
        self.assertAlmostEqual(summary["minimum"], -0.5)
        self.assertAlmostEqual(summary["maximum"], 1.0)

    def test_parse_result_name_tracks_model_scenario_period_and_asset(self):
        parsed = parse_result_name("MV_under_ssp585_20702100_ACCESS-CM2.tif")
        self.assertEqual(parsed.asset_type, "MV")
        self.assertEqual(parsed.scenario, "ssp585")
        self.assertEqual(parsed.period, "20702100")
        self.assertEqual(parsed.run, "ACCESS-CM2")

    def test_parse_result_name_tracks_mme_aggregate_files(self):
        parsed = parse_result_name("amf_under_ssp245_20302060_mme.tif")
        self.assertEqual(parsed.asset_type, "ALL")
        self.assertEqual(parsed.scenario, "ssp245")
        self.assertEqual(parsed.period, "20302060")
        self.assertEqual(parsed.run, "mme")

    def test_parse_result_name_tracks_full_period_quantile(self):
        parsed = parse_result_name("MV_under_ssp585_2076_2100_p75_ACCESS-CM2.tif")
        self.assertEqual(parsed.asset_type, "MV")
        self.assertEqual(parsed.scenario, "ssp585")
        self.assertEqual(parsed.period, "2076_2100")
        self.assertEqual(parsed.quantile, "p75")
        self.assertEqual(parsed.run, "ACCESS-CM2")

    def test_merge_rows_keeps_quantiles_separate(self):
        rows = [
            {"run": "MODEL", "scenario": "ssp245", "period": "2026_2050", "asset_type": "MV", "quantile": "p25"},
            {"run": "MODEL", "scenario": "ssp245", "period": "2026_2050", "asset_type": "MV", "quantile": "p50"},
            {"run": "MODEL", "scenario": "ssp245", "period": "2026_2050", "asset_type": "MV", "quantile": "p75"},
        ]
        self.assertEqual(len(merge_rows(rows, [])), 3)


if __name__ == "__main__":
    unittest.main()
