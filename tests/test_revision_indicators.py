import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from indicators import (
    adaptation_indicator,
    design_return_period,
    exposed_mask,
    return_period_erosion_index,
    summarize_valid,
)
from summarize_model_sensitivity import parse_result_name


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


if __name__ == "__main__":
    unittest.main()
