import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from full_period_plot_data import (
    derive_indicator_grids_from_evaluations,
    evaluate_equivalent_return_periods,
    evaluate_return_levels,
    histogram_fractions,
    linear_slope_grid,
    summarize_spatial_values,
)
from nonstationary_gev import NonstationaryGEVFit


class FullPeriodPlotDataTests(unittest.TestCase):
    def test_evaluate_return_levels_matches_scalar_fit(self):
        params = np.array(
            [
                [[10.0]],
                [[1.0]],
                [[math.log(2.0)]],
                [[0.0]],
                [[0.0]],
                [[2000.0]],
                [[10.0]],
            ]
        )
        levels = evaluate_return_levels(params, np.array([20.0]), 2020.0)
        scalar = NonstationaryGEVFit.from_parameter_vector(params[:, 0, 0]).return_level(20.0, 2020.0)
        np.testing.assert_allclose(levels[:, 0, 0], [scalar])

    def test_evaluate_equivalent_return_periods_matches_scalar_fit(self):
        params = np.array(
            [
                [[10.0]],
                [[1.0]],
                [[math.log(2.0)]],
                [[0.0]],
                [[0.0]],
                [[2000.0]],
                [[10.0]],
            ]
        )
        fit = NonstationaryGEVFit.from_parameter_vector(params[:, 0, 0])
        historical = np.array([[[fit.return_level(20.0, 2000.0)]]])
        periods = evaluate_equivalent_return_periods(params, historical, 2020.0)
        scalar = fit.equivalent_return_period(historical[0, 0, 0], 2020.0)
        np.testing.assert_allclose(periods[:, 0, 0], [scalar])

    def test_valid_parameter_can_contain_negative_one_slope(self):
        params = np.array(
            [
                [[10.0]],
                [[-1.0]],
                [[math.log(2.0)]],
                [[0.0]],
                [[0.0]],
                [[2000.0]],
                [[10.0]],
            ]
        )
        self.assertTrue(np.isfinite(evaluate_return_levels(params, np.array([20.0]), 2020.0)[0, 0, 0]))

    def test_indicator_grids_can_reuse_precomputed_annual_evaluations(self):
        from indicators import RETURN_PERIODS

        income = np.array([[1.0, 4.0]])
        historical = np.ones((len(RETURN_PERIODS), 1, 2), dtype=float) * 10.0
        future_precipitation = historical * 2.0
        future_return_period = np.stack(
            [np.full((1, 2), return_period / 2.0) for return_period in RETURN_PERIODS],
            axis=0,
        )
        annual = derive_indicator_grids_from_evaluations(
            future_precipitation,
            future_return_period,
            historical,
            income,
            "MV",
        )
        np.testing.assert_allclose(annual["rpei"], [[0.5, 0.5]])
        np.testing.assert_allclose(annual["capf"], [[2.0, 2.0]])

    def test_spatial_summary_uses_unweighted_grid_quantiles_and_weighted_threshold_ratio(self):
        values = np.array([[0.1, 0.3], [0.5, np.nan]])
        lengths = np.array([[1.0, 2.0], [7.0, 100.0]])
        row = summarize_spatial_values(values, lengths, threshold=0.25, comparison="ge")
        self.assertAlmostEqual(row["spatial_p25"], 0.2)
        self.assertAlmostEqual(row["spatial_p50"], 0.3)
        self.assertAlmostEqual(row["spatial_p75"], 0.4)
        self.assertAlmostEqual(row["weighted_exposed_ratio"], 9.0 / 10.0)

    def test_capf_threshold_ratio_uses_strict_greater_than(self):
        values = np.array([[1.2, 1.21]])
        lengths = np.array([[3.0, 1.0]])
        row = summarize_spatial_values(values, lengths, threshold=1.2, comparison="gt")
        self.assertAlmostEqual(row["weighted_exposed_ratio"], 1.0 / 4.0)

    def test_spatial_summary_excludes_zero_length_non_infrastructure_cells(self):
        values = np.array([[0.1, 99.0], [0.5, np.nan]])
        lengths = np.array([[1.0, 0.0], [7.0, 100.0]])
        row = summarize_spatial_values(values, lengths, threshold=0.25, comparison="ge")
        self.assertAlmostEqual(row["spatial_p50"], 0.3)
        self.assertAlmostEqual(row["weighted_exposed_ratio"], 7.0 / 8.0)

    def test_linear_slope_grid_reports_per_year_change(self):
        years = np.array([2026.0, 2027.0, 2028.0])
        values = np.array([[[1.0]], [[1.2]], [[1.4]]])
        np.testing.assert_allclose(linear_slope_grid(years, values), [[0.2]])

    def test_histogram_fractions_sum_to_one_for_valid_cells(self):
        fractions = histogram_fractions(np.array([0.1, 0.2, 0.8, np.nan]), bins=np.array([0.0, 0.5, 1.0]))
        np.testing.assert_allclose(fractions, [2 / 3, 1 / 3])


if __name__ == "__main__":
    unittest.main()
