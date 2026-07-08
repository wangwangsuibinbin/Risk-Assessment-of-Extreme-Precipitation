import math
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nonstationary_gev import (
    NonstationaryGEVFit,
    _gev_logpdf,
    diagnose_nonstationary_gev,
    fit_nonstationary_gev,
    summarize_return_level_quantiles,
    summarize_window_change,
)


class NonstationaryGEVTests(unittest.TestCase):
    def test_gumbel_return_level_matches_closed_form(self):
        fit = NonstationaryGEVFit(
            loc_intercept=10.0,
            loc_slope=0.0,
            log_scale_intercept=math.log(2.0),
            log_scale_slope=0.0,
            shape=0.0,
            covariate_mean=2000.0,
            covariate_std=10.0,
        )

        expected = 10.0 - 2.0 * math.log(-math.log(1.0 - 1.0 / 20.0))
        self.assertAlmostEqual(fit.return_level(20.0, 2030.0), expected)

    def test_equivalent_return_period_shortens_when_location_increases(self):
        fit = NonstationaryGEVFit(
            loc_intercept=0.0,
            loc_slope=2.0,
            log_scale_intercept=0.0,
            log_scale_slope=0.0,
            shape=0.0,
            covariate_mean=2000.0,
            covariate_std=10.0,
        )
        baseline_level = fit.return_level(20.0, 2000.0)

        future_return_period = fit.equivalent_return_period(baseline_level, 2020.0)

        self.assertLess(future_return_period, 20.0)

    def test_window_summary_uses_median_annual_values(self):
        fit = NonstationaryGEVFit(
            loc_intercept=0.0,
            loc_slope=1.0,
            log_scale_intercept=0.0,
            log_scale_slope=0.0,
            shape=0.0,
            covariate_mean=2000.0,
            covariate_std=10.0,
        )
        historical_return_levels = np.array([fit.return_level(10.0, 2000.0)])
        summary = summarize_window_change(
            fit,
            return_periods=np.array([10.0]),
            historical_return_levels=historical_return_levels,
            window_covariates=np.array([2000.0, 2010.0, 2020.0]),
        )

        annual_level_2010 = fit.return_level(10.0, 2010.0)
        annual_equivalent_2010 = fit.equivalent_return_period(historical_return_levels[0], 2010.0)

        self.assertEqual(summary.future_return_levels.shape, (3, 1))
        self.assertEqual(summary.future_equivalent_return_periods.shape, (3, 1))
        self.assertAlmostEqual(summary.future_return_levels[1, 0], annual_level_2010)
        self.assertAlmostEqual(summary.future_equivalent_return_periods[1, 0], annual_equivalent_2010)

    def test_return_level_quantiles_report_p25_p50_p75_across_years(self):
        fit = NonstationaryGEVFit(
            loc_intercept=0.0,
            loc_slope=1.0,
            log_scale_intercept=0.0,
            log_scale_slope=0.0,
            shape=0.0,
            covariate_mean=2000.0,
            covariate_std=10.0,
        )
        years = np.array([2000.0, 2010.0, 2020.0, 2030.0, 2040.0])
        summaries = summarize_return_level_quantiles(fit, np.array([10.0]), years)
        expected = np.percentile([fit.return_level(10.0, year) for year in years], [25, 50, 75])
        np.testing.assert_allclose(summaries[:, 0], expected)

    def test_parameter_vector_round_trips_fit_values(self):
        fit = NonstationaryGEVFit(
            loc_intercept=10.0,
            loc_slope=1.0,
            log_scale_intercept=2.0,
            log_scale_slope=0.1,
            shape=0.2,
            covariate_mean=2042.5,
            covariate_std=20.0,
        )
        restored = NonstationaryGEVFit.from_parameter_vector(fit.parameter_vector())
        self.assertEqual(restored, fit)

    def test_fitting_rejects_constant_covariate(self):
        fit = fit_nonstationary_gev(
            sample=np.linspace(10.0, 30.0, 20),
            covariate=np.full(20, 2000.0),
        )
        self.assertIsNone(fit)

    def test_diagnostics_report_constant_covariate_reason(self):
        diagnostic = diagnose_nonstationary_gev(
            sample=np.linspace(10.0, 30.0, 20),
            covariate=np.full(20, 2000.0),
        )

        self.assertFalse(diagnostic.success)
        self.assertEqual(diagnostic.status, "constant_covariate")
        self.assertEqual(diagnostic.sample_size, 20)
        self.assertIsNone(diagnostic.fit)

    def test_gumbel_logpdf_handles_extreme_values_without_runtime_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            log_pdf = _gev_logpdf(
                values=np.array([-1000.0]),
                location=np.array([0.0]),
                scale=np.array([1.0]),
                shape=0.0,
            )

        self.assertTrue(np.isneginf(log_pdf[0]))
        self.assertEqual(caught, [])


if __name__ == "__main__":
    unittest.main()
