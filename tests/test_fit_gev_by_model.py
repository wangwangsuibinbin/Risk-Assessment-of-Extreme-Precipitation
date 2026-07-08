import inspect
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fit_gev_by_model
from fit_gev_by_model import (
    build_arg_parser,
    fit_gev_at_point,
    full_period_output_layout,
    full_period_outputs_exist,
    fit_model,
    scenario_year_arrays,
    scenario_year_bounds,
    scenario_outputs_exist,
)


class FitGevByModelTests(unittest.TestCase):
    def test_parser_defaults_to_stationary_method(self):
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.method, "stationary")

    def test_parser_accepts_nonstationary_method(self):
        args = build_arg_parser().parse_args(["--method", "nonstationary"])
        self.assertEqual(args.method, "nonstationary")

    def test_parser_accepts_scenario_filter(self):
        args = build_arg_parser().parse_args(["--scenario", "ssp370", "--scenario", "ssp585"])
        self.assertEqual(args.scenario, ["ssp370", "ssp585"])

    def test_parser_accepts_nonstationary_worker_count(self):
        args = build_arg_parser().parse_args(["--workers", "8"])
        self.assertEqual(args.workers, 8)

    def test_scenario_year_bounds_cover_all_configured_windows(self):
        bounds = scenario_year_bounds(
            {
                "ssp245": ((2030, 2060), (2070, 2100)),
                "ssp585": ((2035, 2045),),
            },
            "ssp245",
        )
        self.assertEqual(bounds, (2030, 2100))

    def test_scenario_year_arrays_preserve_gaps_between_windows(self):
        all_years, windows = scenario_year_arrays(((2030, 2032), (2070, 2072)))

        np.testing.assert_array_equal(all_years, np.array([2030.0, 2031.0, 2070.0, 2071.0]))
        self.assertEqual(len(windows), 2)
        np.testing.assert_array_equal(windows[0], np.array([2030.0, 2031.0]))
        np.testing.assert_array_equal(windows[1], np.array([2070.0, 2071.0]))

    def test_scenario_outputs_exist_requires_precipitation_and_return_period_files(self):
        root = Path(self.tmpdir.name)
        output_dir = root / "by_model" / "MODEL"
        output_dir.mkdir(parents=True)
        for period in ("20302060", "20702100"):
            (output_dir / f"ssp245pre{period}_MODEL.tif").touch()
            (output_dir / f"newRT_under_ssp245_{period}_MODEL.tif").touch()

        self.assertTrue(scenario_outputs_exist(output_dir, "MODEL", "ssp245", ((2030, 2060), (2070, 2100))))
        (output_dir / "newRT_under_ssp245_20702100_MODEL.tif").unlink()
        self.assertFalse(scenario_outputs_exist(output_dir, "MODEL", "ssp245", ((2030, 2060), (2070, 2100))))

    def test_list_year_files_requires_every_requested_year_when_strict(self):
        folder = Path(self.tmpdir.name) / "MODEL_Rx1d" / "historical"
        folder.mkdir(parents=True)
        (folder / "rx1d_1985.tif").touch()
        (folder / "rx1d_1987.tif").touch()

        with self.assertRaisesRegex(FileNotFoundError, "Missing years.*1986"):
            fit_gev_by_model.list_year_files(folder, 1985, 1988, require_complete=True)

    def test_read_continuous_scenario_rx1d_joins_historical_and_ssp_years_in_order(self):
        calls = []

        def fake_read_model_rx1d(
            data_root,
            model,
            scenario,
            start_year,
            end_year,
            sort_values=True,
            require_complete=False,
        ):
            calls.append((scenario, start_year, end_year, sort_values, require_complete))
            if scenario == "historical":
                return np.array([[[1.0]], [[2.0]]])
            return np.array([[[3.0]], [[4.0]], [[5.0]]])

        with (
            patch.object(fit_gev_by_model, "HISTORICAL_SOURCE_YEARS", (1985, 1987)),
            patch.object(fit_gev_by_model, "SCENARIO_SOURCE_YEARS", (1987, 1990)),
            patch.object(fit_gev_by_model, "FIT_YEARS", (1985, 1990)),
            patch.object(fit_gev_by_model, "read_model_rx1d", side_effect=fake_read_model_rx1d),
        ):
            years, values = fit_gev_by_model.read_continuous_scenario_rx1d(Path("."), "MODEL", "ssp245")

        np.testing.assert_array_equal(years, np.arange(1985.0, 1990.0))
        np.testing.assert_array_equal(values[:, 0, 0], np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        self.assertEqual(
            calls,
            [
                ("historical", 1985, 1987, False, True),
                ("ssp245", 1987, 1990, False, True),
            ],
        )

    def test_full_period_output_layout_contains_params_reference_and_window_quantiles(self):
        layout = full_period_output_layout(
            return_period_count=2,
            windows=((2026, 2051),),
            quantiles=(0.25, 0.5, 0.75),
        )
        self.assertEqual(layout["parameters"], slice(0, 7))
        self.assertEqual(layout["historical_reference"], slice(7, 9))
        self.assertEqual(layout[("precipitation", (2026, 2051), 0.25)], slice(9, 11))
        self.assertEqual(layout[("return_period", (2026, 2051), 0.75)], slice(19, 21))

    def test_full_period_outputs_exist_requires_reference_parameters_and_all_quantiles(self):
        output_dir = Path(self.tmpdir.name)
        expected = [
            "nonstationary_params_ssp245_MODEL.tif",
            "historical_ref_ssp245_1985_2025_MODEL.tif",
            "ssp245_pre_2026_2050_p25_MODEL.tif",
            "ssp245_pre_2026_2050_p50_MODEL.tif",
            "ssp245_pre_2026_2050_p75_MODEL.tif",
            "newRT_under_ssp245_2026_2050_p25_MODEL.tif",
            "newRT_under_ssp245_2026_2050_p50_MODEL.tif",
            "newRT_under_ssp245_2026_2050_p75_MODEL.tif",
        ]
        for name in expected:
            (output_dir / name).touch()

        self.assertTrue(full_period_outputs_exist(output_dir, "MODEL", "ssp245", ((2026, 2051),), (0.25, 0.5, 0.75)))
        (output_dir / "ssp245_pre_2026_2050_p75_MODEL.tif").unlink()
        self.assertFalse(full_period_outputs_exist(output_dir, "MODEL", "ssp245", ((2026, 2051),), (0.25, 0.5, 0.75)))

    def test_fit_model_accepts_method_argument(self):
        signature = inspect.signature(fit_model)
        self.assertIn("method", signature.parameters)
        self.assertEqual(signature.parameters["method"].default, "stationary")

    def test_nonstationary_model_writes_ssp_specific_reference_parameters_and_three_quantiles(self):
        written = []
        years = np.arange(1985.0, 2101.0)
        values = np.ones((years.size, 1, 1), dtype=float)
        bands = np.arange(15.0).reshape(15, 1, 1)
        summary = {
            "candidate_cell_count": 1,
            "valid_cell_count": 1,
            "valid_cell_fraction": 1.0,
        }

        with (
            patch.object(fit_gev_by_model, "SCENARIOS", ("ssp245",)),
            patch.object(fit_gev_by_model, "FUTURE_WINDOWS", ((2026, 2051),)),
            patch.object(fit_gev_by_model, "QUANTILES", (0.25, 0.5, 0.75)),
            patch.object(fit_gev_by_model, "RETURN_PERIODS", np.array([10.0])),
            patch.object(fit_gev_by_model, "read_continuous_scenario_rx1d", return_value=(years, values)),
            patch.object(fit_gev_by_model, "apply_full_period_pointwise_with_diagnostics", return_value=(bands, summary)),
            patch.object(fit_gev_by_model, "write_raster", side_effect=lambda array, ref, path: written.append(path.name)),
        ):
            fit_gev_by_model.fit_nonstationary_model(
                Path("."),
                Path(self.tmpdir.name),
                Path("ref.tif"),
                "MODEL",
            )

        self.assertIn("nonstationary_params_ssp245_MODEL.tif", written)
        self.assertIn("historical_ref_ssp245_1985_2025_MODEL.tif", written)
        self.assertIn("ssp245_pre_2026_2050_p25_MODEL.tif", written)
        self.assertIn("ssp245_pre_2026_2050_p50_MODEL.tif", written)
        self.assertIn("ssp245_pre_2026_2050_p75_MODEL.tif", written)
        self.assertIn("newRT_under_ssp245_2026_2050_p75_MODEL.tif", written)

    def test_nonstationary_model_writes_diagnostic_summary(self):
        years = np.arange(1985.0, 2101.0)
        values = np.ones((years.size, 1, 1), dtype=float)
        bands = np.arange(15.0).reshape(15, 1, 1)
        summary = {
            "candidate_cell_count": 1,
            "valid_cell_count": 0,
            "valid_cell_fraction": 0.0,
            "status_too_few_values_count": 1,
        }
        output_root = Path(self.tmpdir.name)
        with (
            patch.object(fit_gev_by_model, "SCENARIOS", ("ssp245",)),
            patch.object(fit_gev_by_model, "FUTURE_WINDOWS", ((2026, 2051),)),
            patch.object(fit_gev_by_model, "QUANTILES", (0.25, 0.5, 0.75)),
            patch.object(fit_gev_by_model, "RETURN_PERIODS", np.array([10.0])),
            patch.object(fit_gev_by_model, "read_continuous_scenario_rx1d", return_value=(years, values)),
            patch.object(fit_gev_by_model, "apply_full_period_pointwise_with_diagnostics", return_value=(bands, summary)),
            patch.object(fit_gev_by_model, "write_raster"),
        ):
            fit_gev_by_model.fit_nonstationary_model(Path("."), output_root, Path("ref.tif"), "MODEL")

        diagnostic_path = (
            output_root
            / "revision_full_period_nonstationary"
            / "results_for_gev"
            / "by_model"
            / "MODEL"
            / "diagnostics"
            / "nonstationary_gev_MODEL_ssp245.csv"
        )
        self.assertTrue(diagnostic_path.exists())
        contents = diagnostic_path.read_text(encoding="utf-8")
        self.assertIn("valid_cell_fraction", contents)
        self.assertIn("status_too_few_values_count", contents)

    def test_fit_gev_at_point_falls_back_to_scipy_when_lmoments_is_unavailable(self):
        with (
            patch.object(fit_gev_by_model, "RETURN_PERIODS", np.array([2.0, 10.0])),
            patch.object(fit_gev_by_model, "_lmoments_gev", side_effect=ImportError("missing lmoments")),
            patch.object(fit_gev_by_model.stats.genextreme, "fit", return_value=(0.0, 10.0, 2.0)),
            patch.object(fit_gev_by_model.stats.genextreme, "ppf", return_value=np.array([11.0, 15.0])),
            patch.object(fit_gev_by_model.stats, "kstest", return_value=(0.1, 0.5)),
        ):
            fitted = fit_gev_at_point(np.linspace(8.0, 16.0, 30))

        np.testing.assert_allclose(fitted, [11.0, 15.0])

    def setUp(self):
        import tempfile

        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()


if __name__ == "__main__":
    unittest.main()
