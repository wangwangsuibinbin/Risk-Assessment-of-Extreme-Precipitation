import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plot_revision_model_sensitivity import (
    aggregate_model_values,
    build_panel_specs,
    discover_models,
    figure_path,
    load_panel_method_difference_values,
    make_ensemble_figures,
    make_method_difference_figures,
    metric_values_from_raster,
    model_difference,
    result_raster_path,
    summarize_method_difference_rows,
)


class RevisionPlottingTests(unittest.TestCase):
    def test_result_raster_path_uses_revision_metric_folders(self):
        self.assertEqual(
            result_raster_path(
                Path("revision_model_sensitivity"),
                "rpei",
                "MV",
                "ssp585",
                "20702100",
                "ACCESS-ESM1-5",
            ),
            Path(
                "revision_model_sensitivity/results_for_rpei/f_normal/"
                "MV_under_ssp585_20702100_ACCESS-ESM1-5.tif"
            ),
        )

    def test_metric_values_from_raster_uses_rpei_indicator_band(self):
        raster = np.array(
            [
                [[10.0, 20.0], [30.0, 40.0]],
                [[0.1, 0.2], [0.3, -1.0]],
            ]
        )
        values = metric_values_from_raster(raster, "rpei")
        np.testing.assert_allclose(values[:2, :], [[0.1, 0.2], [0.3, np.nan]])

    def test_metric_values_from_raster_masks_invalid_capf_values(self):
        raster = np.array([[1.1, -1.0], [11.0, 0.8]])
        values = metric_values_from_raster(raster, "capf")
        self.assertTrue(np.isnan(values[0, 1]))
        self.assertTrue(np.isnan(values[1, 0]))
        self.assertEqual(values[0, 0], 1.1)
        self.assertEqual(values[1, 1], 0.8)

    def test_model_difference_keeps_only_shared_valid_cells(self):
        left = np.array([[0.6, np.nan], [0.2, 0.9]])
        right = np.array([[0.1, 0.4], [np.nan, 0.5]])
        diff = model_difference(left, right)
        np.testing.assert_allclose(diff, [[0.5, np.nan], [np.nan, 0.4]])

    def test_build_panel_specs_matches_manuscript_revision_panels(self):
        specs = build_panel_specs(("ssp245", "ssp585"), ("20302060", "20702100"))
        self.assertEqual(len(specs), 4)
        self.assertEqual(specs[0].scenario, "ssp245")
        self.assertEqual(specs[0].period, "20302060")
        self.assertEqual(specs[-1].title, "SSP5-8.5, 2070-2100")

    def test_figure_path_defaults_to_pdf_for_submission_figures(self):
        self.assertEqual(
            figure_path(Path("figures"), "RPEI_MV_ACCESS-CM2"),
            Path("figures/RPEI_MV_ACCESS-CM2.pdf"),
        )

    def test_figure_path_accepts_preview_jpeg_format(self):
        self.assertEqual(
            figure_path(Path("figures"), "RPEI_MV_ACCESS-CM2", "jpeg"),
            Path("figures/RPEI_MV_ACCESS-CM2.jpeg"),
        )

    def test_discover_models_reads_model_names_from_result_files(self):
        root = Path(self.tmpdir.name)
        result_dir = root / "results_for_rpei" / "f_normal"
        result_dir.mkdir(parents=True)
        for model in ("ACCESS-CM2", "MRI-ESM2-0"):
            (result_dir / f"MV_under_ssp245_20302060_{model}.tif").touch()
        (result_dir / "unrelated.tif").touch()

        self.assertEqual(
            discover_models(root, "rpei", "MV", ("ssp245",), ("20302060",)),
            ("ACCESS-CM2", "MRI-ESM2-0"),
        )

    def test_aggregate_model_values_returns_median_iqr_and_exceedance_probability(self):
        values = [
            np.array([[0.1, 0.4], [0.7, np.nan]]),
            np.array([[0.3, 0.8], [0.9, 0.2]]),
            np.array([[0.5, np.nan], [0.1, 0.6]]),
        ]

        np.testing.assert_allclose(
            aggregate_model_values(values, "median"),
            [[0.3, 0.6], [0.7, 0.4]],
        )
        np.testing.assert_allclose(
            aggregate_model_values(values, "iqr"),
            [[0.2, 0.2], [0.4, 0.2]],
        )
        np.testing.assert_allclose(
            aggregate_model_values(values, "probability", threshold=0.25),
            [[2 / 3, 1.0], [2 / 3, 0.5]],
        )

    def test_aggregate_model_values_handles_all_nan_cells_without_runtime_warnings(self):
        import warnings

        values = [
            np.array([[np.nan, 0.4]]),
            np.array([[np.nan, 0.8]]),
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = aggregate_model_values(values, "median")

        self.assertTrue(np.isnan(result[0, 0]))
        self.assertAlmostEqual(result[0, 1], 0.6)
        self.assertEqual(caught, [])

    def test_load_panel_method_difference_values_uses_paired_model_files(self):
        root = Path(self.tmpdir.name)
        nonstationary_root = root / "nonstationary"
        stationary_root = root / "stationary"
        panel = build_panel_specs(("ssp245",), ("20302060",))[0]
        for base in (nonstationary_root, stationary_root):
            path = result_raster_path(base, "rpei", "MV", panel.scenario, panel.period, "MODEL")
            path.parent.mkdir(parents=True)
            path.touch()

        def fake_read_raster(path):
            if "nonstationary" in str(path):
                return np.array([[[1.0]], [[0.7]]])
            return np.array([[[1.0]], [[0.2]]])

        import plot_revision_model_sensitivity
        from unittest.mock import patch

        with patch.object(plot_revision_model_sensitivity, "read_raster", side_effect=fake_read_raster):
            differences = load_panel_method_difference_values(
                nonstationary_root,
                stationary_root,
                "rpei",
                "MV",
                panel,
                ("MODEL",),
            )

        self.assertEqual(len(differences), 1)
        np.testing.assert_allclose(differences[0], [[0.5]])

    def test_make_ensemble_figures_skips_missing_summary_table(self):
        import plot_revision_model_sensitivity
        from unittest.mock import patch

        root = Path(self.tmpdir.name)
        output_dir = root / "figures"

        with (
            patch.object(plot_revision_model_sensitivity, "draw_ensemble_map_panels"),
            patch.object(plot_revision_model_sensitivity, "draw_summary_figure") as draw_summary,
        ):
            outputs = make_ensemble_figures(root, output_dir, "pdf")

        self.assertEqual(len(outputs), 12)
        self.assertFalse(any(path.name == "ensemble_uncertainty_summary.pdf" for path in outputs))
        draw_summary.assert_not_called()

    def test_make_method_difference_figures_creates_metric_asset_outputs(self):
        import plot_revision_model_sensitivity
        from unittest.mock import patch

        root = Path(self.tmpdir.name)
        output_dir = root / "figures"
        with patch.object(plot_revision_model_sensitivity, "draw_method_difference_map_panels"):
            outputs = make_method_difference_figures(root / "nonstationary", root / "stationary", output_dir, "pdf")

        self.assertEqual(len(outputs), 4)
        self.assertEqual(outputs[0], output_dir / "RPEI_MV_nonstationary_minus_stationary.pdf")
        self.assertEqual(outputs[-1], output_dir / "CAPF_LV_nonstationary_minus_stationary.pdf")

    def test_summarize_method_difference_rows_reports_global_distribution(self):
        import plot_revision_model_sensitivity
        from unittest.mock import patch

        panel = build_panel_specs(("ssp245",), ("20302060",))[0]

        def fake_discover_models(*args, **kwargs):
            return ("MODEL",)

        def fake_load_panel_method_difference_values(*args, **kwargs):
            return [np.array([[0.2, -0.1], [np.nan, 0.4]])]

        with (
            patch.object(plot_revision_model_sensitivity, "discover_models", side_effect=fake_discover_models),
            patch.object(
                plot_revision_model_sensitivity,
                "load_panel_method_difference_values",
                side_effect=fake_load_panel_method_difference_values,
            ),
        ):
            rows = summarize_method_difference_rows(
                Path("nonstationary"),
                Path("stationary"),
                panels=(panel,),
                metrics=("rpei",),
                asset_types=("MV",),
            )

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["metric"], "rpei")
        self.assertEqual(row["asset_type"], "MV")
        self.assertEqual(row["scenario"], "ssp245")
        self.assertEqual(row["period"], "20302060")
        self.assertEqual(row["paired_model_count"], 1)
        self.assertEqual(row["valid_value_count"], 3)
        self.assertAlmostEqual(row["median_delta"], 0.2)
        self.assertAlmostEqual(row["iqr_delta"], 0.25)
        self.assertAlmostEqual(row["positive_fraction"], 2 / 3)
        self.assertAlmostEqual(row["negative_fraction"], 1 / 3)

    def setUp(self):
        import tempfile

        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()


if __name__ == "__main__":
    unittest.main()
