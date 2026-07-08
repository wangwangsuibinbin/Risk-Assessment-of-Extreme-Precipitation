import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plot_full_period_figures import (
    PERIOD_LABELS,
    recommendation_grid,
    recommendation_map_style,
    result_raster_path,
    robust_display_limits,
    select_annual_series,
    spatial_panel_specs,
    violin_values,
)
from plot_revision_model_sensitivity import map_style


class FullPeriodPlottingTests(unittest.TestCase):
    def test_full_period_result_path_uses_quantile_suffix(self):
        self.assertEqual(
            result_raster_path(Path("root"), "rpei", "MV", "ssp585", "2076_2100", "p75", "MODEL"),
            Path("root/results_for_rpei/f_normal/MV_under_ssp585_2076_2100_p75_MODEL.tif"),
        )

    def test_period_labels_cover_three_future_windows(self):
        self.assertEqual(
            PERIOD_LABELS,
            {
                "2026_2050": "2026-2050",
                "2051_2075": "2051-2075",
                "2076_2100": "2076-2100",
            },
        )

    def test_spatial_panel_specs_use_period_rows_and_asset_columns(self):
        self.assertEqual(
            spatial_panel_specs(),
            [
                ("2026_2050", "MV"),
                ("2026_2050", "LV"),
                ("2051_2075", "MV"),
                ("2051_2075", "LV"),
                ("2076_2100", "MV"),
                ("2076_2100", "LV"),
            ],
        )

    def test_median_map_palettes_use_stronger_high_end_colors(self):
        rpei_cmap, _rpei_norm, _rpei_levels, _rpei_extend = map_style("rpei")
        capf_cmap, _capf_norm, _capf_levels, _capf_extend = map_style("capf")
        self.assertIn("#7F0000", [color.upper() for color in rpei_cmap.colors])
        self.assertIn("#7F0000", [color.upper() for color in capf_cmap.colors])
        self.assertNotIn("#EFF6D8", [color.upper() for color in rpei_cmap.colors])

    def test_violin_groups_use_all_valid_grid_cells_without_length_weighting(self):
        values = violin_values(np.array([[0.1, 0.2], [0.8, np.nan]]))
        np.testing.assert_allclose(values, [0.1, 0.2, 0.8])

    def test_timeseries_reader_keeps_spatial_p25_p50_p75_columns(self):
        rows = [
            {
                "metric": "rpei",
                "asset_type": "MV",
                "scenario": "ssp245",
                "year": 2026,
                "spatial_p25": 0.1,
                "spatial_p50": 0.2,
                "spatial_p75": 0.3,
                "weighted_exposed_ratio": 0.4,
            }
        ]
        selected = select_annual_series(rows, "rpei", "MV", "ssp245")
        self.assertEqual(selected[0]["spatial_p25"], 0.1)
        self.assertEqual(selected[0]["spatial_p50"], 0.2)
        self.assertEqual(selected[0]["spatial_p75"], 0.3)

    def test_threshold_reader_uses_weighted_exposed_ratio(self):
        rows = [
            {
                "metric": "capf",
                "asset_type": "LV",
                "scenario": "ssp585",
                "year": 2050,
                "spatial_p25": 1.0,
                "spatial_p50": 1.2,
                "spatial_p75": 1.4,
                "weighted_exposed_ratio": 0.65,
            }
        ]
        selected = select_annual_series(rows, "capf", "LV", "ssp585")
        self.assertEqual(selected[0]["weighted_exposed_ratio"], 0.65)

    def test_violin_display_limits_do_not_let_extreme_tail_flatten_rpei_body(self):
        lower, upper = robust_display_limits([np.array([-10.0, 0.1, 0.2, 0.3, 0.4])], "rpei")
        self.assertGreater(lower, -10.0)
        self.assertLessEqual(upper, 1.0)

    def test_recommendation_grid_uses_grid_cell_rpei_and_capf_thresholds(self):
        rpei = np.array(
            [
                [0.10, 0.30, 0.10, 0.30, np.nan],
                [0.25, 0.24, 0.26, 0.20, 0.20],
            ]
        )
        capf = np.array(
            [
                [1.10, 1.10, 1.21, 1.21, 1.10],
                [1.20, 1.21, 1.2001, np.nan, 1.20],
            ]
        )

        classes = recommendation_grid(rpei, capf)

        np.testing.assert_allclose(
            classes[:, :4],
            np.array(
                [
                    [0.0, 1.0, 1.0, 2.0],
                    [1.0, 1.0, 2.0, np.nan],
                ]
            ),
            equal_nan=True,
        )
        self.assertTrue(np.isnan(classes[0, 4]))
        self.assertEqual(classes[1, 4], 0.0)

    def test_recommendation_map_style_is_categorical(self):
        cmap, norm, levels, extend = recommendation_map_style()
        self.assertEqual(levels, [-0.5, 0.5, 1.5, 2.5])
        self.assertEqual(cmap.N, 3)
        self.assertEqual(extend, "neither")
        self.assertEqual(norm.boundaries.tolist(), levels)


if __name__ == "__main__":
    unittest.main()
