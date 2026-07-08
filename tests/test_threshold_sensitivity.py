import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_threshold_sensitivity import (
    SENSITIVITY_CONFIG,
    build_threshold_sensitivity_rows,
)


class ThresholdSensitivityTests(unittest.TestCase):
    def test_threshold_sets_cover_baseline_and_adjacent_values(self):
        self.assertEqual(SENSITIVITY_CONFIG["rpei"]["thresholds"], (0.20, 0.25, 0.30))
        self.assertEqual(SENSITIVITY_CONFIG["rpei"]["comparison"], "ge")
        self.assertEqual(SENSITIVITY_CONFIG["capf"]["thresholds"], (1.10, 1.20, 1.30))
        self.assertEqual(SENSITIVITY_CONFIG["capf"]["comparison"], "gt")

    def test_build_rows_reports_weighted_exposure_for_each_threshold(self):
        def fake_read_raster(path):
            return np.array([[1.0, 3.0]])

        def fake_discover_models(root, metric, asset_type, scenario, quantile):
            return ("M1", "M2")

        def fake_load_grid(root, metric, asset_type, scenario, period, quantile, models):
            if metric == "rpei":
                return np.array([[0.10, 0.30]])
            return np.array([[1.15, 1.35]])

        with (
            patch("build_threshold_sensitivity.ASSET_TYPES", ("MV",)),
            patch("build_threshold_sensitivity.DEFAULT_SCENARIOS", ("ssp245",)),
            patch("build_threshold_sensitivity.DEFAULT_PERIODS", ("2026_2050",)),
            patch("build_threshold_sensitivity.read_raster", side_effect=fake_read_raster),
            patch("build_threshold_sensitivity.discover_models", side_effect=fake_discover_models),
            patch("build_threshold_sensitivity._load_ensemble_grid", side_effect=fake_load_grid),
        ):
            rows = build_threshold_sensitivity_rows(Path("root"), Path("input"))

        self.assertEqual(len(rows), 6)
        by_key = {(row["metric"], row["threshold"]): row for row in rows}
        self.assertEqual(by_key[("rpei", "0.25")]["weighted_exposed_ratio"], "0.750000")
        self.assertEqual(by_key[("capf", "1.20")]["weighted_exposed_ratio"], "0.750000")
        self.assertEqual(by_key[("capf", "1.30")]["models"], "2")


if __name__ == "__main__":
    unittest.main()
