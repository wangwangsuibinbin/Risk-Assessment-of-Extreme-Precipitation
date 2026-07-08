import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_construction_recommendations import (
    classify_recommendation,
    build_recommendation_rows,
    write_recommendations,
)


class ConstructionRecommendationTests(unittest.TestCase):
    def test_classification_uses_original_indicator_thresholds(self):
        self.assertEqual(
            classify_recommendation(max_exposed_ratio=0.4, max_rpei_median=0.2, max_capf_median=1.1),
            ("Monitor and review", "Maintain monitoring and review local drainage and asset condition before renewal."),
        )
        self.assertEqual(
            classify_recommendation(max_exposed_ratio=0.6, max_rpei_median=0.2, max_capf_median=1.1)[0],
            "Local assessment recommended",
        )
        self.assertEqual(
            classify_recommendation(max_exposed_ratio=0.7, max_rpei_median=0.3, max_capf_median=1.25)[0],
            "Priority local assessment",
        )
        self.assertEqual(
            classify_recommendation(max_exposed_ratio=0.86, max_rpei_median=0.3, max_capf_median=1.1)[0],
            "Priority local assessment",
        )

    def test_build_recommendation_rows_groups_models_and_keeps_ranges(self):
        rows = [
            {
                "asset_type": "MV",
                "scenario": "ssp245",
                "period": "2026_2050",
                "quantile": "p50",
                "exposed_ratio": "0.55",
                "rpei_median": "0.22",
                "capf_median": "1.10",
            },
            {
                "asset_type": "MV",
                "scenario": "ssp245",
                "period": "2026_2050",
                "quantile": "p50",
                "exposed_ratio": "0.65",
                "rpei_median": "0.27",
                "capf_median": "1.11",
            },
            {
                "asset_type": "MV",
                "scenario": "ssp245",
                "period": "2026_2050",
                "quantile": "p75",
                "exposed_ratio": "0.99",
                "rpei_median": "0.99",
                "capf_median": "1.99",
            },
        ]
        recommendations = build_recommendation_rows(rows)
        self.assertEqual(len(recommendations), 1)
        self.assertEqual(recommendations[0]["recommendation_level"], "Local assessment recommended")
        self.assertEqual(recommendations[0]["exposed_ratio_range"], "0.550--0.650")
        self.assertEqual(recommendations[0]["rpei_median_range"], "0.220--0.270")
        self.assertEqual(recommendations[0]["capf_median_range"], "1.100--1.110")

    def test_write_recommendations_creates_csv_under_tables(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tables = root / "tables"
            tables.mkdir()
            summary = tables / "model_sensitivity_global_summary.csv"
            with summary.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "asset_type",
                        "scenario",
                        "period",
                        "quantile",
                        "exposed_ratio",
                        "rpei_median",
                        "capf_median",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "asset_type": "LV",
                        "scenario": "ssp585",
                        "period": "2076_2100",
                        "quantile": "p50",
                        "exposed_ratio": "0.9",
                        "rpei_median": "0.5",
                        "capf_median": "1.3",
                    }
                )
            output = write_recommendations(root)
            self.assertEqual(output, tables / "construction_recommendations.csv")
            with output.open(newline="", encoding="utf-8") as csv_file:
                written = list(csv.DictReader(csv_file))
            self.assertEqual(written[0]["recommendation_level"], "Priority local assessment")


if __name__ == "__main__":
    unittest.main()
