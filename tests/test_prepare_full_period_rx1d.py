import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prepare_full_period_rx1d import (
    ensure_rx1d_outputs_complete,
    expected_rx1d_files,
    missing_rx1d_outputs,
    nc_source_path,
    required_year_ranges,
    rx1d_output_path,
)


class PrepareFullPeriodRx1dTests(unittest.TestCase):
    def test_required_year_ranges_cover_continuous_fit_sources(self):
        self.assertEqual(required_year_ranges(("ssp245",)), (("historical", 1985, 2015), ("ssp245", 2015, 2101)))

    def test_source_and_output_names_match_existing_layout(self):
        root = Path("D:/QQ/PhD/cmip6_split")
        self.assertEqual(
            nc_source_path(root, "ACCESS-CM2", "ssp245", 2015),
            root / "ACCESS-CM2" / "pr_day_ACCESS-CM2_ssp245_r1i1p1f1_gn_2015.nc",
        )
        self.assertEqual(
            rx1d_output_path(root, "ACCESS-CM2", "ssp245", 2015),
            root / "ACCESS-CM2_Rx1d" / "ssp245" / "pr_day_ACCESS-CM2_ssp245_r1i1p1f1_gn_2015.tif",
        )

    def test_expected_rx1d_files_cover_historical_and_selected_scenario(self):
        root = Path("D:/QQ/PhD/cmip6_split")
        files = expected_rx1d_files(root, "ACCESS-CM2", ("ssp245",))
        self.assertEqual(len(files), 116)
        self.assertEqual(
            files[0],
            root / "ACCESS-CM2_Rx1d" / "historical" / "pr_day_ACCESS-CM2_historical_r1i1p1f1_gn_1985.tif",
        )
        self.assertEqual(
            files[-1],
            root / "ACCESS-CM2_Rx1d" / "ssp245" / "pr_day_ACCESS-CM2_ssp245_r1i1p1f1_gn_2100.tif",
        )

    def test_missing_rx1d_outputs_reports_missing_years(self):
        root = Path(self.tmpdir.name)
        first = rx1d_output_path(root, "MODEL", "historical", 1985)
        first.parent.mkdir(parents=True)
        first.touch()
        missing = missing_rx1d_outputs(root, "MODEL", ("ssp245",))
        self.assertIn(rx1d_output_path(root, "MODEL", "historical", 1986), missing)
        self.assertIn(rx1d_output_path(root, "MODEL", "ssp245", 2100), missing)

    def test_ensure_rx1d_outputs_complete_raises_when_outputs_are_missing(self):
        root = Path(self.tmpdir.name)
        with self.assertRaisesRegex(FileNotFoundError, "Missing .* Rx1d output files"):
            ensure_rx1d_outputs_complete(root, "MODEL", ("ssp245",))

    def setUp(self):
        import tempfile

        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()


if __name__ == "__main__":
    unittest.main()
