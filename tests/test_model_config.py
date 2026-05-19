import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_config import (
    MODELS,
    model_result_name,
    rx1d_model_dir,
)


class ModelConfigTests(unittest.TestCase):
    def test_available_models_match_rx1d_folders(self):
        self.assertEqual(MODELS, ("ACCESS-CM2", "ACCESS-ESM1-5"))
        self.assertEqual(rx1d_model_dir(Path("D:/QQ/PhD/cmip6_split"), "ACCESS-CM2"), Path("D:/QQ/PhD/cmip6_split/ACCESS-CM2_Rx1d"))
        self.assertEqual(
            rx1d_model_dir(Path("D:/QQ/PhD/cmip6_split"), "ACCESS-ESM1-5"),
            Path("D:/QQ/PhD/cmip6_split/ACCESS-ESM1-5_Rx1d"),
        )

    def test_model_result_name_keeps_model_suffix_for_sensitivity_summary(self):
        self.assertEqual(
            model_result_name("MV", "ssp585", "20702100", "ACCESS-ESM1-5"),
            "MV_under_ssp585_20702100_ACCESS-ESM1-5.tif",
        )


if __name__ == "__main__":
    unittest.main()
