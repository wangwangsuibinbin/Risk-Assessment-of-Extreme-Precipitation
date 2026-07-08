import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from progress import iter_progress


class ProgressTests(unittest.TestCase):
    def test_iter_progress_returns_values_without_tqdm_dependency(self):
        real_import = __import__

        def fake_import(name, *args, **kwargs):
            if name == "tqdm":
                raise ImportError("tqdm intentionally unavailable")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=fake_import):
            self.assertEqual(list(iter_progress(range(3))), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
