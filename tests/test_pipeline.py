"""Data-free checks. Run python -m unittest discover -s tests at the repository root."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from run import plan
from stage_private import private_path
from table_2 import estimate


class PipelineTests(unittest.TestCase):
    def test_private_paths(self):
        for path in [ROOT, ROOT / "data", ROOT / "src" / ".." / "results"]:
            with self.assertRaises(ValueError):
                private_path(path)

    def test_command_dependencies(self):
        work = Path("local-work")
        jobs = list(plan(Path("input"), work, countries=True))
        scripts = [job[0] for job in jobs]
        self.assertTrue(all((ROOT / name).is_file() for name in scripts))
        self.assertEqual(scripts[0], "stage_private.py")
        self.assertTrue(all(scripts.index("analysis.py") < scripts.index(name)
                            for name in ("figures.py", "table_2.py", "country_comparison.py")))
        self.assertIn(work / "results" / "performance.csv", jobs[-1])
        self.assertIn("--screen", jobs[scripts.index("checks.py")])

    def test_brier_reduction_reverses_bounds(self):
        row = dict(brier=-0.25, brier_lo=-0.5, brier_hi=0.125)
        self.assertEqual(estimate(row, "brier", -1000), "250.00 (−125.00, 500.00)")


class ModelTests(unittest.TestCase):
    def test_household_partition(self):
        import numpy as np
        from analysis import check_split
        a, b = np.array([0, 1]), np.array([2, 3])
        g = np.array([0, 0, 1, 1])
        check_split(a, b, g, np.array([2]))
        with self.assertRaises(ValueError):
            check_split(a, b, g, np.array([1]))
        with self.assertRaises(ValueError):
            check_split(np.array([0, 2]), np.array([1, 3]), g, np.array([2]))

    def test_paired_bootstrap(self):
        import numpy as np
        import analysis
        rng = np.random.default_rng(42)
        y = np.tile([0, 1], 20)
        groups = np.repeat(np.arange(20), 2)
        p = rng.uniform(size=len(y))
        with patch.object(analysis, "B", 12):
            draws = analysis.replicate(y, {"a": p, "b": p}, groups, 7)
        np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
        self.assertTrue(np.isfinite(draws).all())


if __name__ == "__main__":
    unittest.main()
