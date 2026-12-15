import unittest

import numpy as np

from phase2b.protocol import BUDGETS, manifest
from phase2b.symmetry import distributions, tv


class StudyProtocol(unittest.TestCase):
    def test_full_history_design_and_horizons(self):
        for n in (50, 100):
            for length in (10, 100, 1000):
                mode = f"study_n{n}_l{length}"
                runs = manifest(mode)
                self.assertEqual(len(runs), 15)
                self.assertEqual({r.start for r in runs},
                                 {0, 2 * n // 5, 4 * n // 5, n, "uniform"})
                self.assertEqual({r.context for r in runs}, {length})
                self.assertEqual({r.strategy for r in runs}, {"variable_context"})
                self.assertEqual(BUDGETS[mode].horizons, (length,))

    def test_reflected_paths_have_zero_mirror_gap(self):
        from_n = np.array([[6, 5, 4], [6, 5, 6]])
        from_zero = 6 - from_n
        self.assertTrue(np.array_equal(
            tv(distributions(from_n, 6), distributions(from_zero, 6)[:, ::-1]),
            np.zeros(3)))


if __name__ == "__main__":
    unittest.main()
