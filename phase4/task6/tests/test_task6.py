import unittest
import numpy as np

from phase3.mixtures import build_data
from phase3.protocol import BUDGETS, Run
from phase3.parity_analysis import summarize_starts, ROLLOUT_METRICS
from phase3.reporting import position_parity_information
from phase4.task6.protocol import manifest, record
from phase4.task6.analysis import align


class Sweep(unittest.TestCase):
    def test_design(self):
        runs = manifest("formal")
        design = record("formal", runs, [])
        self.assertEqual(len(set(r.key for r in runs)), 39)
        self.assertEqual(design["planned_trajectories"], 1989000)
        self.assertEqual(design["planned_transitions"], 1989000000)
        self.assertEqual(design["base_configurations"], 13)
        self.assertEqual({r.study_groups for r in runs}, {("6",)})
        self.assertTrue(all(r.fixed_start == 25 and r.context == 1000 for r in runs))

    def test_mixture_and_pairing(self):
        budget = BUDGETS["formal"]
        for run in manifest("formal")[::3]:
            data, members = build_data(run, budget)
            old, matched = build_data(Run("3A", run.mixture_tenths, None, run.seed, run.mode), budget)
            self.assertEqual(members["train"].sum(), run.mixture_tenths)
            for name, mask in members.items():
                np.testing.assert_array_equal(mask, matched[name])
                np.testing.assert_array_equal(data[name][mask], old[name][mask])
                self.assertTrue(np.all(data[name][~mask, 0] == 25))
                self.assertTrue(np.all(old[name][~mask, 0] == 50))
                self.assertTrue(np.all(np.abs(np.diff(data[name].astype(int))) == 1))

    def test_refinement(self):
        row = dict(experiment="6", mixture_tenths=5, percentage=.5, reasons=["test"])
        runs = manifest("formal", [row])
        self.assertEqual(len(runs), 42)
        self.assertEqual(build_data(runs[-1], BUDGETS["formal"])[1]["train"].sum(), 5)
        with self.assertRaises(ValueError):
            manifest("formal", [row, row])

    def test_parity(self):
        self.assertEqual(position_parity_information(100), 1)
        self.assertEqual(position_parity_information(50), 0)
        rows = [dict(testing_start=i, **dict.fromkeys(ROLLOUT_METRICS, 1-i%2)) for i in range(51)]
        self.assertEqual(summarize_starts(rows, 50)["signed_gap"], -1)
        self.assertIsNone(summarize_starts(rows[:-1], 50)["signed_gap"])

    def test_alignment(self):
        rows = [dict(testing_start=i, **dict.fromkeys(ROLLOUT_METRICS, 1-i%2)) for i in range(51)]
        for fixed, sign in ((25, 1), (50, -1)):
            summary = summarize_starts(rows, 50)
            align(summary, fixed)
            self.assertEqual(summary["opposite_minus_same"], sign)
            self.assertEqual(summary["signed_gap"], -1)
            row = {"testing_start": 0}
            align(row, fixed)
            self.assertEqual(row["relative_parity"], "opposite" if fixed == 25 else "same")

    def test_controls(self):
        runs = manifest("formal")
        baseline, _ = build_data(runs[0], BUDGETS["formal"])
        self.assertTrue(np.all(baseline["train"][:, 0] == 25))
        data, mask = build_data(runs[-1], BUDGETS["formal"])
        self.assertTrue(mask["train"].all())
        self.assertTrue(np.any(data["train"][:, 0] == 25))
