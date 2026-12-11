"""Numerical and regression checks for the Phase 3 research pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from ehrenfest import EhrenfestModel
from phase2.model import PositionTokenLookup, initialize
from phase2.protocol import BUDGETS as PHASE2_BUDGETS, Budget, sample_paths as phase2_paths
from phase2.rollout import generate, trajectory_metrics
from phase2.training import load_final, train
from phase3.conditional import matched_positions, probability_metrics, teacher_force
from phase3.mixtures import build_data, describe
from phase3.parity_analysis import propose_refinements, summarize_starts, threshold_analysis
from phase3.protocol import BUDGETS, GRIDS, manifest, manifest_record, run_dir
from phase3.random_walks import ReflectedWalk, law, sample_paths, wrong_parity
from phase3.rollout import parity_residual
from research import MicroGPT


class WalkMathematics(unittest.TestCase):
    def test_matrices_have_exact_reflections_and_correct_orientation(self):
        n = 50
        for chain, interior_up in ((EhrenfestModel(n), np.arange(n - 1, 0, -1) / n),
                                   (ReflectedWalk(n, 25), np.full(n - 1, .25))):
            p = chain.transition_matrix()
            np.testing.assert_array_equal(p.shape, (51, 51))
            np.testing.assert_array_equal(p.diagonal(1), np.r_[1., interior_up])
            np.testing.assert_allclose(p.diagonal(-1), np.r_[1 - interior_up, 1.])
            np.testing.assert_allclose(p.sum(1), 1)
            np.testing.assert_array_equal(p[np.abs(np.arange(n + 1)[:, None] - np.arange(n + 1)) != 1], 0)
            self.assertEqual(p[0, 1], 1)
            self.assertEqual(p[n, n - 1], 1)

    def test_stationarity_detailed_balance_and_period_two(self):
        for n in (1, 50):
            for chain in (EhrenfestModel(n), ReflectedWalk(n, 5), ReflectedWalk(n, 50), ReflectedWalk(n, 95)):
                p, pi = chain.transition_matrix(), chain.stationary_distribution()
                np.testing.assert_allclose(pi @ p, pi, atol=1e-14)
                np.testing.assert_allclose(pi[:, None] * p, (pi[:, None] * p).T, atol=1e-14)
                self.assertAlmostEqual(pi.sum(), 1)
                self.assertAlmostEqual(pi[::2].sum(), .5)
                for start in (0, n // 2, n):
                    laws = chain.exact_distributions(start, 32)
                    np.testing.assert_allclose(laws[:-1] @ p, laws[1:], atol=1e-14)
                    np.testing.assert_allclose(laws @ np.arange(n + 1), chain.expected_occupancy(start, 32))
                    for t, row in enumerate(laws):
                        self.assertTrue(np.all(row[wrong_parity(start, t, n)] == 0))
        np.testing.assert_allclose(ReflectedWalk(50, 50).stationary_distribution(), np.r_[.01, [.02] * 49, .01])
        self.assertGreater(ReflectedWalk(50, 95).expected_occupancy(25, 1000)[-1], 48.9)
        self.assertLess(ReflectedWalk(50, 5).expected_occupancy(25, 1000)[-1], 1.1)

    def test_simulator_respects_true_law_and_ehrenfest_matches_phase2(self):
        starts = np.arange(51)
        options = (starts, 100, np.random.default_rng(123))
        np.testing.assert_array_equal(sample_paths(EhrenfestModel(50), *options),
                                      phase2_paths(50, starts, 100, np.random.default_rng(123)))
        chain = ReflectedWalk(50, 25)
        states = sample_paths(chain, np.full(20_000, 25), 10, np.random.default_rng(999))
        self.assertTrue(np.all(chain.transition_matrix()[states[:, :-1], states[:, 1:]] > 0))
        self.assertAlmostEqual((states[:, 1] == 26).mean(), .25, delta=.01)


class Designs(unittest.TestCase):
    def test_formal_counts_and_canonical_deduplication(self):
        runs = manifest("formal")
        meta = manifest_record("formal", runs, [])
        self.assertEqual(meta["base_configurations"], 67)
        self.assertEqual(meta["planned_study_memberships"], 204)
        self.assertEqual(meta["planned_runs"], 201)
        self.assertEqual(meta["planned_rollouts"], 10_251)
        self.assertEqual(meta["planned_transitions"], 10_251_000_000)
        self.assertEqual(BUDGETS["formal"], PHASE2_BUDGETS["formal"])
        self.assertEqual(len({r.key for r in runs}), 201)
        shared = [r for r in runs if len(r.study_groups) == 2]
        self.assertEqual([r.seed for r in shared], [11, 17, 29])
        for run in shared:
            self.assertEqual(run.study_groups, ("3A", "3B"))
            self.assertEqual(run.component, "fixed")

    def test_mixture_counts_shared_randomness_and_split_independence(self):
        budget = Budget(1000, 1000, 1000, 2, 12, 8, (5, 12))
        runs = manifest("formal")
        lookup = {(r.experiment, r.percentage, r.seed): r for r in runs if r.experiment in GRIDS}
        samples = {}
        for experiment, level, seed in (("3A", 0, 11), ("3A", 1, 11), ("3A", 20, 11), ("3A", 100, 11),
                                         ("3B", 1, 11), ("3B", 50, 11), ("3B", 100, 11), ("3A", 20, 17)):
            run = lookup[experiment, level, seed]
            paths, membership = build_data(run, budget)
            meta = describe(run, paths, membership)
            train = meta["splits"]["train"]
            self.assertEqual(train["alternative_component"], level * 10)
            self.assertEqual(train["fixed_component"], 1000 - level * 10)
            self.assertEqual(sum(train["starting_state_histogram"][1::2]), train["odd_starts"])
            self.assertEqual(sum(train["starting_state_histogram"][::2]), train["even_starts"])
            self.assertEqual(len(set(meta["hashes"].values())), 3)
            np.testing.assert_array_equal(paths["train"][~membership["train"], 0], 50)
            if experiment == "3B":
                np.testing.assert_array_equal(paths["train"][membership["train"], 0], 49)
            samples[experiment, level, seed] = paths["train"], membership["train"], meta["hashes"]["train"]
        low, low_mask, _ = samples["3A", 1, 11]
        high, high_mask, high_hash = samples["3A", 20, 11]
        np.testing.assert_array_equal(low[~high_mask], high[~high_mask])
        np.testing.assert_array_equal(low[low_mask], high[low_mask])
        self.assertTrue(np.all(high_mask[low_mask]))
        self.assertNotEqual(high_hash, samples["3A", 20, 17][2])
        replay, _ = build_data(lookup["3A", 20, 11], budget)
        np.testing.assert_array_equal(replay["train"], high)


class Diagnostics(unittest.TestCase):
    def test_probabilities_use_full_vocabulary_and_exclude_boundaries_from_alpha(self):
        exact = ReflectedWalk(4, 25).transition_matrix()
        p = np.array([[.05, .80, .05, .05, .05], [.42, .07, .25, .22, .04], [.05, .05, .05, .80, .05]])
        measured = probability_metrics(p, np.array([0, 1, 4], dtype=np.uint8), exact, .25)
        up, down, illegal, tv, wrong, _, _, error, legal, legal_error, boundary = measured[1]
        np.testing.assert_allclose([up, down, illegal, tv, wrong, error, legal, legal_error],
                                   [.25, .42, .33, .33, .29, 0, .25 / .67, .25 / .67 - .25])
        self.assertTrue(np.isnan(boundary))
        self.assertTrue(np.isnan(measured[[0, 2], 7:10]).all())
        np.testing.assert_allclose(measured[[0, 2], -1], .2)
        self.assertTrue(np.isnan(probability_metrics(np.full((1, 5), np.nan), [2], exact, .25)[0, 3]))

    def test_position_matching_balances_each_state_and_adjacent_pair(self):
        chain = ReflectedWalk(6, 50)
        paths = sample_paths(chain, np.repeat(np.arange(7), 8), 12, np.random.default_rng(5))
        match = matched_positions(paths, 6)
        for col in range(0, 12, 2):
            counts = [np.bincount(paths[match[:, p], p], minlength=7) for p in (col, col + 1)]
            np.testing.assert_array_equal(*counts)
        self.assertGreater(match.sum(), 0)
        np.testing.assert_array_equal(match, matched_positions(paths, 6))

    def test_gap_sign_tv_lower_bound_and_refinement_rules(self):
        freq = np.array([[0, 1, 1, 1, 2, 2], [0, 1, 0, 1, 2, 1]])
        chain = ReflectedWalk(4, 25)
        theory = chain.exact_distributions(0, 5)
        metrics, _ = trajectory_metrics(freq, theory, chain.expected_occupancy(0, 5),
                                        chain.stationary_distribution(), 5)
        self.assertGreaterEqual(parity_residual(metrics["terminal_tv"], metrics["wrong_terminal_parity_rate"]), 0)
        with self.assertRaises(ValueError):
            parity_residual(.1, .25)
        rows = [{"testing_start": s, "terminal_tv": .8 if s % 2 else .2,
                 "wrong_terminal_parity_rate": 0., "first_step_tv": 0., "illegal_transition_rate": 0.,
                 "fraction_with_illegal": 0., "residual_tv": .2} for s in range(5)]
        self.assertAlmostEqual(summarize_starts(rows, 4)["signed_gap"], .6)
        self.assertIsNone(summarize_starts(rows[:-1], 4)["absolute_gap"])
        seeds = [dict(experiment="3B", horizon=1000, seed=s, percentage=p, all_starts_complete=True,
                      signed_gap=g, absolute_gap=abs(g), common_tv=tv, wrong_next_parity_mass=wrong)
                 for s in (11, 17, 29) for p, g, tv, wrong in ((0, .8, .7, .5), (2, .01, .2, .1), (100, -.6, .6, .4))]
        result = threshold_analysis(seeds, {"3B": (0, 2, 100)}, (11, 17, 29), 1000)
        self.assertEqual(result["3B"]["candidate"]["percentage"], 2)
        self.assertTrue(result["3B"]["reversals"])
        self.assertIn(10, [r["mixture_tenths"] for r in propose_refinements(result, {("3B", 20)})])


class ModelRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_conditional_and_rollout_lookup_agree_with_reference(self):
        run = manifest("smoke")[-1]
        device = torch.device("cpu")
        net = initialize(run, device, torch.float64)
        original = MicroGPT(run.n, context=run.context).double()
        original.load_state_dict(net.state_dict())
        test = sample_paths(law(run), np.arange(run.n + 1), run.length, np.random.default_rng(100))
        tensor = torch.tensor(test[:, :-1], dtype=torch.long)
        with torch.inference_mode():
            torch.testing.assert_close(PositionTokenLookup(net)(tensor), original(tensor, last_only=True)[:, 0],
                                       atol=1e-13, rtol=0)
            logits = original(tensor).log_softmax(-1)
        scored, _, _ = teacher_force(net, test, law(run).transition_matrix(), .5)
        targets = torch.tensor(test[:, 1:], dtype=torch.long)
        self.assertAlmostEqual(scored[-2], -float(logits.gather(-1, targets[:, :, None]).mean()))
        checkpoint_paths = generate(PositionTokenLookup(net), 0, 16, 12, run.seeds["sampling"])
        self.assertTrue(((np.abs(np.diff(checkpoint_paths.astype(int), axis=1)) != 1).sum(axis=1) > 1).any())

    def test_training_resume_for_reflected_mixture(self):
        run = manifest("smoke")[-1]
        budget = BUDGETS["smoke"]
        data, membership = build_data(run, budget)
        meta = describe(run, data, membership)
        device, dtype = torch.device("cpu"), torch.float64
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, full = run_dir(root, run), root / "uninterrupted"
            environment = {"device": "cpu", "precision": "float64"}
            train(directory, run, budget, data, meta, device, dtype, environment, max_updates=2)
            self.assertFalse((directory / "training.json").exists())
            train(directory, run, budget, data, meta, device, dtype, environment)
            train(full, run, budget, data, meta, device, dtype, environment)
            a, b = (load_final(d, run, meta, device, dtype) for d in (directory, full))
            for key, value in a.state_dict().items():
                torch.testing.assert_close(value, b.state_dict()[key], atol=0, rtol=0)
            np.testing.assert_array_equal(generate(PositionTokenLookup(a), 3, 16, 12, 5),
                                          generate(PositionTokenLookup(b), 3, 16, 12, 5))


if __name__ == "__main__":
    unittest.main()
