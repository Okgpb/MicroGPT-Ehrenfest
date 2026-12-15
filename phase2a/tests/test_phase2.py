import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from compare_outputs import generate as phase1_generate
from core.random_walk import EhrenfestModel
from phase2a.conditional import coverage, prob_metrics, teacher_force
from phase2a.model import PositionTokenLookup, initialize
from phase2a.protocol import BUDGETS, Run, array_hash, build_data, manifest, read_json, sample_paths, write_json
from phase2a.rollout import cuda_sampler, generate, trajectory_metrics
from phase2a.training import load_final, train, window_loss, windows
from research import MicroGPT


CPU = torch.device("cpu")
DTYPE = torch.float64


def setUpModule():
    torch.set_num_threads(2)


class MathematicsAndData(unittest.TestCase):
    def test_transition_matrix_and_boundaries(self):
        urn = EhrenfestModel(50)
        n = urn.n
        matrix = urn.transition_matrix()
        np.testing.assert_allclose(matrix.sum(1), 1)
        np.testing.assert_allclose(np.diag(matrix, -1), np.arange(1, n + 1) / n)
        np.testing.assert_allclose(np.diag(matrix, 1), np.arange(n, 0, -1) / n)
        self.assertEqual(np.count_nonzero(matrix), 2 * n)
        self.assertEqual(matrix[0, 1], 1)
        self.assertEqual(matrix[n, n - 1], 1)

    def test_periodicity_stationarity_and_mean(self):
        for n in (1, 6, 50, 100):
            urn = EhrenfestModel(n)
            stationary = urn.stationary_distribution()
            self.assertAlmostEqual(stationary.sum(), 1)
            np.testing.assert_allclose(stationary @ urn.transition_matrix(), stationary, atol=1e-13)
            for start in {0, 1, n}:
                p = urn.exact_distributions(start, 25)
                np.testing.assert_allclose(p.sum(1), 1)
                np.testing.assert_allclose(p @ np.arange(n + 1), urn.expected_occupancy(start, 25))
                wrong = (np.arange(26)[:, None] + start - np.arange(n + 1)) % 2 != 0
                self.assertFalse(p[wrong].any())
                self.assertAlmostEqual(stationary[::2].sum(), 0.5)

    def test_formal_manifest_and_data_sharing(self):
        runs = manifest("formal")
        self.assertEqual(len(runs), 120)
        self.assertEqual(sum(run.experiment == 1 for run in runs), 90)
        self.assertEqual(sum(run.n + 1 for run in runs), 7620)
        self.assertEqual(len({run.key.rsplit("_seed", 1)[0] for run in runs}), 40)
        short, long, fixed = [Run(1, 50, length, 40, strategy, 11) for length, strategy
                              in [(10, "variable_context"), (1000, "variable_context"),
                                  (10, "fixed_context")]]
        budget = BUDGETS["pilot"]
        a, b, c = (build_data(run, budget) for run in (short, long, fixed))
        for split, values in a.items():
            self.assertEqual(values.shape, (getattr(budget, split), 11))
            np.testing.assert_array_equal(values[:, 0], 40)
            np.testing.assert_array_equal(values, b[split][:, :11])
            self.assertEqual(array_hash(values), array_hash(c[split]))
            self.assertTrue((np.abs(np.diff(values.astype(int), axis=1)) == 1).all())
        self.assertEqual(len(set(short.seeds.values())), len(short.seeds))
        self.assertFalse(np.array_equal(a["train"][:12], a["validation"]))
        self.assertFalse(np.array_equal(a["test"][:12], a["validation"]))

    def test_uniform_support_and_matches_original_simulator(self):
        run = Run(1, 50, 10, "uniform", "fixed_context", 11)
        paths = build_data(run, BUDGETS["formal"])["train"]
        self.assertEqual(set(paths[:, 0]), set(range(51)))
        urn = EhrenfestModel(50)
        expected = urn.sample_many(10, 25, 100, np.random.default_rng(19))
        actual = sample_paths(50, np.full(100, 25), 10, np.random.default_rng(19))
        np.testing.assert_array_equal(expected, actual)

    @unittest.skipUnless(os.name == "nt", "Windows file sharing behavior")
    def test_status_retries_transient_windows_rename(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "status.json"
            write_json(path, {"status": "running"})
            actual_replace = os.replace
            calls = []

            def transient_replace(source, target):
                calls.append(target)
                if len(calls) == 1:
                    raise PermissionError("test reader held the prior version")
                actual_replace(source, target)

            with patch("phase2a.protocol.os.replace", side_effect=transient_replace):
                write_json(path, {"status": "completed"})
            self.assertEqual(len(calls), 2)
            self.assertEqual(read_json(path), {"status": "completed"})


class ContextAndModel(unittest.TestCase):
    def test_exact_supervision_and_partial_tail(self):
        for length in (10, 16, 17, 100, 200, 1000):
            paths = torch.arange(length + 1).expand(2, -1)
            for context in (16, length):
                pairs = list(windows(paths[:1], context))
                self.assertLessEqual(max(x.shape[1] for x, _ in pairs), context)
                self.assertEqual(sum(y.numel() for _, y in pairs), length)
                torch.testing.assert_close(torch.cat([x.flatten() for x, _ in pairs]), paths[0, :-1])
                torch.testing.assert_close(torch.cat([y.flatten() for _, y in pairs]), paths[0, 1:])

    def test_token_weighted_gradient_and_exactly_one_adam_update(self):
        run = Run(0, 6, 19, 6, "fixed_context", 11, "smoke")
        model, reference = (initialize(run, CPU, DTYPE) for _ in range(2))
        path = torch.arange(20)[None, :] % 7
        first, second = (torch.optim.Adam(m.parameters(), lr=0.01) for m in (model, reference))
        loss = window_loss(model, path, backward=True)
        logits = torch.cat((reference(path[:, :16]), reference(path[:, 16:19])), dim=1)
        expected = F.cross_entropy(logits[0], path[0, 1:])
        expected.backward()
        torch.testing.assert_close(loss, expected)
        for first_parameter, second_parameter in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(first_parameter.grad, second_parameter.grad)
        first.step()
        second.step()
        self.assertTrue(all(state["step"] == 1 for state in first.state.values()))
        for a, b in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(a, b)

    def test_shared_initialization_in_both_context_orderings(self):
        for length in (10, 100, 200, 1000):
            models = [initialize(Run(1, 50, length, 50, strategy, 29), CPU, DTYPE)
                      for strategy in ("variable_context", "fixed_context")]
            for name, a in models[0].named_parameters():
                b = dict(models[1].named_parameters())[name]
                shared = min(len(a), len(b))
                self.assertTrue(torch.equal(a[:shared], b[:shared]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_float64_logits_and_gradients_match_phase1_cpu(self):
        run = Run(1, 50, 1000, 50, "variable_context", 11)
        gpu = torch.device("cuda")
        model = initialize(run, gpu, DTYPE)
        ref = MicroGPT(50, context=1000).double()
        ref.load_state_dict(model.state_dict())
        path = (torch.arange(1001)[None, :] + 17) % 51
        model_logits = model(path[:, :-1].to(gpu))
        ref_logits = ref(path[:, :-1])
        torch.testing.assert_close(model_logits.cpu(), ref_logits, atol=1e-11, rtol=1e-11)
        F.cross_entropy(model_logits[0], path[0, 1:].to(gpu)).backward()
        F.cross_entropy(ref_logits[0], path[0, 1:]).backward()
        for param, reference in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(param.grad.cpu(), reference.grad, atol=1e-10, rtol=1e-10)

    def test_causal_prefixes_and_lookup_on_both_sides_of_rollover(self):
        for context in (10, 16, 19, 1000):
            run = Run(1, 50, context, 50, "variable_context", 11)
            net = initialize(run, CPU, DTYPE)
            reference = MicroGPT(50, context=context).double()
            reference.load_state_dict(net.state_dict())
            lookup = PositionTokenLookup(net)
            path = torch.arange(context + 3)[None, :] % 51
            ids = path[:, :context]
            expected = reference(ids)
            torch.testing.assert_close(net(ids), expected, atol=1e-11, rtol=1e-11)
            suffix = ids.clone()
            suffix[:, context // 2:] = 4
            torch.testing.assert_close(net(suffix)[:, :context // 2], expected[:, :context // 2])
            self.assertEqual(expected.shape, (1, context, 51))
            torch.testing.assert_close(net(ids).softmax(-1).sum(-1), torch.ones_like(ids, dtype=DTYPE))
            for end in (1, context - 1, context, context + 1, context + 3):
                ids = path[:, max(0, end - context):end]
                torch.testing.assert_close(lookup(ids), reference(ids, last_only=True)[:, -1],
                                           atol=1e-11, rtol=1e-11)

    def test_resumed_weights_and_metrics_match(self):
        budget = BUDGETS["smoke"]
        for strategy in ("variable_context", "fixed_context"):
            run = Run(0, 6, 19, 6, strategy, 11, "smoke")
            data = build_data(run, budget)
            metadata = {"hashes": {key: array_hash(value) for key, value in data.items()},
                        "counts": {key: len(value) for key, value in data.items()}}
            with tempfile.TemporaryDirectory() as tmp:
                direct = Path(tmp) / "direct"
                resumed = Path(tmp) / "resumed"
                a = train(direct, run, budget, data, metadata, CPU, DTYPE, {})
                self.assertIsNone(train(resumed, run, budget, data, metadata, CPU, DTYPE, {},
                                        max_updates=2))
                b = train(resumed, run, budget, data, metadata, CPU, DTYPE, {})
                self.assertEqual(a["history"], b["history"])
                self.assertEqual(a["milestones"], b["milestones"])
                one, two = (load_final(path, run, metadata, CPU, DTYPE) for path in (direct, resumed))
                self.assertEqual(two.context, run.context)
                x, y = (generate(PositionTokenLookup(net), 0, 8, 21, 5) for net in (one, two))
                np.testing.assert_array_equal(x, y)
                urn = EhrenfestModel(6)
                arguments = urn.exact_distributions(0, 21), urn.expected_occupancy(0, 21)
                self.assertEqual(
                    trajectory_metrics(x, *arguments, urn.stationary_distribution(), 21)[0],
                    trajectory_metrics(y, *arguments, urn.stationary_distribution(), 21)[0])


class Evaluation(unittest.TestCase):
    def test_undefined_coverage_and_boundary_tv(self):
        rows, counts, empirical = coverage(np.array([[3, 2, 1], [3, 2, 1]]), 3)
        self.assertEqual(counts.sum(), 4)
        self.assertEqual(rows[1]["target_count"], 2)
        self.assertEqual(rows[1]["coverage_group"], "unseen")
        self.assertTrue(rows[1]["token_observed"])
        self.assertTrue(np.isnan(empirical[[0, 1]]).all())
        metrics = prob_metrics(np.full((4, 4), 0.25), np.arange(4), 3)
        np.testing.assert_allclose(metrics[[0, 3], 2:4], 0.75)
        exact = EhrenfestModel(3).transition_matrix()
        np.testing.assert_allclose(metrics[:, 3], 0.5 * np.abs(0.25 - exact).sum(1))
        net = initialize(Run(0, 3, 10, 3, "variable_context", 11), CPU, DTYPE)
        probs = PositionTokenLookup(net)(torch.arange(4)[:, None]).softmax(-1).detach().numpy()
        self.assertTrue(np.isfinite(probs[[0, 1]]).all())

    def test_teacher_force_matches_naive_rolling_reference(self):
        run = Run(0, 6, 19, 6, "fixed_context", 11)
        paths = sample_paths(6, np.array([0, 3, 6]), 23, np.random.default_rng(61))
        urn = EhrenfestModel(6)
        model = initialize(run, CPU, DTYPE)
        exact = urn.transition_matrix()
        matrix, counts, means, stdev, _, nll, _ = teacher_force(model, PositionTokenLookup(model), paths, exact)
        by_state = [[] for _ in range(7)]
        losses = []
        with torch.inference_mode():
            for t in range(23):
                ids = torch.from_numpy(paths[:, max(0, t - 15):t + 1]).long()
                logits = model(ids, last_only=True)[:, 0]
                for x, p, target in zip(paths[:, t], logits.softmax(-1).numpy(), paths[:, t + 1]):
                    by_state[x].append(p)
                    losses.append(-np.log(p[target]))
        self.assertAlmostEqual(nll, np.mean(losses), places=12)
        for state, probabilities in enumerate(by_state):
            self.assertEqual(counts[state], len(probabilities))
            if probabilities:
                p = np.asarray(probabilities)
                np.testing.assert_allclose(matrix[state], p.mean(0), atol=1e-12)
                tv = np.abs(p - exact[state]).sum(1) / 2
                self.assertAlmostEqual(means[state, 3], tv.mean(), places=12)
                self.assertAlmostEqual(stdev[state, 3], tv.std(), places=7)

    def test_illegal_jumps_parity_and_censoring(self):
        urn = EhrenfestModel(4)
        paths = np.array([[1, 2, 3], [1, 1, 3], [1, 4, 0]], dtype=np.uint8)
        metrics, detail = trajectory_metrics(paths, urn.exact_distributions(1, 2),
                                             urn.expected_occupancy(1, 2), urn.stationary_distribution(), 2)
        self.assertAlmostEqual(metrics["illegal_transition_rate"], 4 / 6)
        self.assertAlmostEqual(metrics["wrong_terminal_parity_rate"], 1 / 3)
        self.assertEqual(metrics["first_illegal_censored_count"], 1)
        np.testing.assert_array_equal(detail["first_illegal"], [0, 1, 1])
        np.testing.assert_allclose(detail["legality_survival"], [1, 1 / 3, 1 / 3])

    def test_unconstrained_sampling_continues(self):
        net = initialize(Run(0, 6, 10, 6, "fixed_context", 11), CPU, DTYPE)
        paths = generate(PositionTokenLookup(net), 0, 16, 18, 7)
        self.assertTrue((paths[:, 0] == 0).all())
        self.assertTrue((np.abs(np.diff(paths.astype(int), axis=1)) != 1).any())
        self.assertEqual(paths.shape, (16, 19))

    def test_compact_paths_keep_parity_at_formal_horizons(self):
        urn = EhrenfestModel(100)
        paths = urn.sample_many(1001, 99, 5, np.random.default_rng(17)).astype(np.uint8)
        theoretical = urn.exact_distributions(99, 1001)
        mean = urn.expected_occupancy(99, 1001)
        for horizon in (100, 1000, 1001):
            metrics, _ = trajectory_metrics(paths, theoretical, mean, urn.stationary_distribution(), horizon)
            self.assertEqual(metrics["wrong_terminal_parity_rate"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_graph_replays_eager_paths_across_starts_and_seeds(self):
        for context in (10, 16, 100, 200):
            net = initialize(Run(1, 50, context, 50, "variable_context", 11),
                             torch.device("cuda"), DTYPE)
            lookup = PositionTokenLookup(net)
            steps = context + 67
            sampler = cuda_sampler(lookup, 32, steps)
            if sampler is None:
                self.skipTest("CUDA graph capture unavailable")
            for state, seed in ((0, 910), (50, 917), (0, 910)):
                eager = generate(lookup, state, 32, steps, seed)
                np.testing.assert_array_equal(sampler.generate(state, steps, seed), eager)

    def test_phase1_entry_point_regression(self):
        path = Path(__file__).resolve().parents[2] / "run_experiment.py"
        with tempfile.TemporaryDirectory(dir=path.parent, prefix="phase1_test_") as tmp:
            subprocess.run([sys.executable, str(path), "--out", tmp, "--train-steps", "2",
                            "--paths", "5", "--walk-steps", "8", "--stationary-steps", "20",
                            "--burn-in", "2"], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            self.assertTrue((Path(tmp) / "figures" / "comparison.png").is_file())
            self.assertTrue((Path(tmp) / "training" / "final.pt").is_file())
        self.assertEqual(phase1_generate(MicroGPT(6).double(), 2, 4, 6, 11).shape, (2, 5))


if __name__ == "__main__":
    unittest.main()
