"""Verify completed Phase 2 artifacts and report inventories without retraining."""

import argparse
from pathlib import Path

import numpy as np

from core.random_walk import EhrenfestModel
from phase2b.protocol import BUDGETS, array_hash, manifest, read_json, run_dir, write_json, writer_lock
from phase2b.rollout import trajectory_metrics
from phase2b.training import file_hash


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(root, mode):
    runs = manifest(mode)
    budget = BUDGETS[mode]
    expected = read_json(root / "experiment_manifest.json")
    check([record["run_id"] for record in expected["runs"]] == [run.key for run in runs], "Manifest differs")
    saved_status = read_json(root / "experiment_status.json")
    recorded = {"verified_training": 0, "verified_conditional": 0, "verified_rollout_starts": 0,
                "verified_reference_starts": 0, "checked_shared_pairs": 0,
                "verified_prefix_splits": 0, "verified_common_history_sets": 0,
                "planned_models": len(runs), "planned_rollout_starts": sum(r.n + 1 for r in runs),
                "errors": []}
    known_data, paired, references, history_hashes = {}, {}, set(), {}
    urns = {n: EhrenfestModel(n) for n in set(run.n for run in runs)}
    for run in runs:
        directory = run_dir(root, run)
        if not (directory / "training.json").exists():
            continue
        try:
            training = read_json(directory / "training.json")
            check(training["config"] == run.record(), "Training configuration differs")
            check(training["updates"] == budget.train and training["supervised_tokens"] == budget.train * run.length,
                  "Training did not consume the specified trajectory/target budget")
            check(file_hash(directory / "final.pt") == training["checkpoint_sha256"], "Checkpoint digest differs")
            dataset = root / "datasets" / run.data_key
            hashes = training["data_hashes"]
            if run.data_key not in known_data:
                with np.load(dataset / "data.npz") as data:
                    for split, digest in hashes.items():
                        current = data[split]
                        check(current.shape == (getattr(budget, split), run.length + 1), "Split shape differs")
                        check(array_hash(current) == digest, "Data digest differs")
                        check(np.all(current <= run.n) and np.all(np.abs(np.diff(current.astype(int), axis=1)) == 1),
                              "Invalid real simulator trajectory")
                        if run.start != "uniform":
                            check(np.all(current[:, 0] == run.start), "Fixed initial state differs")
                        if run.experiment == 1 and run.length != 1000:
                            long_key = run.data_key.replace(f"_L{run.length}_", "_L1000_", 1)
                            long_path = root / "datasets" / long_key / "data.npz"
                            if long_path.is_file():
                                with np.load(long_path) as long_data:
                                    check(np.array_equal(current, long_data[split][:, :run.length + 1]),
                                          "Paired training lengths do not share trajectory prefixes")
                                recorded["verified_prefix_splits"] += 1
                known_data[run.data_key] = hashes
            check(hashes == known_data[run.data_key], "Paired data hashes differ")
            if run.data_key in paired:
                torch_state = paired.pop(run.data_key)
                second = initial_state(directory)
                for name, value in torch_state.items():
                    common = min(len(second[name]), len(value))
                    check(np.array_equal(second[name][:common], value[:common]), "Paired initial weights differ")
                recorded["checked_shared_pairs"] += 1
            else:
                paired[run.data_key] = initial_state(directory)
            recorded["verified_training"] += 1
            if not (directory / "conditional.json").exists():
                continue
            conditional = read_json(directory / "conditional.json")
            check(conditional["checkpoint_sha256"] == training["checkpoint_sha256"], "Probe checkpoint differs")
            check(conditional["training_supervised_tokens"] == budget.train * run.length, "Coverage count differs")
            if run.n not in history_hashes:
                with np.load(root / "reference" / f"N{run.n}" / "common_history.npz") as history:
                    histories = history["paths"]
                    check(histories.shape == ((run.n + 1) * budget.histories_per_start, budget.history_length + 1),
                          "Common probe has the wrong trajectory dimensions")
                    history_hashes[run.n] = array_hash(histories)
                recorded["verified_common_history_sets"] += 1
            check(history_hashes[run.n] == conditional["common_dataset"]["hash"], "Common history digest differs")
            with np.load(directory / "conditional_probabilities.npz") as matrices:
                exact = urns[run.n].transition_matrix()
                np.testing.assert_allclose(matrices["exact"], exact)
                for probe, result in conditional["probes"].items():
                    matrix = matrices[probe]
                    seen = np.array([row["count"] > 0 for row in result["states"]])
                    check(matrix.shape == exact.shape, f"{probe} probability shape differs")
                    check(np.isnan(matrix[~seen]).all(), f"{probe} missing rows must be undefined")
                    np.testing.assert_allclose(matrix[seen].sum(1), 1, atol=2e-6)
                    check(np.all(matrix[seen] >= 0), f"{probe} has negative probabilities")
            recorded["verified_conditional"] += 1
            for artifact in directory.glob("rollouts/start*/metrics.json"):
                rollout = read_json(artifact)
                start = rollout["start"]
                urn = urns[run.n]
                check(rollout["checkpoint_sha256"] == training["checkpoint_sha256"], "Rollout checkpoint differs")
                check(tuple(map(int, rollout["horizons"])) == budget.horizons, "Rollout horizons differ")
                steps = max(budget.horizons)
                reference = root / "reference" / f"N{run.n}" / f"start{start:03d}"
                if (run.n, start) not in references:
                    with np.load(reference / "trajectories.npz") as arrays:
                        paths = arrays["paths"]
                        reference_meta = read_json(reference / "metrics.json")
                        check(array_hash(paths) == reference_meta["paths_sha256"], "Simulator archive digest differs")
                        check(np.all(np.abs(np.diff(paths.astype(int), axis=1)) == 1), "Simulator produced illegal jump")
                    references.add((run.n, start))
                    recorded["verified_reference_starts"] += 1
                with (np.load(artifact.parent / "trajectories.npz") as arrays,
                      np.load(reference / "diagnostics.npz") as ref):
                    paths = arrays["paths"]
                    check(paths.shape == (budget.rollouts, steps + 1), "Rollout trajectory dimensions differ")
                    check(paths.dtype == np.min_scalar_type(run.n), "Rollout storage format differs")
                    check(np.all((paths[:, 0] == start)) and np.all(paths <= run.n), "Invalid generated tokens")
                    check(array_hash(paths) == rollout["paths_sha256"], "Trajectory archive digest differs")
                    for horizon in budget.horizons:
                        row, _ = trajectory_metrics(paths, ref["theory"], ref["mean"],
                                                    urn.stationary_distribution(), horizon)
                        saved = rollout["horizons"][str(horizon)]
                        for key, value in row.items():
                            np.testing.assert_allclose(value, saved[key], atol=1e-12)
                recorded["verified_rollout_starts"] += 1
        except (ValueError, OSError, RuntimeError, AssertionError, KeyError) as problem:
            recorded["errors"].append({"run_id": run.key, "error": str(problem)})
    for status, verified in (("training_completed", "verified_training"),
                             ("conditional_completed", "verified_conditional"),
                             ("rollout_starts_completed", "verified_rollout_starts")):
        if saved_status[status] != recorded[verified]:
            recorded["errors"].append({"status": status, "expected": saved_status[status],
                                       "verified": recorded[verified]})
    write_json(root / "integrity_audit.json", recorded)
    return recorded


def initial_state(directory):
    import torch
    payload = torch.load(directory / "step_0.pt", map_location="cpu", weights_only=True)
    return {key: value.numpy() for key, value in payload["model"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=BUDGETS, default="formal")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.out or Path(__file__).with_name("results") / args.mode
    with writer_lock(root):
        result = audit(root, args.mode)
    print(result)
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
