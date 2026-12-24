"""Independently verify Phase 3 data, checkpoints, probabilities and rollouts."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
import torch

from core.model import initialize
from core.common import array_hash, read_json, write_json, writer_lock
from core.generation import trajectory_metrics
from core.training import architecture_for, OPTIMIZER, file_hash
from phase3.mixtures import build_data, describe
from phase3.parity_analysis import summarize_starts
from phase3.protocol import BUDGETS, RESULTS, manifest, manifest_record, refinements, run_dir
from phase3.random_walks import law, sample_paths, wrong_parity
from phase3.rollout import parity_residual


ARCHIVED_STARTS = {0: (.118639, .098333), 1: (.903622, .902667), 24: (.115994, .102000),
                   25: (.802790, .802333), 49: (.879246, .879000), 50: (.124815, .104667)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archived_phase2(root):
    prefixes = {f"N50_L1000_start{start}_context-variable_C1000_seed": start for start in ("50", "uniform")}
    audit = read_json(root / "integrity_audit.json")
    require(audit["verified_training"] == 120 and audit["verified_conditional"] == 120
            and audit["verified_rollout_starts"] == 7620 and not audit["errors"], "Phase 2 archive audit differs")
    observed, groups = {}, defaultdict(list)
    with (root / "generalization_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["horizon"] != "1000":
                continue
            label = next((value for prefix, value in prefixes.items() if row["run_id"].startswith(prefix)), None)
            if label is None:
                continue
            start, seed = int(row["testing_start"]), int(row["seed"])
            metrics = {key: float(row[key]) for key in ("terminal_tv", "wrong_terminal_parity_rate",
                                                       "first_step_tv", "illegal_transition_rate", "fraction_with_illegal")}
            if label == "50" and start in ARCHIVED_STARTS:
                observed.setdefault(start, {})[seed] = {key: metrics[key] for key in
                                                        ("terminal_tv", "wrong_terminal_parity_rate")}
            groups[label, seed].append({**metrics, "testing_start": start,
                                        "generation_seconds": float(row["seconds"]),
                                        "residual_tv": parity_residual(metrics["terminal_tv"],
                                                                       metrics["wrong_terminal_parity_rate"])})
    result = []
    for start, expected in ARCHIVED_STARTS.items():
        per_seed = observed[start]
        require(set(per_seed) == {11, 17, 29}, f"Missing Phase 2 seeds for state {start}")
        means = {key: float(np.mean([row[key] for row in per_seed.values()]))
                 for key in ("terminal_tv", "wrong_terminal_parity_rate")}
        np.testing.assert_allclose(list(means.values()), expected, atol=.5e-6, rtol=0)
        result.append({"testing_start": start, **means, "seeds": per_seed})
    aggregate = []
    for label in ("50", "uniform"):
        summaries = {seed: summarize_starts(groups[label, seed], 50) for seed in (11, 17, 29)}
        require(all(s["all_starts_complete"] for s in summaries.values()), "Phase 2 endpoint grid is incomplete")
        aggregate.append({"training_start": label, "seed_rows": summaries,
                          "mean_generation_seconds": float(np.mean([row["generation_seconds"]
                                                                    for seed in summaries for row in groups[label, seed]])),
                          **{k: float(np.mean([s[k] for s in summaries.values()])) for k in
                             ("even_terminal_tv", "odd_terminal_tv", "signed_gap", "absolute_gap")}})
    return {"archive": "phase2/results/formal/generalization_metrics.csv", "reported_values_match": True,
            "archived_models": 120, "archived_start_evaluations": 7620, "results": result,
            "all_start_endpoint_comparison": aggregate}


def check_training(directory, run, budget, training):
    data, members = build_data(run, budget)
    metadata = describe(run, data, members)
    require(metadata == read_json(directory / "dataset.json") == training["dataset"], "Dataset metadata differs")
    with np.load(directory / "dataset.npz") as saved:
        for split, paths in data.items():
            np.testing.assert_array_equal(paths, saved[split])
            np.testing.assert_array_equal(members[split], saved[f"{split}_alternative"])
            require(np.all(law(run).transition_matrix()[paths[:, :-1], paths[:, 1:]] > 0),
                    "Dataset contains illegal transitions")
    require(training["config"] == run.record() and training["precision"] == "torch.float64"
            and training["supervised_tokens"] == budget.train * run.length
            and training["updates"] == budget.train and len(training["history"]) == budget.train
            and training["architecture"] == architecture_for(run) and training["optimizer_config"] == OPTIMIZER,
            "Training protocol differs")
    final = directory / "final.pt"
    require(file_hash(final) == training["checkpoint_sha256"], "Checkpoint digest differs")
    checkpoint = torch.load(final, map_location="cpu", weights_only=True)
    require(checkpoint["step"] == budget.train and checkpoint["data_hashes"] == metadata["hashes"]
            and checkpoint["config"] == run.record() and checkpoint["precision"] == "torch.float64"
            and all(value.dtype == torch.float64 for value in checkpoint["model"].values()),
            "Checkpoint payload differs")
    initial = torch.load(directory / "step_0.pt", map_location="cpu", weights_only=True)
    expected = initialize(run, torch.device("cpu"), torch.float64).state_dict()
    require(initial["step"] == 0 and all(torch.equal(initial["model"][k], v) for k, v in expected.items()),
            "Initial weights differ")
    return metadata


def check_conditional(root, directory, run, budget, training, verified_chains):
    marker = read_json(directory / "conditional.json")
    require(marker["checkpoint_sha256"] == training["checkpoint_sha256"], "Probe checkpoint differs")
    chain = law(run)
    ref = root / "reference" / f"N{run.n}_{run.chain}"
    meta = marker["common_dataset"]
    require(read_json(ref / "common_history.json") == meta, "Common history metadata differs")
    if run.chain not in verified_chains:
        with np.load(ref / "common_history.npz") as saved:
            starts = np.repeat(np.arange(run.n + 1), budget.histories_per_start)
            theory = sample_paths(chain, starts, budget.history_length, np.random.default_rng(meta["seed"]))
            require(meta["hash"] == array_hash(saved["paths"]), "Common history digest differs")
            np.testing.assert_array_equal(saved["paths"], theory)
        verified_chains.add(run.chain)
    with np.load(directory / "conditional_probabilities.npz") as saved:
        exact = saved["exact"]
        np.testing.assert_array_equal(exact, chain.transition_matrix())
        for name, probe in marker["probes"].items():
            matrix = saved[name]
            require(matrix.shape == exact.shape, f"Invalid {name} matrix shape")
            counts = np.array([row["count"] for row in probe["states"]])
            available = counts > 0
            require(np.isnan(matrix[~available]).all(), f"Undefined {name} rows must be NaN")
            require(np.all(matrix[available] >= 0), f"Negative probabilities in {name}")
            np.testing.assert_allclose(matrix[available].sum(1), 1., atol=1e-11, rtol=0)
            states = np.flatnonzero(available)
            for state in states:
                row = probe["states"][state]
                tv = .5 * np.abs(matrix[state] - exact[state]).sum()
                parity_mass = matrix[state, wrong_parity(int(state), 1, run.n)].sum()
                np.testing.assert_allclose([tv, parity_mass], [row["tv_of_mean_law"], row["wrong_parity_mass"]],
                                           atol=1e-11, rtol=0)
        require(np.all(saved["matched_position_parity_counts"][0] == saved["matched_position_parity_counts"][1]),
                "Position parity matching differs")
        np.testing.assert_array_equal(saved["position_counts"][::2], saved["position_counts"][1::2])
        for name in ("single", "common_history"):
            np.testing.assert_array_equal(saved[f"{name}_difference"], saved[name] - exact)
            np.testing.assert_array_equal(saved[f"{name}_absolute_error"], np.abs(saved[name] - exact))
        transitions = saved["training_transition_counts"]
        require(transitions.sum() == budget.train * run.length, "Training transition budget differs")
        eligible = transitions.sum(1) > 0
        np.testing.assert_allclose(saved["empirical"][eligible],
                                   transitions[eligible] / transitions[eligible].sum(1, keepdims=True))
    return marker


def check_rollout(root, path, run, budget, training, probe, verified_references):
    result = read_json(path)
    start = int(path.parent.name.removeprefix("start"))
    require(0 <= start <= run.n and start == result["start"] and result["temperature"] == 1.0
            and result["count"] == budget.rollouts and tuple(map(int, result["horizons"])) == budget.horizons
            and result["checkpoint_sha256"] == training["checkpoint_sha256"]
            and result["seed"] == run.seeds["sampling"] + start * 1009, "Rollout protocol differs")
    ref = root / "reference" / f"N{run.n}_{run.chain}" / f"start{start:03d}"
    with np.load(ref / "theory.npz") as arrays:
        theory, mean, stationary = (arrays[key] for key in ("probabilities", "mean", "stationary"))
    key = (run.chain, start)
    steps = max(budget.horizons)
    if key not in verified_references:
        chain = law(run)
        reference = read_json(ref / "metrics.json")
        np.testing.assert_array_equal(theory, chain.exact_distributions(start, steps))
        np.testing.assert_allclose(mean, chain.expected_occupancy(start, steps), atol=1e-10)
        np.testing.assert_array_equal(stationary, chain.stationary_distribution())
        require(array_hash(theory) == reference["theory_sha256"], "Exact law digest differs")
        with np.load(ref / "trajectories.npz") as arrays:
            paths = arrays["paths"]
            expected = sample_paths(chain, np.full(budget.rollouts, start), steps,
                                    np.random.default_rng(reference["seed"]))
            np.testing.assert_array_equal(paths, expected)
            require(array_hash(paths) == reference["paths_sha256"], "Reference trajectory digest differs")
        verified_references.add(key)
    with np.load(path.parent / "trajectories.npz") as arrays, np.load(path.parent / "diagnostics.npz") as diagnostics:
        paths = arrays["paths"]
        require(paths.shape == (budget.rollouts, steps + 1) and paths.dtype == np.min_scalar_type(run.n)
                and np.all(paths[:, 0] == start) and np.all(paths <= run.n)
                and array_hash(paths) == result["paths_sha256"], "Generated trajectory archive differs")
        for h in budget.horizons:
            saved = result["horizons"][str(h)]
            metrics, detail = trajectory_metrics(paths, theory, mean, stationary, h)
            for metric, value in metrics.items():
                np.testing.assert_allclose(value, saved[metric], atol=1e-12, rtol=0)
            for metric, value in detail.items():
                np.testing.assert_array_equal(diagnostics[f"T{h}_{metric}"], value)
            require(theory[h, wrong_parity(start, h, run.n)].sum() == 0., "Wrong parity in the exact law")
            np.testing.assert_allclose(saved["residual_tv"],
                                       parity_residual(saved["terminal_tv"], saved["wrong_terminal_parity_rate"]))
            require(saved["first_step_tv"] == probe["probes"]["single"]["states"][start]["tv"],
                    "First-step metric differs")


def audit(root, mode, phase2_root=None, *, snapshot=False):
    additions = refinements(root)
    runs = manifest(mode, additions)
    budget = BUDGETS[mode]
    result = {"mode": mode, "planned_models": len(runs), "planned_rollouts": len(runs) * (runs[0].n + 1),
              "verified_training": 0, "verified_conditional": 0, "verified_rollouts": 0, "errors": []}
    require(read_json(root / "experiment_manifest.json") == manifest_record(mode, runs, additions),
            "Experiment manifest differs")
    common, references = set(), set()
    # Freeze the marker inventory once so a concurrent run cannot change the audit scope.
    from phase3.run_phase3 import status
    current = status(root, runs)
    if not snapshot and read_json(root / "experiment_status.json") != current:
        result["errors"].append({"error": "Saved execution status differs from completed artifact markers"})
    for index, run in enumerate(runs, start=1):
        directory = run_dir(root, run)
        expected = current["runs"][run.key]
        try:
            if not expected["trained"]:
                require(not expected["conditional"] and not expected["starts"], "Untrained model has evaluation artifacts")
                continue
            training = read_json(directory / "training.json")
            check_training(directory, run, budget, training)
            result["verified_training"] += 1
            if not expected["conditional"]:
                require(not expected["starts"], "Missing conditional results for completed rollouts")
                continue
            probe = check_conditional(root, directory, run, budget, training, common)
            result["verified_conditional"] += 1
            for start in expected["starts"]:
                path = directory / "rollouts" / f"start{start:03d}" / "metrics.json"
                check_rollout(root, path, run, budget, training, probe, references)
                result["verified_rollouts"] += 1
        except (ValueError, OSError, RuntimeError, KeyError, AssertionError) as error:
            result["errors"].append({"run_id": run.key, "error": str(error)})
        if index % 25 == 0 or index == len(runs):
            print(f"Audit {index}/{len(runs)} runs · "
                  f"{result['verified_rollouts']}/{result['planned_rollouts']} rollouts verified · "
                  f"{len(result['errors'])} discrepancies", flush=True)
    if phase2_root is not None:
        result["phase2"] = archived_phase2(phase2_root)
    result["verified_common_history_sets"] = len(common)
    result["verified_reference_starts"] = len(references)
    result["complete_scope"] = (not result["errors"] and result["verified_training"] == len(runs)
                                and result["verified_conditional"] == len(runs)
                                and result["verified_rollouts"] == result["planned_rollouts"]
                                and (mode != "formal" or read_json(root / "refinement_manifest.json")["state"]
                                     == "planned from complete coarse sweeps"))
    write_json(root / "integrity_audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=BUDGETS, default="formal")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--phase2-archive", type=Path)
    parser.add_argument("--snapshot", action="store_true", help="Verify completed markers while a run is active")
    args = parser.parse_args()
    root = args.out or RESULTS / args.mode
    torch.set_num_threads(2)
    if args.snapshot:
        result = audit(root, args.mode, args.phase2_archive, snapshot=True)
    else:
        with writer_lock(root):
            result = audit(root, args.mode, args.phase2_archive)
    print({k: v for k, v in result.items() if k != "phase2"})
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
