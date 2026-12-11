"""Free generation and chain-specific reference archives, split by test start."""

from functools import lru_cache
from time import perf_counter

import numpy as np

from phase2.protocol import array_hash, read_json, save_npz, write_json
from phase2.rollout import rollout_dir, trajectory_metrics
from phase3.random_walks import law, sample_paths, wrong_parity


@lru_cache(maxsize=8)
def reference(root, run, start, budget):
    directory = root / "reference" / f"N{run.n}_{run.chain}" / f"start{start:03d}"
    marker = directory / "metrics.json"
    seed = 820_009 + run.n * 1009 + start + 1_000_003 * (run.alpha_percent or 0)
    chain = law(run)
    if marker.exists():
        with np.load(directory / "theory.npz") as saved:
            theory, mean, stationary = (saved[key] for key in ("probabilities", "mean", "stationary"))
        return theory, mean, stationary, read_json(marker)
    steps = max(budget.horizons)
    theory = chain.exact_distributions(start, steps)
    mean, stationary = np.einsum("ts,s->t", theory, np.arange(run.n + 1)), chain.stationary_distribution()
    paths = sample_paths(chain, np.full(budget.rollouts, start), steps, np.random.default_rng(seed))
    summary = {str(h): trajectory_metrics(paths, theory, mean, stationary, h)[0] for h in budget.horizons}
    save_npz(directory / "theory.npz", probabilities=theory, mean=mean, stationary=stationary)
    save_npz(directory / "trajectories.npz", paths=paths)
    result = {"seed": seed, "paths_sha256": array_hash(paths), "horizons": summary,
              "theory_sha256": array_hash(theory)}
    write_json(marker, result)
    return theory, mean, stationary, result


def parity_residual(terminal_tv, wrong_rate, tolerance=1e-12):
    difference = terminal_tv - wrong_rate
    if difference < -tolerance:
        raise ValueError(f"Terminal TV {terminal_tv} below wrong-parity mass {wrong_rate}")
    return max(0., difference)


def evaluate(root, directory, run, budget, start, sample, conditional, training, engine):
    began = perf_counter()
    destination = rollout_dir(directory, start)
    marker = destination / "metrics.json"
    if marker.exists():
        saved = read_json(marker)
        if saved["checkpoint_sha256"] != training["checkpoint_sha256"]:
            raise ValueError(f"Rollout checkpoint mismatch in {destination}")
        return saved
    paths, seed, seconds, peak = sample
    theory, mean, stationary, ref = reference(root, run, start, budget)
    fields, detail = {}, {}
    for horizon in budget.horizons:
        if np.any(theory[horizon, wrong_parity(start, horizon, run.n)] != 0):
            raise ValueError("Exact law violates fixed-time parity")
        metrics, arrays = trajectory_metrics(paths, theory, mean, stationary, horizon)
        fields[str(horizon)] = {
            **metrics, "residual_tv": parity_residual(metrics["terminal_tv"], metrics["wrong_terminal_parity_rate"]),
            "first_step_tv": conditional["probes"]["single"]["states"][start]["tv"],
            "empirical_first_step_tv": float(arrays["time_tv"][1]),
            **{f"reference_{key}": value for key, value in ref["horizons"][str(horizon)].items()},
        }
        detail.update({f"T{horizon}_{key}": value for key, value in arrays.items()})
    save_npz(destination / "trajectories.npz", paths=paths)
    save_npz(destination / "diagnostics.npz", **detail)
    result = {"checkpoint_sha256": training["checkpoint_sha256"], "seed": seed, "start": start,
              "paths_sha256": array_hash(paths), "count": budget.rollouts,
              "temperature": 1.0, "seconds": seconds, "peak_cuda_bytes": peak,
              "inference_engine": engine, "archive_seconds": perf_counter() - began,
              "transitions_per_second": budget.rollouts * max(budget.horizons) / seconds,
              "horizons": fields}
    write_json(marker, result)
    return result
