"""Matched mixture datasets using exact component sizes and independent splits."""

import numpy as np

from core.diagnostics import coverage
from core.common import array_hash, read_json, save_npz, write_json
from phase3.random_walks import law, sample_paths


def build_data(run, budget):
    data, membership = {}, {}
    chain = law(run)
    for split in ("train", "validation", "test"):
        count = getattr(budget, split)
        alternative, remainder = divmod(count * run.mixture_tenths, 1000)
        if split == "train" and remainder:
            raise ValueError("The training budget cannot realize the requested percentage exactly")
        if split != "train":
            alternative += int(remainder >= 500)
        order_rng, start_rng, walk_rng = map(np.random.default_rng,
                                            np.random.SeedSequence(run.seeds[split]).spawn(3))
        selected = np.zeros(count, dtype=bool)
        selected[order_rng.permutation(count)[:alternative]] = True
        candidates = (np.full(count, run.n - 1) if run.component == "odd"
                      else start_rng.integers(run.n + 1, size=count))
        starts = np.where(selected, candidates, getattr(run, "fixed_start", run.n))
        data[split] = sample_paths(chain, starts, run.length, walk_rng)
        membership[split] = selected
    return data, membership


def describe(run, data, membership):
    summaries = {}
    for split, paths in data.items():
        selected = membership[split]
        starts = paths[:, 0]
        odd = int(np.count_nonzero(starts % 2))
        rows, _, _ = coverage(paths, run.n)
        summaries[split] = {
            "fixed_component": int((~selected).sum()), "alternative_component": int(selected.sum()),
            "odd_starts": odd, "even_starts": len(paths) - odd,
            "odd_start_percent": 100 * odd / len(paths),
            "even_start_percent": 100 * (len(paths) - odd) / len(paths),
            "starting_state_histogram": np.bincount(starts, minlength=run.n + 1).tolist(),
            "input_state_counts": [r["input_count"] for r in rows],
            "target_state_counts": [r["target_count"] for r in rows],
            "input_state_coverage": sum(r["input_observed"] for r in rows) / (run.n + 1),
            "member_hash": array_hash(selected),
        }
    return {"length": run.length, "seeds": run.seeds, "component": run.component,
            "requested_percentage": run.percentage,
            "requested_uniform_percentage": run.percentage if run.component == "uniform" else 0,
            "counts": {k: len(v) for k, v in data.items()},
            "hashes": {k: array_hash(v) for k, v in data.items()}, "splits": summaries,
            "generator": "PCG64, split-specific child streams for ranks, starts and transition uniforms"}


def datasets(directory, run, budget):
    paths = directory / "dataset.npz"
    marker = directory / "dataset.json"
    if marker.exists():
        metadata = read_json(marker)
        with np.load(paths) as saved:
            data = {k: saved[k] for k in metadata["hashes"]}
            members = {k: saved[f"{k}_alternative"] for k in data}
        if describe(run, data, members) != metadata:
            raise ValueError(f"Dataset verification failed in {directory}")
        return data, metadata
    data, members = build_data(run, budget)
    metadata = describe(run, data, members)
    save_npz(paths, **data, **{f"{key}_alternative": value for key, value in members.items()})
    write_json(marker, metadata)
    return data, metadata


def common_histories(root, run, budget):
    directory = root / "reference" / f"N{run.n}_{run.chain}"
    path, marker = directory / "common_history.npz", directory / "common_history.json"
    seed = 810_003 + run.n + 1009 * (run.alpha_percent or 0)
    starts = np.repeat(np.arange(run.n + 1), budget.histories_per_start)
    if marker.exists():
        with np.load(path) as saved:
            paths = saved["paths"]
        previous = read_json(marker)
    else:
        paths = sample_paths(law(run), starts, budget.history_length, np.random.default_rng(seed))
        save_npz(path, paths=paths)
        previous = None
    metadata = {"seed": seed, "hash": array_hash(paths), "length": budget.history_length,
                "paths_per_start": budget.histories_per_start, "chain": run.chain}
    if previous is None:
        write_json(marker, metadata)
    elif (previous != metadata or paths.shape != (len(starts), budget.history_length + 1)
          or not np.array_equal(paths[:, 0], starts)):
        raise ValueError(f"Common histories failed verification in {directory}")
    return paths, metadata
