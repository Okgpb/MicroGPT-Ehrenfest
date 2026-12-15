"""Compare start-N and start-0 rollouts under Ehrenfest reflection symmetry."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.random_walk import EhrenfestModel
from phase2b.protocol import BUDGETS, manifest, run_dir


def distributions(paths, n):
    """Empirical P(X_t=i), including the initial state."""
    counts = np.zeros((paths.shape[1], n + 1), dtype=np.int64)
    for t in range(paths.shape[1]):
        counts[t] = np.bincount(paths[:, t].astype(np.int64), minlength=n + 1)
    return counts / len(paths)


def tv(a, b):
    return 0.5 * np.abs(a - b).sum(axis=1)


def analyze(root, mode):
    runs = manifest(mode)
    n = runs[0].n
    length = runs[0].length
    urn = EhrenfestModel(n)
    exact_n = urn.exact_distributions(n, length)
    exact_zero = urn.exact_distributions(0, length)
    reference = {}
    for start in (0, n):
        path = root / "reference" / f"N{n}" / f"start{start:03d}" / "trajectories.npz"
        if not path.exists():
            raise FileNotFoundError(f"Run both boundary rollouts before symmetry analysis: {path}")
        with np.load(path) as saved:
            reference[start] = distributions(saved["paths"], n)
    rows = []
    transition_rows = []
    for run in runs:
        directory = run_dir(root, run) / "rollouts"
        files = [directory / f"start{start:03d}" / "trajectories.npz" for start in (0, n)]
        if not all(path.exists() for path in files):
            continue
        model = {}
        for start, path in zip((0, n), files):
            with np.load(path) as saved:
                model[start] = distributions(saved["paths"], n)
        curves = {
            "model_mirror_tv": tv(model[n], model[0][:, ::-1]),
            "simulator_mirror_tv": tv(reference[n], reference[0][:, ::-1]),
            "exact_mirror_tv": tv(exact_n, exact_zero[:, ::-1]),
            "model_start_n_vs_exact_tv": tv(model[n], exact_n),
            "model_start_zero_vs_exact_tv": tv(model[0], exact_zero),
        }
        transition_file = run_dir(root, run) / "conditional_probabilities.npz"
        transition_curves = {}
        if transition_file.exists():
            with np.load(transition_file) as saved:
                for probe in ("single", "common_history"):
                    matrix = saved[probe]
                    states = np.arange(n)
                    gap = np.abs(matrix[states, states + 1]
                                 - matrix[n - states, n - states - 1])
                    transition_curves[probe] = gap
                    for state, value in enumerate(gap):
                        transition_rows.append({"run_id": run.key, "probe": probe,
                                                "state": state, "mirror_up_down_gap": float(value)})
        for t in range(length + 1):
            rows.append({"run_id": run.key, "n": n, "length": length,
                         "training_start": run.start, "seed": run.seed, "step": t,
                         **{name: float(value[t]) for name, value in curves.items()}})
        figure, axes = plt.subplots(3, 1, figsize=(9, 10))
        for name, label in (("model_mirror_tv", "MicroGPT mirror gap"),
                            ("simulator_mirror_tv", "Simulator sampling gap"),
                            ("exact_mirror_tv", "Exact theory: zero")):
            axes[0].plot(curves[name], label=label)
        for name, label in (("model_start_n_vs_exact_tv", "MicroGPT from N vs theory"),
                            ("model_start_zero_vs_exact_tv", "MicroGPT from 0 vs theory")):
            axes[1].plot(curves[name], label=label)
        for ax in axes[:2]:
            ax.set(ylabel="Total variation distance", ylim=(0, 1))
            ax.legend(fontsize=8)
        axes[0].set(title=f"Reflection symmetry | {run.key}")
        axes[1].set(xlabel="Generated step")
        for probe, gap in transition_curves.items():
            axes[2].plot(np.arange(n), gap, label=f"{probe} histories")
        axes[2].axhline(0, color="black", linestyle="--", label="Exact theory: zero")
        axes[2].set(xlabel="Current state i", ylabel="Absolute mirror transition gap",
                    ylim=(0, 1))
        axes[2].legend(fontsize=8)
        figure.tight_layout()
        target = root / "symmetry" / f"{run.key}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(target, dpi=150)
        plt.close(figure)
    if not rows:
        raise ValueError("No complete start-0/start-N rollout pairs found")
    with (root / "symmetry" / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if transition_rows:
        with (root / "symmetry" / "transition_mirror.csv").open(
                "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(transition_rows[0]))
            writer.writeheader()
            writer.writerows(transition_rows)
    print(f"Saved {len(set(row['run_id'] for row in rows))} symmetry plots")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(m for m in BUDGETS if m.startswith("study_n")), required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    analyze((args.out or Path(__file__).with_name("results") / args.mode).resolve(), args.mode)


if __name__ == "__main__":
    main()
