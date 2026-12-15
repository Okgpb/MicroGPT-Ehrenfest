"""Plot saved MicroGPT and Ehrenfest trajectories without running either model.

The default covers N=50/100, L=10/100 runs; select L=1000 with --modes. Each figure uses
the same 1000 saved model and simulator paths for one evaluation start.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2b.protocol import manifest, run_dir


DEFAULT_MODES = ("study_n50_l10", "study_n50_l100", "study_n100_l10", "study_n100_l100")
MODES = DEFAULT_MODES + ("study_n50_l1000", "study_n100_l1000")


def state_distribution(values, n):
    return np.bincount(values.astype(np.int64), minlength=n + 1) / len(values)


def plot_saved(model_file, simulator_file, theory_file, output, *, n, length, start, run_id):
    with np.load(model_file) as archive:
        model = archive["paths"]
    with np.load(simulator_file) as archive:
        simulator = archive["paths"]
    with np.load(theory_file) as archive:
        exact = archive["theory"][:length + 1]
        exact_mean = archive["mean"][:length + 1]
    if (model.shape != simulator.shape or model.shape[1] != length + 1
            or model.shape[0] == 0 or np.any(model[:, 0] != start)
            or np.any(simulator[:, 0] != start)):
        raise ValueError(f"Incompatible saved paths: {model_file}, {simulator_file}")

    states = np.arange(n + 1)
    times = np.arange(length + 1)
    model_terminal = state_distribution(model[:, -1], n)
    simulator_terminal = state_distribution(simulator[:, -1], n)
    # Match the existing rollout diagnostics: average the latter half, t > L//2.
    tail = slice(length // 2 + 1, length + 1)
    model_occupation = state_distribution(model[:, tail].ravel(), n)
    simulator_occupation = state_distribution(simulator[:, tail].ravel(), n)
    exact_occupation = exact[tail].mean(axis=0)

    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    figure.suptitle(f"MicroGPT vs Ehrenfest | {run_id} | evaluation start={start} | "
                    f"{len(model)} paths each", fontsize=11)

    ax = axes[0, 0]
    ax.plot(times, model[0], lw=1.2, label="MicroGPT: one path")
    ax.plot(times, simulator[0], lw=1.2, label="Simulator: one path")
    ax.axhline(n / 2, color="gray", ls="--", lw=1, label="N/2")
    ax.set(title="Example paths (not paired)", xlabel="Step t", ylabel="Balls in A",
           xlim=(0, length), ylim=(-0.5, n + 0.5))
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(times, model.mean(axis=0), label="MicroGPT", lw=1.5)
    ax.plot(times, simulator.mean(axis=0), label="Simulator", lw=1.5)
    ax.plot(times, exact_mean, "k--", label="Exact expectation", lw=1.2)
    ax.set(title="Mean over saved paths", xlabel="Step t", ylabel="Mean balls in A",
           xlim=(0, length), ylim=(-0.5, n + 0.5))
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(states, exact[-1], "k--", label="Exact at T", lw=1.5)
    ax.plot(states, simulator_terminal, label="Simulator at T", lw=1.2)
    ax.plot(states, model_terminal, label="MicroGPT at T", lw=1.2)
    ax.set(title=f"Distribution at fixed T={length} (parity matters)",
           xlabel="Balls in A", ylabel="Probability", xlim=(0, n), ylim=(0, None))
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(states, exact_occupation, "k--", label="Exact finite-time average", lw=1.5)
    ax.plot(states, simulator_occupation, label="Simulator time average", lw=1.2)
    ax.plot(states, model_occupation, label="MicroGPT time average", lw=1.2)
    ax.set(title=f"State occupation, steps {length // 2 + 1}–{length} (not stationary)",
           xlabel="Balls in A", ylabel="Proportion of visited states",
           xlim=(0, n), ylim=(0, None))
    ax.legend(fontsize=8)

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=DEFAULT_MODES)
    parser.add_argument("--seed", type=int, help="Plot only this training seed")
    parser.add_argument("--training-start", help="Plot only this training start, e.g. 0 or uniform")
    parser.add_argument("--testing-start", type=int, help="Plot only this evaluation start")
    parser.add_argument("--limit", type=int, help="Stop after this many figures")
    args = parser.parse_args()
    completed = 0
    missing = 0
    for mode in args.modes:
        root = args.results / mode
        for run in manifest(mode):
            if args.seed is not None and run.seed != args.seed:
                continue
            if args.training_start is not None and str(run.start) != args.training_start:
                continue
            directory = run_dir(root, run)
            for start in (0, run.n // 4, run.n // 2, 3 * run.n // 4, run.n):
                if args.testing_start is not None and start != args.testing_start:
                    continue
                model_file = directory / "rollouts" / f"start{start:03d}" / "trajectories.npz"
                reference = root / "reference" / f"N{run.n}" / f"start{start:03d}"
                simulator_file = reference / "trajectories.npz"
                theory_file = reference / "diagnostics.npz"
                if not all(p.is_file() for p in (model_file, simulator_file, theory_file)):
                    missing += 1
                    continue
                output = directory / "plots" / f"trajectories_start{start:03d}.png"
                plot_saved(model_file, simulator_file, theory_file, output,
                           n=run.n, length=run.length, start=start, run_id=run.key)
                completed += 1
                if args.limit is not None and completed >= args.limit:
                    print(f"Saved {completed} plot(s); missing input sets: {missing}")
                    print(f"Last plot: {output}")
                    return
        print(f"Processed {mode}", flush=True)
    print(f"Saved {completed} plot(s); missing input sets: {missing}")
    print(f"Last plot: {output if completed else 'none'}")


if __name__ == "__main__":
    main()
