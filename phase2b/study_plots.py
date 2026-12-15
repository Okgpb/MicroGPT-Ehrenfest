"""Plot conditional transition laws, illegal mass, and training-state coverage."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2b.protocol import BUDGETS, manifest, read_json, run_dir


def analyze(root, mode):
    rows = []
    target = root / "diagnostics"
    target.mkdir(parents=True, exist_ok=True)
    for run in manifest(mode):
        path = run_dir(root, run) / "conditional.json"
        if not path.exists():
            continue
        data = read_json(path)
        states = np.arange(run.n + 1)
        single = data["probes"]["single"]["states"]
        history = data["probes"]["common_history"]["states"]
        counts = np.array([r["input_count"] for r in data["coverage"]])
        figure, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
        axes[0].plot(states, (run.n - states) / run.n, "k--", label="Exact P(up | state)")
        for name, records in (("Isolated state", single), ("History average", history)):
            axes[0].plot(states, [r["up"] for r in records], label=name)
            axes[1].plot(states, [r["illegal_mass"] for r in records], label=name)
        axes[0].set(ylabel="Probability of moving up", ylim=(0, 1))
        axes[1].set(ylabel="Probability of illegal move", ylim=(0, 1))
        axes[2].bar(states, counts, width=0.9)
        axes[2].set(xlabel="Current state", ylabel="Training input count", yscale="symlog")
        for ax in axes[:2]:
            ax.legend(fontsize=8)
        axes[0].set_title(run.key)
        figure.tight_layout()
        figure.savefig(target / f"{run.key}.png", dpi=150)
        plt.close(figure)
        for state in (0, run.n):
            rows.append({"run_id": run.key, "n": run.n, "length": run.length,
                         "training_start": run.start, "seed": run.seed, "testing_start": state,
                         "training_input_count": int(counts[state]),
                         "model_first_step_up": single[state]["up"],
                         "exact_first_step_up": (run.n - state) / run.n,
                         "model_first_step_illegal_mass": single[state]["illegal_mass"]})
    if not rows:
        raise ValueError("No completed conditional evaluations found")
    with (target / "boundary_first_step.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows) // 2} conditional diagnostic plots")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(m for m in BUDGETS if m.startswith("study_n")), required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    analyze((args.out or Path(__file__).with_name("results") / args.mode).resolve(), args.mode)


if __name__ == "__main__":
    main()
