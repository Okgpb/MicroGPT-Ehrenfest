"""Measure one-step prediction and long rollouts across Ehrenfest experiment sizes."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from compare_outputs import generate, load_model
from ehrenfest import EhrenfestModel, empirical_distribution, total_variation
from research import score


def prepare_training(n, checkpoints, seed, out, reuse):
    settings = {
        "n": n,
        "steps": checkpoints[-1],
        "total_steps": checkpoints[-1],
        "eval_at": checkpoints,
        "seed": seed,
        "save_checkpoints": True,
    }
    if not reuse:
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("research.py")),
            "--out", str(out), "--n", str(n), "--seed", str(seed),
            "--steps", str(settings["steps"]), "--total-steps", str(settings["total_steps"]),
            "--save-checkpoints", "--eval-at", *map(str, checkpoints),
        ], check=True)
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    if any(results["config"].get(key) != value for key, value in settings.items()):
        raise ValueError(f"Training settings in {out} do not match the requested sweep")
    return results


def rollout_metrics(paths, exact_at_horizon, exact_mean, n):
    illegal = np.abs(np.diff(paths, axis=1)) != 1
    terminal = empirical_distribution(paths[:, -1], n)
    terminal_parity = (n + paths.shape[1] - 1) % 2
    return {
        "terminal_tv": total_variation(terminal, exact_at_horizon),
        "mean_rmse_balls": float(np.sqrt(np.mean((paths.mean(axis=0) - exact_mean) ** 2))),
        "illegal_step_rate": float(illegal.mean()),
        "paths_with_illegal_steps_rate": float(illegal.any(axis=1).mean()),
        "wrong_terminal_parity_rate": float((paths[:, -1] % 2 != terminal_parity).mean()),
    }


def evaluate(n, args, device, out, training_results):
    urn = EhrenfestModel(n)
    steps = args.walk_steps[-1]
    exact = urn.exact_distributions(n, steps)
    exact_mean = urn.expected_occupancy(n, steps)
    sample_seed = args.seed + 100
    reference = urn.sample_many(steps, n, args.paths, np.random.default_rng(sample_seed))
    reference_metrics = {
        horizon: rollout_metrics(reference[:, :horizon + 1], exact[horizon], exact_mean[:horizon + 1], n)
        for horizon in args.walk_steps
    }
    transition_matrix = urn.transition_matrix()
    with np.load(out / "training" / "data.npz") as data:
        test_paths = data["test"]
    exact_test_nll = float(-np.log(transition_matrix[test_paths[:, :-1], test_paths[:, 1:]]).mean())
    validation = {entry["step"]: entry["val"] for entry in training_results["history"]}

    stored_dtype = np.min_scalar_type(n)
    stored_paths = {"exact_simulator": reference.astype(stored_dtype)}
    rows = []
    for checkpoint in args.train_steps:
        model = load_model(n, torch_path=out / "training" / f"step_{checkpoint}.pt")
        test = score(model, test_paths, transition_matrix)
        if device.type == "cuda":
            model.to(device=device, dtype=torch.float32)
        paths = generate(model, args.paths, steps, n, sample_seed)
        stored_paths[f"step_{checkpoint}"] = paths.astype(stored_dtype)
        for horizon in args.walk_steps:
            rollout = rollout_metrics(paths[:, :horizon + 1], exact[horizon], exact_mean[:horizon + 1], n)
            rows.append({
                "n": n,
                "train_steps": checkpoint,
                "walk_steps": horizon,
                "paths_per_checkpoint": args.paths,
                "test_nll": test["nll"],
                "exact_test_nll": exact_test_nll,
                "validation_nll": validation[checkpoint]["nll"],
                "test_conditional_tv": test["conditional_tv"],
                "test_illegal_mass": test["illegal_mass"],
                **{f"model_{key}": value for key, value in rollout.items()},
                **{f"reference_{key}": value for key, value in reference_metrics[horizon].items()},
            })
        print(f"N={n}, update={checkpoint}: held-out TV={test['conditional_tv']:.4f}, "
              f"{steps}-step illegal rate={rollout['illegal_step_rate']:.2%}", flush=True)
    np.savez_compressed(out / "rollouts.npz", **stored_paths)
    return rows


def save_overview(rows, args):
    panels = (
        ("Training updates", "Held-out next-step TV", "train_steps", "test_conditional_tv"),
        ("Training updates", "Illegal moves in longest rollout (%)", "train_steps", "model_illegal_step_rate"),
        ("Generated steps", "Terminal TV, MicroGPT", "walk_steps", "model_terminal_tv"),
        ("Generated steps", "Terminal TV, exact simulator", "walk_steps", "reference_terminal_tv"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (xlabel, ylabel, xkey, ykey) in zip(axes.flat, panels):
        by_training = xkey == "train_steps"
        xvalues = args.train_steps if by_training else args.walk_steps
        for n in args.n:
            selected = [row for row in rows if row["n"] == n and (
                row["walk_steps"] == args.walk_steps[-1] if by_training
                else row["train_steps"] == args.train_steps[-1]
            )]
            scale = 100 if ykey == "model_illegal_step_rate" else 1
            ax.plot(xvalues, [scale * row[ykey] for row in selected], marker="o", label=f"N={n}")
        ax.set(xscale="log", xlabel=xlabel, ylabel=ylabel, ylim=(0, None))
        ax.set_xticks(xvalues, [str(value) for value in xvalues])
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(args.out / "overview.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="+", default=[30, 100, 200, 500, 1000])
    parser.add_argument("--train-steps", type=int, nargs="+", default=[100, 200, 500, 1000, 2000])
    parser.add_argument("--walk-steps", type=int, nargs="+", default=[100, 200, 500, 1000, 2000])
    parser.add_argument("--paths", type=int, default=512)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path, default=Path("results_sweep"))
    parser.add_argument("--reuse-training", action="store_true", help="use matching checkpoints already in out")
    args = parser.parse_args()
    if min(*args.n, *args.train_steps, *args.walk_steps, args.paths) < 1:
        parser.error("ball counts, update counts, rollout lengths and the number of paths must be positive")
    args.n = sorted(set(args.n))
    args.train_steps = sorted(set(args.train_steps))
    args.walk_steps = sorted(set(args.walk_steps))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "n": args.n, "train_steps": args.train_steps, "walk_steps": args.walk_steps,
        "paths_per_checkpoint": args.paths, "training_seed": args.seed, "sampling_seed": args.seed + 100,
        "rollout_initial_state": "N", "training_dtype": "float64", "rollout_device": device.type,
        "rollout_dtype": "float32" if device.type == "cuda" else "float64",
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Generating trajectories on {device}", flush=True)
    all_rows = []
    for n in args.n:
        out = args.out / f"N{n}"
        training = prepare_training(n, args.train_steps, args.seed, out / "training", args.reuse_training)
        all_rows.extend(evaluate(n, args, device, out, training))
        with (args.out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    save_overview(all_rows, args)


if __name__ == "__main__":
    main()
