"""Generate MicroGPT trajectories and compare them with the Ehrenfest simulator."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch

from ehrenfest import EhrenfestModel
from research import MicroGPT


@torch.no_grad()
def transition_diagnostics(model, validation_paths, n):
    """Average next-state probabilities over held-out real histories at each state."""
    counts = np.zeros(n + 1, dtype=np.int64)
    up_sums = np.zeros(n + 1, dtype=np.float64)
    illegal_sums = np.zeros(n + 1, dtype=np.float64)
    for batch in np.array_split(validation_paths, max(1, (len(validation_paths) + 63) // 64)):
        current = batch[:, :-1]
        predicted = model(torch.from_numpy(current)).softmax(-1).numpy().reshape(-1, n + 1)
        states = current.ravel()
        rows = np.arange(len(states))
        up = np.where(states < n, predicted[rows, np.minimum(states + 1, n)], 0)
        down = np.where(states > 0, predicted[rows, np.maximum(states - 1, 0)], 0)
        counts += np.bincount(states, minlength=n + 1)
        up_sums += np.bincount(states, weights=up, minlength=n + 1)
        illegal_sums += np.bincount(states, weights=np.maximum(1 - up - down, 0), minlength=n + 1)
    observed = counts > 0
    return (counts, np.divide(up_sums, counts, out=np.full(n + 1, np.nan), where=observed),
            np.divide(illegal_sums, counts, out=np.full(n + 1, np.nan), where=observed))


def save_training_graph(training_results, out, *, checkpoint=None, n=None):
    history = json.loads(training_results.read_text(encoding="utf-8"))["history"]
    if checkpoint is not None:
        history = [row for row in history if row["step"] <= checkpoint]
    updates = np.array([row["step"] for row in history])
    validation = np.array([row["val"]["nll"] for row in history])
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(updates, validation, "o-", label="Validation NLL")
    title = "Validation loss during training"
    if checkpoint is not None:
        title += f"\nN={n:,} | Through update {checkpoint:,}"
        ax.set_xticks(updates)
    ax.set(title=title, xlabel="Optimizer update",
           ylabel="Average negative log-likelihood (nats)")
    ax.set_xlim(left=0)
    ax.legend()
    fig.savefig(out / "training_loss.png", dpi=170)
    plt.close(fig)
    return {"updates": updates.tolist(), "validation_nll": validation.tolist()}


def save_transition_graph(n, diagnostics, out, *, checkpoint=None):
    counts, predicted_up, illegal_mass = diagnostics
    states = np.arange(n + 1)
    theoretical_up = (n - states) / n
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    marker_size = 5 if n <= 30 else 2.5
    ax.plot(states, theoretical_up, "k--", label="Ehrenfest P(move up | state)")
    ax.plot(states, predicted_up, "o-", markersize=marker_size, linewidth=1,
            label="MicroGPT P(move up | state)")
    ax.plot(states, illegal_mass, "s-", markersize=marker_size, linewidth=1,
            label="MicroGPT probability of illegal moves")
    title = "Next-step predictions by current state (validation paths)"
    if checkpoint is not None:
        title += f"\nN={n:,} | {checkpoint:,} updates"
    covered = np.count_nonzero(counts)
    if covered < len(states):
        title += f" | Validation covers {covered:,}/{len(states):,} states"
    ax.set(title=title, xlabel="Current number of balls in A", ylabel="Predicted probability",
           ylim=(-0.03, 1.03))
    if n <= 12:
        ax.set_xticks(states)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.legend()
    fig.savefig(out / "transition_probabilities.png", dpi=170)
    plt.close(fig)
    return {
        "state": states.tolist(),
        "validation_prediction_counts": counts.tolist(),
        "theoretical_up": theoretical_up.tolist(),
        "microgpt_up": [float(p) if count else None for p, count in zip(predicted_up, counts)],
        "microgpt_illegal_mass": [float(p) if count else None for p, count in zip(illegal_mass, counts)],
    }


def load_model(n, torch_path=None, value_path=None):
    model = MicroGPT(n).double()
    if torch_path:
        model.load_state_dict(torch.load(torch_path, map_location="cpu", weights_only=True))
    else:
        with np.load(value_path) as saved:
            for name, parameter in model.named_parameters():
                parameter.data.copy_(torch.from_numpy(saved[name.removesuffix(".weight")]).to(parameter.dtype))
    model.eval()
    return model


@torch.no_grad()
def generate(model, count, steps, initial, seed):
    device = model.wte.weight.device
    generator = torch.Generator(device=device).manual_seed(seed)
    paths = torch.empty((count, steps + 1), dtype=torch.long, device=device)
    paths[:, 0] = initial
    for t in range(1, steps + 1):
        context = paths[:, max(0, t - model.context):t]
        probabilities = model(context, last_only=True)[:, 0].softmax(-1)
        paths[:, t:t + 1] = torch.multinomial(probabilities, 1, generator=generator)
    return paths.cpu().numpy()


def plot_state_distributions(ax, n, distributions):
    states = np.arange(n + 1)
    for index, (label, probabilities) in enumerate(distributions):
        if n <= 100:
            ax.bar(states + (index - 1) * 0.25, probabilities, width=0.25, label=label)
        else:
            ax.stairs(probabilities, np.arange(n + 2) - 0.5, label=label, alpha=0.85)


def save_comparison_graph(urn, paths, long_paths, exact_distribution, exact_mean, burn_in, out,
                          *, checkpoint=None):
    steps = len(exact_mean) - 1
    time = np.arange(steps + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), constrained_layout=True)
    for name, path in paths.items():
        axes[0, 0].plot(time, path[0], label=name, alpha=0.8, linewidth=1)
        axes[0, 1].plot(time, path.mean(axis=0), label=name)
    axes[0, 0].axhline(urn.n / 2, linestyle="--", color="gray", label="N/2")
    axes[0, 1].plot(time, exact_mean, "k--", label="Exact mean")
    axes[0, 0].set(title="Random walk of number of balls in box A", xlabel="Time step", ylabel="X(t)",
                   ylim=(-0.5, urn.n + 0.5))
    axes[0, 1].set(title="Mean reversion", xlabel="Time step", ylabel="Expected number in A")
    terminal = [("Exact Pr(X_T=i)", exact_distribution)]
    occupation = [("Stationary Binomial(N, 1/2)", urn.stationary_distribution())]
    for name in ("Exact simulator", "MicroGPT"):
        frequency = np.bincount(paths[name][:, -1], minlength=urn.n + 1) / len(paths[name])
        terminal.append((f"{name} Pr(X_T=i)", frequency))
        retained = long_paths[name][burn_in + 1:]
        occupation.append((f"{name} time occupation", np.bincount(retained, minlength=urn.n + 1) / len(retained)))
    plot_state_distributions(axes[1, 0], urn.n, terminal)
    plot_state_distributions(axes[1, 1], urn.n, occupation)
    axes[1, 0].set(title=f"Distribution at fixed T={steps:,} (parity matters)",
                   xlabel="Number in A", ylabel="Probability")
    axes[1, 1].set(title=f"Time occupation after {burn_in:,}-step burn-in vs. stationary law",
                   xlabel="Number in A", ylabel="Probability")
    title = f"Ehrenfest model vs MicroGPT | N={urn.n:,} labelled balls"
    if checkpoint is not None:
        title += f" | {checkpoint:,} training updates | {steps:,} generated steps"
    fig.suptitle(title, fontsize=14)
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--torch", type=Path, required=True, help="final.pt from research.py")
    p.add_argument("--value", type=Path, help="optional Value weights for internal comparisons")
    p.add_argument("--training-results", type=Path, help="results.json with validation history")
    p.add_argument("--validation-data", type=Path, help="data.npz with independent validation paths")
    p.add_argument("--out", type=Path, default=Path("comparison"))
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--stationary-steps", type=int, default=3000)
    p.add_argument("--burn-in", type=int, default=300)
    p.add_argument("--seed", type=int, default=777)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    urn = EhrenfestModel(a.n)
    if a.steps < 1 or a.count < 1 or not 0 <= a.burn_in < a.stationary_steps:
        raise ValueError("invalid count, steps, or burn-in")
    paths = {
        "MicroGPT": generate(load_model(a.n, torch_path=a.torch), a.count, a.steps, a.n, a.seed),
        "Exact simulator": urn.sample_many(a.steps, a.n, a.count, np.random.default_rng(a.seed)),
    }
    if a.value:
        paths["Value reference"] = generate(load_model(a.n, value_path=a.value),
                                            a.count, a.steps, a.n, a.seed)
    model_long = generate(load_model(a.n, torch_path=a.torch), 1,
                          a.stationary_steps, a.n, a.seed + 1)[0]
    simulator_long = urn.sample_trajectory(a.stationary_steps, a.n,
                                           np.random.default_rng(a.seed + 1)).states
    exact_distribution = urn.exact_distributions(a.n, a.steps)[-1]
    exact_mean = urn.expected_occupancy(a.n, a.steps)
    long_paths = {"MicroGPT": model_long, "Exact simulator": simulator_long}
    save_comparison_graph(urn, paths, long_paths, exact_distribution, exact_mean, a.burn_in, a.out)
    metrics = {}
    for name, path in paths.items():
        final = np.bincount(path[:, -1], minlength=a.n + 1) / len(path)
        metrics[name] = {
            "illegal_transition_rate": float(np.mean(np.abs(np.diff(path, axis=1)) != 1)),
            "final_distribution_tv": float(np.abs(final - exact_distribution).sum() / 2),
            "mean_rmse": float(np.sqrt(np.mean((path.mean(axis=0) - exact_mean) ** 2))),
        }
    np.savez_compressed(a.out / "trajectories.npz", **{name.replace(" ", "_"): x for name, x in paths.items()},
                        microgpt_long=model_long, simulator_long=simulator_long)
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if a.training_results is not None:
        save_training_graph(a.training_results, a.out)
    if a.validation_data is not None:
        with np.load(a.validation_data) as saved:
            validation_paths = saved["val"].copy()
        diagnostics = transition_diagnostics(load_model(a.n, torch_path=a.torch), validation_paths, a.n)
        transitions = save_transition_graph(a.n, diagnostics, a.out)
        (a.out / "transition_probabilities.json").write_text(json.dumps(transitions, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__": main()
