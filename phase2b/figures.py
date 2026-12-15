"""Scientific plots rebuilt entirely from saved numerical results."""

from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

from core.random_walk import EhrenfestModel
from phase2b.rollout import rollout_dir


COLORS = {"variable_context": "#185782", "fixed_context": "#b84024",
          "exact": "#252c31", "empirical": "#58773e"}
MISSING = "#e8ebee"
STRATEGY_LABEL = {"variable_context": "Variable", "fixed_context": "Fixed"}


def values(rows, field):
    return np.asarray([np.nan if row.get(field) is None else row[field] for row in rows], dtype=float)


def mean_sd(rows, field):
    present = values(rows, field)
    present = present[np.isfinite(present)]
    if not present.size:
        return np.nan, np.nan
    return present.mean(), present.std(ddof=1) if present.size > 1 else 0.0


def save(fig, path, title):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, fontsize=13, weight="semibold")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def conditional_figures(directory, run, data, coverage_rows, probes):
    exact = data["exact"]
    x = np.arange(run.n + 1)
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), layout="constrained", sharex=True)
    for column, name in enumerate(("single", "common_history")):
        for i, (metric, label, truth) in enumerate((
            ("up", "Upward probability", (run.n - x) / run.n),
            ("down", "Downward probability", x / run.n),
            ("illegal_mass", "Illegal mass", np.zeros_like(x)),
        )):
            ax = axes[i, column]
            predicted = values(probes[name]["states"], metric)
            ax.plot(x, truth, "--", color=COLORS["exact"], label="Exact")
            ax.plot(x, values(probes["empirical"]["states"], metric),
                    color=COLORS["empirical"], lw=1.1, label="Empirical")
            ax.plot(x, predicted, color=COLORS[run.strategy], label="MicroGPT")
            for group, marker, color in (("rare", "^", "#a26506"), ("unseen", "x", "#6f406c")):
                selected = np.array([row["coverage_group"] == group for row in coverage_rows])
                ax.scatter(x[selected], predicted[selected], marker=marker, s=13, color=color, label=group)
            ax.set(ylabel=label, ylim=(-0.045, 1.045))
        axes[0, column].set_title("Single-state probe" if column == 0 else "Common real histories")
        axes[-1, column].set_xlabel("Current state")
    axes[0, 0].legend(fontsize=7, ncols=2)
    save(fig, directory / "conditional_curves.png", run.key)

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    for ax, matrix, label in zip(axes.flat, (
        exact, data["single"], data["common_history"], data["empirical"],
        abs(exact - data["single"]), abs(exact - data["common_history"]),
    ), ("Exact", "Single-state probabilities", "History-averaged probabilities",
        "Empirical transition counts", "Single-state absolute error", "History-averaged absolute error")):
        color = ax.imshow(matrix, origin="lower", vmin=0, vmax=1, cmap="magma", interpolation="nearest")
        ax.set(title=label, xlabel="Next state", ylabel="Current state")
    fig.colorbar(color, ax=axes, shrink=0.76)
    save(fig, directory / "transition_matrices.png", run.key)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for ax in axes[:2]:
        for group, color in (("observed", "#185782"), ("rare", "#a26506"), ("unseen", "#6f406c")):
            use = [row["coverage_group"] == group for row in coverage_rows]
            ax.scatter(x[use], values(coverage_rows, "input_count")[use], label=group, s=16, color=color)
        ax.set(xlabel="Input state", ylabel="Training input count")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[0].legend(fontsize=8)
    tv = values(probes["single"]["states"], "tv")
    axes[2].scatter(values(coverage_rows, "input_count"), tv, c=x, cmap="viridis", s=17)
    axes[2].set(xscale="symlog", xlabel="Training input count", ylabel="Single-state TV")
    save(fig, directory / "coverage.png", run.key)


def cross_start_figures(root, configs, rollout, conditional, horizons):
    for (n, length, strategy), starts in configs.items():
        for horizon in horizons:
            rows = [r for r in rollout if (r["n"], r["length"], r["strategy"], r["horizon"]) ==
                    (n, length, strategy, horizon)]
            singles = [r for r in conditional if (r["n"], r["length"], r["strategy"], r["probe"]) ==
                       (n, length, strategy, "single")]
            groups, singles_by_state = defaultdict(list), defaultdict(list)
            for row in rows:
                groups[row["start"], row["testing_start"]].append(row)
            for row in singles:
                singles_by_state[row["start"], row["state"]].append(row)
            if not rows and not singles:
                continue
            for compact in (False, True):
                test_starts = list(dict.fromkeys((0, n // 4, n // 2, 3 * n // 4, n))) if compact else list(range(n + 1))
                fig, axes = plt.subplots(5, 1, figsize=(10, 10.5), layout="constrained", sharex=True)
                for ax, metric, label in zip(axes, (
                    "illegal_transition_rate", "terminal_tv", "mean_trajectory_rmse", "tv", "fraction_with_illegal",
                ), ("Illegal transition rate", "Terminal TV", "Mean trajectory RMSE",
                    "First-step conditional TV", "Fraction with illegal moves")):
                    source = singles_by_state if metric == "tv" else groups
                    grid = np.asarray([[mean_sd(source[(s, t)], metric)[0] for t in test_starts] for s in starts])
                    color_map = plt.get_cmap("viridis").with_extremes(bad=MISSING)
                    if metric == "illegal_transition_rate":
                        scale = {"norm": PowerNorm(gamma=0.35, vmin=0, vmax=1)}
                    else:
                        scale = {"vmin": 0, "vmax": None if metric == "mean_trajectory_rmse" else 1}
                    color = ax.imshow(grid, cmap=color_map, aspect="auto", interpolation="nearest", **scale)
                    ax.set(yticks=range(len(starts)), yticklabels=starts, title=label, ylabel="Train start")
                    ticks = [0, 0.001, 0.01, 0.1, 0.5, 1] if metric == "illegal_transition_rate" else None
                    fig.colorbar(color, ax=ax, pad=0.01, ticks=ticks)
                    if compact:
                        for i, j in np.ndindex(grid.shape):
                            value = grid[i, j]
                            if not np.isfinite(value):
                                continue
                            label = f"{value:.1%}" if metric in ("illegal_transition_rate", "fraction_with_illegal") else f"{value:.2f}"
                            ax.text(j, i, label, ha="center", va="center", fontsize=8,
                                    color="white" if color.norm(value) < 0.44 else "#172b38")
                spacing = 1 if compact else max(1, n // 10)
                axes[-1].set(xticks=range(0, len(test_starts), spacing),
                             xticklabels=test_starts[::spacing], xlabel="Test start")
                variant = "key_starts" if compact else "all_starts"
                save(fig, root / "figures" / "cross_start" / f"N{n}_L{length}_{strategy}_T{horizon}_{variant}.png",
                     f"N={n} · L={length} · {STRATEGY_LABEL[strategy]} · T={horizon} · available-seed means")


def boundary_figures(root, run, directory, condition, budget):
    start = 0
    selected = rollout_dir(directory, start)
    if not (selected / "metrics.json").is_file():
        return
    steps = max(budget.horizons)
    ref = root / "reference" / f"N{run.n}" / "start000"
    with (np.load(selected / "trajectories.npz") as model_files,
          np.load(ref / "trajectories.npz") as reference_files,
          np.load(selected / "diagnostics.npz") as diag,
          np.load(ref / "diagnostics.npz") as exact_diag,
          np.load(directory / "conditional_probabilities.npz") as conditional):
        model = model_files["paths"]
        reference = reference_files["paths"]
        time = np.arange(steps + 1)
        fig, axes = plt.subplots(3, 3, figsize=(14, 10), layout="constrained")
        representative = (0, 1, 2)
        for index in representative:
            axes[0, 0].plot(time, model[index], lw=0.75, alpha=0.75)
            axes[0, 1].plot(time, reference[index], lw=0.75, alpha=0.75)
        for ax, title in zip(axes[0, :2], ("Generated paths (indices 0–2)", "Simulator paths (indices 0–2)")):
            ax.set(title=title, ylim=(-1, run.n + 1), xlabel="Transition", ylabel="State")
        axes[0, 2].plot(time, model.mean(0), label="MicroGPT")
        axes[0, 2].plot(time, reference.mean(0), label="Simulator")
        axes[0, 2].plot(time, exact_diag["mean"], "k--", label="Exact")
        axes[0, 2].set(title="Mean trajectory", xlabel="Transition", ylabel="Mean state")
        axes[0, 2].legend(fontsize=8)
        jump = diag[f"T{steps}_illegal_absolute_jump_counts"]
        axes[1, 0].bar(np.arange(len(jump)), jump)
        axes[1, 0].set(title="Illegal jump sizes", xlabel="Absolute state change", ylabel="Count")
        axes[1, 0].set_yscale("symlog", linthresh=1)
        axes[1, 1].plot(conditional["single"][start], label="MicroGPT")
        axes[1, 1].plot(conditional["exact"][start], "k--", label="Exact")
        axes[1, 1].set(title="First-step distribution", xlabel="Next state", ylabel="Probability")
        axes[1, 1].legend(fontsize=8)
        for data, label in ((diag[f"T{steps}_time_distributions"][-1], "MicroGPT"),
                            (exact_diag[f"T{steps}_time_distributions"][-1], "Simulator"),
                            (exact_diag["theory"][-1], "Exact")):
            axes[1, 2].plot(data, label=label)
        axes[1, 2].set(title=f"Fixed-time law (T={steps})", xlabel="Terminal state", ylabel="Probability")
        axes[1, 2].legend(fontsize=8)
        axes[2, 0].plot(time, diag[f"T{steps}_legality_survival"], label="MicroGPT")
        axes[2, 0].plot(time, exact_diag[f"T{steps}_legality_survival"], "k--", label="Simulator")
        axes[2, 0].set(title="Probability of remaining legal", xlabel="Transition", ylabel="Fraction")
        axes[2, 0].legend(fontsize=8)
        for name, label in (("single", "Single state"), ("common_history", "Real histories")):
            axes[2, 1].plot(values(condition["probes"][name]["states"], "tv"), label=label)
        axes[2, 1].set(title="Conditional error", xlabel="Current state", ylabel="TV")
        axes[2, 1].legend(fontsize=8)
        for data, label in ((diag[f"T{steps}_occupation"], "MicroGPT"),
                            (exact_diag[f"T{steps}_occupation"], "Simulator"),
                            (exact_diag["stationary"], "Stationary")):
            axes[2, 2].plot(data, label=label)
        axes[2, 2].set(title="Time occupation over latter half", xlabel="State", ylabel="Probability")
        axes[2, 2].legend(fontsize=8)
        dest = root / "figures" / "critical_generalization" / f"train{run.n}_test0" / run.key
        save(fig, dest / "boundary_generalization.png", f"Train from {run.n} → test from 0 · {run.key}")

        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        urn = EhrenfestModel(run.n)
        for ax, source, label in ((axes[0, 0], model, "MicroGPT"), (axes[0, 0], reference, "Simulator")):
            ax.plot(time, source[0], label=label, lw=0.8)
            axes[0, 1].plot(time, source.mean(0), label=label)
            axes[1, 0].plot(np.bincount(source[:, -1], minlength=run.n + 1) / len(source), label=label)
        axes[0, 1].plot(time, exact_diag["mean"], "k--", label="Exact mean")
        axes[1, 0].plot(exact_diag["theory"][-1], "k--", label="Exact fixed-time law")
        axes[1, 1].plot(diag[f"T{steps}_occupation"], label="MicroGPT")
        axes[1, 1].plot(exact_diag[f"T{steps}_occupation"], label="Simulator")
        axes[1, 1].plot(urn.stationary_distribution(), "k--", label="Stationary")
        for ax, title, x_label in zip(axes.flat,
                                      ("Generated and simulator paths", "Mean reversion",
                                       f"Fixed-time distribution at T={steps}", "Latter-half time occupation"),
                                      ("Transition", "Transition", "State", "State")):
            ax.set(title=title, xlabel=x_label)
            ax.legend(fontsize=8)
        save(fig, dest / "four_panel_comparison.png", run.key)
    return dest


def paired_figure(root, n, length, starts, training, summary, rollout, histories):
    selection = lambda rows: [r for r in rows if (r["n"], r["length"]) == (n, length)]
    pairs = defaultdict(dict)
    for metric, source in (
        ("state_balanced_tv", selection(summary)),
        ("training_window_nll", selection(training)),
        ("fit_seconds", selection(training)),
        ("parameter_count", selection(training)),
        ("peak_cuda_bytes", selection(training)),
        ("illegal_transition_rate", selection(rollout)),
        ("transitions_per_second", selection(rollout)),
    ):
        for row in source:
            if row.get(metric) is not None:
                base = (row["seed"], row.get("testing_start"), row.get("horizon"))
                pairs[metric, row["start"], base][row["strategy"]] = row[metric]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
    for ax, (metric, label, scale) in zip(axes.flat, (
        ("state_balanced_tv", "Common-history balanced TV", 1),
        ("training_window_nll", "Final training-window NLL", 1), ("fit_seconds", "Fitting seconds", 1),
        ("parameter_count", "Model parameters", 1), ("peak_cuda_bytes", "Peak allocated GPU MiB", 2 ** 20),
        ("illegal_transition_rate", "Generated illegal transition rate", 1),
        ("transitions_per_second", "Generated transitions/s", 1),
    )):
        offsets = (-0.16, 0.16)
        for index, start in enumerate(starts):
            by_seed = defaultdict(list)
            for (field, condition, (seed, _, _)), pair in pairs.items():
                if field == metric and condition == start and len(pair) == 2:
                    by_seed[seed].append(pair)
            if not by_seed:
                continue
            groups = [[np.mean([pair[strategy] for pair in matched]) / scale
                       for matched in by_seed.values()] for strategy in STRATEGY_LABEL]
            positions = [index + delta for delta in offsets]
            for a, b in zip(*groups):
                ax.plot(positions, [a, b], color="#a4adb4", alpha=0.45, lw=0.65)
            for position, strategy, series in zip(positions, STRATEGY_LABEL, groups):
                ax.scatter(position, np.mean(series), color=COLORS[strategy], s=27,
                           label=STRATEGY_LABEL[strategy] if index == 0 else None, zorder=3)
        ax.set(title=label, xticks=range(len(starts)), xticklabels=starts, xlabel="Training start")
    axes[0, 0].legend(fontsize=8)
    ax = axes.flat[-1]
    for strategy, label in STRATEGY_LABEL.items():
        matched = [entry for (balls, size, start, seed), pair in histories.items()
                   if (balls, size) == (n, length) and len(pair) == 2 for entry in [pair[strategy]]]
        if matched:
            updates = [point["step"] for point in matched[0]]
            val = np.asarray([[point["validation_window_nll"] for point in entry] for entry in matched])
            ax.plot(updates, val.mean(0), "o-", color=COLORS[strategy], label=label)
    ax.set(title="Validation window NLL", xlabel="Optimizer updates", ylabel="Nats per token")
    if ax.lines:
        ax.legend(fontsize=7)
    save(fig, root / "figures" / "context" / f"N{n}_L{length}.png",
         f"Paired context comparison · N={n} · L={length}")


def curve_comparisons(root, configs, probes, occupancy, rollout):
    for (n, length, strategy), starts in configs.items():
        rows = [r for r in probes if (r["n"], r["length"], r["strategy"], r["probe"]) ==
                (n, length, strategy, "common_history")]
        cover = [r for r in occupancy if (r["n"], r["length"], r["strategy"]) == (n, length, strategy)]
        if not rows:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True)
        for start in starts:
            prob_groups, occupancy_groups = defaultdict(list), defaultdict(list)
            for row in rows:
                if row["start"] == start:
                    prob_groups[row["state"]].append(row)
            for row in cover:
                if row["start"] == start:
                    occupancy_groups[row["state"]].append(row)
            for ax, source, metric, ylabel in (
                (axes[0, 0], occupancy_groups, "occupancy", "Training time occupancy"),
                (axes[0, 1], occupancy_groups, "input_count", "Training input count"),
                (axes[1, 0], prob_groups, "up", "Mean upward probability"),
                (axes[1, 1], prob_groups, "tv", "Mean conditional TV"),
            ):
                if source:
                    ax.plot([mean_sd(source[x], metric)[0] for x in range(n + 1)], label=str(start))
                ax.set(ylabel=ylabel, xlabel="State")
        axes[1, 0].plot(np.linspace(1, 0, n + 1), "k--", label="Exact")
        axes[1, 0].legend(fontsize=8, title="Training start")
        save(fig, root / "figures" / "training_start" / f"N{n}_L{length}_{strategy}.png",
             f"Training start comparison · N={n} · L={length} · {STRATEGY_LABEL[strategy]}")
        other = "fixed_context" if strategy == "variable_context" else "variable_context"
        if strategy == "fixed_context" and (n, length, other) in configs:
            selected = [r for r in probes if r["n"] == n and r["length"] == length and
                        r["probe"] in ("single", "common_history")]
            curve_by_pair = defaultdict(list)
            for row in selected:
                curve_by_pair[row["start"], row["probe"], row["strategy"], row["state"]].append(row)
            fig, axes = plt.subplots(len(starts), 3, figsize=(12, max(3.4, 2.7 * len(starts))),
                                     layout="constrained", sharex=True, squeeze=False)
            for index, start in enumerate(starts):
                for column, metric in enumerate(("up", "down", "tv")):
                    ax = axes[index, column]
                    for name, color in COLORS.items():
                        if name not in STRATEGY_LABEL:
                            continue
                        for method, line in (("single", ":"), ("common_history", "-")):
                            groups = [curve_by_pair[start, method, name, x] for x in range(n + 1)]
                            if any(groups):
                                ax.plot([mean_sd(group, metric)[0] for group in groups], linestyle=line,
                                        color=color, label=f"{STRATEGY_LABEL[name]} · {method.replace('_', ' ')}")
                    if metric != "tv":
                        ax.plot(np.linspace(1, 0, n + 1) if metric == "up" else np.linspace(0, 1, n + 1),
                                "k--", lw=0.8, label="Exact")
                    ax.set(ylabel=f"Start {start}" if column == 0 else "",
                           title={"up": "Upward", "down": "Downward", "tv": "Conditional TV"}[metric]
                           if index == 0 else None)
            axes[0, 0].legend(fontsize=6)
            save(fig, root / "figures" / "context" / f"N{n}_L{length}_conditional.png",
                 f"Conditional probabilities by context · N={n} · L={length}")

    for n in sorted({key[0] for key in configs}):
        lengths = sorted({key[1] for key in configs if key[0] == n})
        if len(lengths) < 2:
            continue
        starts = next(starts for key, starts in configs.items() if key[0] == n)
        fig, axes = plt.subplots(len(starts), 5, figsize=(15, max(3.5, 2.45 * len(starts))),
                                 layout="constrained", sharex=True, squeeze=False)
        last_horizon = max((r["horizon"] for r in rollout if r["n"] == n), default=None)
        for i, start in enumerate(starts):
            for j, (metric, label, rows) in enumerate((
                ("tv", "Common-history TV", [r for r in probes if r["probe"] == "common_history"]),
                ("illegal_mass", "Common-history illegal mass", [r for r in probes if r["probe"] == "common_history"]),
                ("input_observed", "Input coverage", occupancy),
                ("terminal_tv", "Boundary terminal TV (s=0)", rollout),
                ("illegal_transition_rate", "Boundary illegal rate (s=0)", rollout),
            )):
                grouped = defaultdict(lambda: defaultdict(list))
                for r in rows:
                    if (r["n"] == n and r["start"] == start and
                            (r.get("testing_start", 0) == 0 and r.get("horizon", last_horizon) == last_horizon)):
                        grouped[r["strategy"], r["length"]][r["seed"]].append(r)
                ax = axes[i, j]
                for name, legend in STRATEGY_LABEL.items():
                    seed_groups = [[{metric: mean_sd(seed_rows, metric)[0]} for seed_rows in
                                    grouped[name, length].values()] for length in lengths]
                    stats = np.array([mean_sd(group, metric) for group in seed_groups])
                    if np.isfinite(stats[:, 0]).any():
                        ax.errorbar(lengths, stats[:, 0], yerr=stats[:, 1], marker="o", color=COLORS[name],
                                    capsize=2, label=legend)
                ax.set(xscale="log", xticks=lengths, xticklabels=lengths,
                       title=label if i == 0 else None, ylabel=f"Start {start}" if j == 0 else "")
                if i == len(starts) - 1:
                    ax.set_xlabel("Training transitions L")
        axes[0, 0].legend(fontsize=7)
        save(fig, root / "figures" / "sequence_length" / f"N{n}.png",
             f"Training sequence length · N={n} · available-seed mean ± sample SD")
        fig, axes = plt.subplots(len(starts), 2, figsize=(11, max(3.5, 2.45 * len(starts))),
                                 layout="constrained", sharex=True, squeeze=False)
        for i, start in enumerate(starts):
            for j, strategy in enumerate(STRATEGY_LABEL):
                ax = axes[i, j]
                ax.plot(np.linspace(1, 0, n + 1), "k--", lw=0.8, label="Exact")
                for length in lengths:
                    grouped = defaultdict(list)
                    for row in probes:
                        if (row["n"], row["length"], row["start"], row["strategy"], row["probe"]) == (
                                n, length, start, strategy, "common_history"):
                            grouped[row["state"]].append(row)
                    if grouped:
                        ax.plot([mean_sd(grouped[x], "up")[0] for x in range(n + 1)], label=f"L={length}")
                ax.set(title=STRATEGY_LABEL[strategy] if i == 0 else None,
                       ylabel=f"Start {start}\nP(up)" if j == 0 else "",
                       xlabel="Input state" if i == len(starts) - 1 else "")
        for ax in axes[0]:
            ax.legend(fontsize=7)
        save(fig, root / "figures" / "sequence_length" / f"N{n}_conditional_curves.png",
             f"Common-history upward probabilities by training sequence length · N={n}")
