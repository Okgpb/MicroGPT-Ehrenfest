"""Phase 3 scales and layout, plus reference-aligned comparisons."""
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from core.output import plt, save
from phase3.figures import COLORS, ROLLOUT, curve_panel, heatmap_panel, matrix_panel
from phase3.protocol import BUDGETS, run_dir


def mean_matrix(arrays, percentage, probe):
    return np.mean([v[probe] for (p, _), v in arrays.items() if p == percentage], axis=0)


def matrix_pair(path, percentage, arrays, old):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), layout="constrained")
    for row, name, label in zip(axes, ("single", "common_history"), ("Single", "True history")):
        left, right = (mean_matrix(a, percentage, name) for a in (old, arrays))
        for i, (ax, m, title) in enumerate(zip(row, (mean_matrix(old, percentage, "exact"), left, right,
                                                      right-left), ("Exact", "Start 50", "Start 25", "25 − 50"))):
            im = ax.imshow(m, cmap="RdBu_r" if i == 3 else "viridis", vmin=-1 if i == 3 else 0,
                           vmax=1, interpolation="nearest")
            ax.set(xlabel="Next state", ylabel="Current state", title=f"{label} · {title}")
            fig.colorbar(im, ax=ax, shrink=.68)
    save(fig, path, f"Uniform {percentage:g}% · mean transition probabilities across matched seeds")


def compare_curves(path, new, old, h):
    fig, axes = plt.subplots(4, 3, figsize=(13.5, 11), layout="constrained")
    fields = (("common_tv", "Conditional TV"), ("all_terminal_tv", "Terminal TV"),
              ("absolute_gap", "Mean absolute gap"), ("input_coverage", "Training input coverage"),
              ("signed_gap", "Terminal TV · odd − even"), ("opposite_minus_same", "TV · opposite − same"),
              ("same_terminal_tv", "TV · same parity"), ("opposite_terminal_tv", "TV · opposite parity"),
              ("wrong_next_parity_mass", "Wrong next parity mass"),
              ("single_left_correct", "Single · P(1 | 0)"), ("single_right_correct", "Single · P(49 | 50)"),
              ("boundary_error", "True history · boundary TV"))
    for ax, (field, label) in zip(axes.flat, fields):
        for color, fixed, rows in zip(COLORS, (25, 50), (new, old)):
            groups = defaultdict(list)
            for row in rows:
                groups[row["percentage"]].append(row[field])
            xs = sorted(groups)
            ax.errorbar(xs, [mean(groups[x]) for x in xs], yerr=[stdev(groups[x]) for x in xs],
                        fmt="o-", ms=3, capsize=2, lw=1.3, color=color, label=f"Fixed {fixed}")
        ax.set(xlabel="Uniform (%)", ylabel=label)
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    save(fig, path, f"Matched levels · T={h} · mean ± sample SD over three seeds")


def compare_states(path, visits, old, arrays, old_arrays):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    for i, p in enumerate((0, 50, 100)):
        for color, fixed, counts, matrices in zip(COLORS, (25, 50), (visits, old), (arrays, old_arrays)):
            keys = [k for k in counts if k[0] == p]
            ax = axes[0, i]
            ax.plot(np.mean([counts[k] for k in keys], axis=0), color=color, label=f"Fixed {fixed}")
            ax.set(yscale="symlog", xlabel="Training state", ylabel="Mean input count", title=f"Uniform {p}%")
            ax = axes[1, i]
            m = np.mean([.5*np.abs(matrices[k]["single"] - matrices[k]["exact"]).sum(1) for k in keys], 0)
            ax.plot(m, color=color, label=f"Fixed {fixed}")
            ax.set(xlabel="Current state", ylabel="First-step TV", ylim=(-.03, 1.03))
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    save(fig, path, "State visitation and first-step error · three-seed means")


def unseen_plot(path, visits, arrays, old_visits, old_arrays):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, name, label in zip(axes, ("single", "common_history"), ("Single state", "True-history average")):
        for color, fixed, counts, matrices in zip(COLORS, (25, 50), (visits, old_visits), (arrays, old_arrays)):
            values = [matrices[k][name][c == 0].mean(0) for k, c in counts.items() if k[0] == 0 and (c == 0).any()]
            if values:
                ax.bar(np.arange(51) + (-.2 if fixed == 25 else .2), np.mean(values, 0), width=.4,
                       color=color, label=f"Fixed {fixed}")
        ax.set(title=label, xlabel="Predicted next state", ylabel="Mean probability",
               xticks=[0, 10, 20, 24, 26, 30, 40, 49])
        ax.legend(frameon=False)
    save(fig, path, "0% Uniform · averaged over unseen input states within each seed, then seeds")


def threshold_plot(path, rows):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for ax, key, label in zip(axes, ("absolute_gap", "common_tv", "wrong_next_parity_mass"),
                             ("Absolute terminal TV gap", "Conditional TV", "Wrong next parity mass")):
        groups = defaultdict(list)
        for seed, color in zip((11, 17, 29), COLORS):
            series = sorted((r["percentage"], r[key]) for r in rows
                            if r["percentage"] <= 30 and r["seed"] == seed)
            for p, y in series:
                groups[p].append(y)
            ax.plot(*zip(*series), "o-", color=color, alpha=.7, lw=1, ms=3, label=str(seed))
        xs = sorted(groups)
        ax.plot(xs, [mean(groups[p]) for p in xs], "o-", lw=2, color="#192634", ms=3, label="Mean")
        if key == "absolute_gap":
            ax.axhline(.2 * mean(groups[0]), ls="--", color="#87275a", label="20% of baseline")
        ax.set(xlabel="Uniform trajectories (%)", ylabel=label, xticks=[0, 5, 10, 15, 18, 20, 25, 30])
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    save(fig, path, "Joint criterion · Task 6 · T=1000 · evaluated levels through 30%")


def render(root, runs, seeds, rollouts, arrays, visits, old, old_arrays, old_visits):
    mode, n = runs[0].mode, runs[0].n
    charts = []
    def chart(name):
        charts.append(f"figures/{name}.png")
        return root / charts[-1]

    x = "Uniform trajectories (%)"
    for h in reversed(BUDGETS[mode].horizons):
        suffix = "" if h == max(BUDGETS[mode].horizons) else f"_T{h}"
        title = f"Task 6 · {mode} · T={h} · " + ("mean ± sample SD" if mode == "formal" else "seed 11")
        rows = [r for r in seeds if r["horizon"] == h]
        points = [r for r in rollouts if r["horizon"] == h]
        if mode == "formal" and h == 1000:
            threshold_plot(chart("threshold_detail"), rows)
        terminal = (("Terminal TV", (("Even", "even_terminal_tv"), ("Odd", "odd_terminal_tv"),
                                     ("All", "all_terminal_tv"))),
                    ("Terminal TV by training parity", (("Same", "same_terminal_tv"), ("Opposite", "opposite_terminal_tv"))))
        parity = (("Signed gap", (("Odd − even", "signed_gap"), ("Opposite − same", "opposite_minus_same"))),
                  ("Absolute parity gap", (("Per seed", "absolute_gap"),)),
                  ("Wrong terminal parity", (("Even", "even_wrong_terminal_parity_rate"),
                                              ("Odd", "odd_wrong_terminal_parity_rate"))),
                  ("Wrong next parity mass", (("Single", "single_wrong_next_parity_mass"),
                                              ("True history", "wrong_next_parity_mass"))),
                  ("Residual TV", (("All", "all_residual_tv"),)))
        quality = [(label, ((label, key),)) for key, label in (
            ("common_tv", "Conditional TV"), ("conditional_first_step_tv", "First-step TV"),
            ("illegal_mass", "Illegal probability mass"), ("all_illegal_transition_rate", "Illegal transition rate"),
            ("input_coverage", "Training input coverage"), ("unseen_tv", "Unseen-state TV"),
            ("test_excess_nll", "Test excess NLL"), ("training_parity_position_mi_bits", "Parity MI (bits)"),
            ("boundary_error", "True-history boundary TV"))]
        for name, specs in (("terminal_tv", terminal), ("parity_metrics", parity), ("learning_quality", quality)):
            curve_panel(chart(name + suffix), title, rows, specs, "percentage", x)
        heatmap_panel(chart("test_start_heatmaps" + suffix), f"Task 6 · {mode} · T={h} · seed mean",
                      points, sorted({r.percentage for r in runs}), "testing_start", "percentage",
                      list(ROLLOUT.items()), "Testing start", x, n)
        if old:
            shared = set(arrays) & set(old_arrays)
            def paired(data):
                return [r for r in data if r["horizon"] == h and (r["percentage"], r["seed"]) in shared]
            compare_curves(chart("comparison" + suffix), paired(rows), paired(old), h)
    if old:
        compare_states(chart("visitation"), visits, old_visits, arrays, old_arrays)
        unseen_plot(chart("unseen"), visits, arrays, old_visits, old_arrays)
        for p in sorted({p for p, _ in shared}):
            matrix_pair(root / f"figures/comparison_matrices/r{p:g}.png", p, arrays, old_arrays)
    render_models(root, runs)
    return charts


def render_models(root, runs):
    mode, n = runs[0].mode, runs[0].n
    for run in runs:
        path = root / f"figures/matrices/{run.key}.png"
        archive = run_dir(root, run) / "conditional_probabilities.npz"
        if not path.exists() or path.stat().st_mtime < archive.stat().st_mtime:
            with np.load(archive) as matrices:
                matrix_panel(path, f"Center {n//2} · Uniform {run.percentage:g}% · {mode} · seed {run.seed} · "
                                   f"{n+1} × {n+1}", matrices)
