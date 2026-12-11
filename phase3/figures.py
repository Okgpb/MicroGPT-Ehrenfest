"""Fixed-scale probability matrices and seed-aware experimental figures."""

from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2.figures import save
from phase3.protocol import BUDGETS, GRIDS, run_dir


MATRIX_TITLES = ("Exact law", "MicroGPT", "MicroGPT − exact", "Absolute error")
ROLLOUT = {"terminal_tv": "Terminal TV", "wrong_terminal_parity_rate": "Wrong terminal parity",
           "first_step_tv": "First-step TV", "illegal_transition_rate": "Illegal transition rate",
           "residual_tv": "Terminal TV − wrong parity"}
COLORS = ("#195889", "#b7471a", "#546935")


def matrix_panel(path, title, matrices):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), layout="constrained")
    for row, probe in zip(axes, ("single", "common_history")):
        values = (matrices["exact"], matrices[probe], matrices[f"{probe}_difference"],
                  matrices[f"{probe}_absolute_error"])
        context = "Single state" if probe == "single" else "True-history average"
        for column, (ax, values_ij, label) in enumerate(zip(row, values, MATRIX_TITLES)):
            image = ax.imshow(values_ij, cmap="RdBu_r" if column == 2 else "viridis", interpolation="nearest",
                              vmin=-1 if column == 2 else 0, vmax=1, origin="upper")
            ticks = np.unique(np.r_[np.arange(0, len(values_ij), max(1, len(values_ij) // 5)), len(values_ij) - 1])
            ax.set(xticks=ticks, yticks=ticks, xlabel="Next state", ylabel="Current state",
                   title=f"{context} · {label}")
            ax.title.set_fontsize(9)
            fig.colorbar(image, ax=ax, shrink=.68, ticks=(-1, 0, 1) if column == 2 else (0, .5, 1))
    save(fig, path, title)


def curve_panel(path, title, rows, specs, x_key, x_label, grouping=None):
    columns = min(3, len(specs))
    lines = (len(specs) + columns - 1) // columns
    fig, axes = plt.subplots(lines, columns, figsize=(4.1 * columns, 2.8 * lines),
                             squeeze=False, layout="constrained")
    for ax, (label, fields) in zip(axes.flat, specs):
        for index, (series, key) in enumerate(fields):
            group = grouping[index] if grouping else None
            values = defaultdict(list)
            for row in rows:
                if (group is None or row["component"] == group) and row.get(key) is not None:
                    values[row[x_key]].append(row[key])
            xs = sorted(values)
            if xs:
                averages = [np.mean(values[x]) for x in xs]
                sd = [np.std(values[x], ddof=1) if len(values[x]) > 1 else np.nan for x in xs]
                color = COLORS[index % len(COLORS)]
                ax.plot(xs, averages, "o-", ms=3, color=color, label=series)
                ax.errorbar(xs, averages, yerr=sd, fmt="none", capsize=2, color=color)
        if label == "Learned alpha":
            ax.plot([0, 1], [0, 1], "--", color="#51565e", lw=1, label="Predicted = true")
        if "Signed" in label:
            ax.axhline(0, color="#92959c", lw=.8, ls=":")
        ax.set(xlabel=x_label, ylabel=label)
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    for ax in list(axes.flat)[len(specs):]:
        ax.set_visible(False)
    save(fig, path, title)


def heatmap_panel(path, title, rows, categories, position, parameter, specs, x_label, y_label, n,
                  *, first_steps=()):
    columns = min(3, len(specs))
    lines = (len(specs) + columns - 1) // columns
    fig, axes = plt.subplots(lines, columns, figsize=(4.5 * columns, max(3.25, .13 * len(categories)) * lines),
                             squeeze=False, layout="constrained")
    index = {param: i for i, param in enumerate(categories)}
    for ax, (field, label) in zip(axes.flat, specs):
        values = defaultdict(list)
        source = first_steps if field == "first_step_tv" and first_steps else rows
        for row in source:
            if row[parameter] in index and row.get(field) is not None:
                values[index[row[parameter]], row[position]].append(row[field])
        matrix = np.full((len(categories), n + 1), np.nan)
        for cell, observations in values.items():
            matrix[cell] = np.mean(observations)
        cmap = plt.get_cmap("viridis").with_extremes(bad="#e5e8ed")
        # Each row carries its numeric label because mixture levels are nonuniform.
        image = ax.imshow(matrix, aspect="auto", interpolation="nearest", origin="lower",
                          cmap=cmap, vmin=0, vmax=1)
        ticks = range(len(categories))
        ax.set(xlabel=x_label, ylabel=y_label, title=label,
               yticks=ticks, yticklabels=[f"{categories[i]:g}" for i in ticks])
        ax.tick_params(axis="y", labelsize=6.5)
        fig.colorbar(image, ax=ax, shrink=.78)
    for ax in list(axes.flat)[len(specs):]:
        ax.set_visible(False)
    fig.supxlabel("Gray cells indicate unavailable evaluations.", fontsize=8)
    save(fig, path, title)


def comparison(path, rows, n):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6), layout="constrained", sharex=True, sharey=True)
    for ax, alpha in zip(axes.flat, (None, 5, 50, 95)):
        states = np.arange(n + 1)
        exact = np.where(states == 0, 1, np.where(states == n, 0, (n - states) / n if alpha is None else alpha / 100))
        ax.plot(states, exact, "--", lw=1, color="#222631", label="Exact upward probability")
        for i, group in enumerate(("fixed", "uniform")):
            series = defaultdict(list)
            for row in rows:
                if (row["alpha_percent"] == alpha and row["component"] == group and row["up"] is not None
                        and (alpha is not None or row["percentage"] in (0, 100))
                        and row["experiment"] in ("3A", "4")):
                    series[row["state"]].append(row["up"])
            if series:
                ax.plot(states, [np.mean(series[s]) if series[s] else np.nan for s in states],
                        color=COLORS[i], label=group.capitalize())
        ax.set(xlabel="Current state", ylabel="Full-vocabulary upward probability", ylim=(-.03, 1.03),
               title="Ehrenfest" if alpha is None else f"Reflected α={alpha / 100:g}")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.2)
    save(fig, path, "Exact and learned upward transitions from common histories")


def trajectories(path, root, runs, horizon, status):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained")
    names = ("mean_trajectory", "legality_survival", "time_tv", "occupation")
    labels = ("Mean state", "Share with legal history", "TV at time t", "Finite-window occupation")
    reference_seen = set()
    for run in runs:
        if (run.seed != 11 or run.experiment == "3B" or
                (run.experiment == "3A" and run.percentage not in (0, 100)) or
                (run.experiment == "4" and run.alpha_percent != 50)):
            continue
        start = 1
        artifact = run_dir(root, run) / "rollouts" / f"start{start:03d}" / "diagnostics.npz"
        if start not in status["runs"][run.key]["starts"]:
            continue
        title = f"{'Ehrenfest' if run.experiment == '3A' else 'α=0.50'}, {run.component}"
        style = "-" if run.component == "fixed" else ":"
        color = COLORS[run.experiment == "4"]
        with np.load(artifact) as diagnostics:
            for ax, name, label in zip(axes.flat, names, labels):
                ax.plot(diagnostics[f"T{horizon}_{name}"], ls=style, color=color, label=title)
                ax.set(xlabel="State" if name == "occupation" else "Transition count", ylabel=label)
        if run.chain not in reference_seen:
            ref = root / "reference" / f"N{run.n}_{run.chain}" / f"start{start:03d}" / "theory.npz"
            with np.load(ref) as exact:
                axes[0, 0].plot(exact["mean"][:horizon + 1], "--", color=color, alpha=.6,
                                label=title.split(",")[0] + " exact")
                axes[1, 1].plot(exact["probabilities"][horizon // 2 + 1:horizon + 1].mean(0),
                                "--", color=color, alpha=.6, label=title.split(",")[0] + " exact")
            reference_seen.add(run.chain)
    if reference_seen:
        for ax in axes.flat:
            ax.grid(alpha=.2)
            ax.legend(frameon=False, fontsize=8)
        save(fig, path, f"True law and generated trajectories · start 1 · T={horizon} · seed 11")
    else:
        plt.close(fig)
    return bool(reference_seen)


def formal_overview(path, rows, analysis, horizon):
    """Compare complete start grids and retain seed variation in the summary figure."""
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.4), layout="constrained")

    def series(ax, subset, x_key, metric, color, name):
        points = defaultdict(list)
        for row in subset:
            if row[metric] is not None:
                points[row[x_key]].append(row[metric])
        x = sorted(points)
        if x:
            ax.errorbar(x, [np.mean(points[v]) for v in x],
                        yerr=[np.std(points[v], ddof=1) if len(points[v]) > 1 else np.nan for v in x],
                        color=color, label=name, marker="o", ms=3.2, lw=1.7, capsize=2)

    for ax, group, title, label in (
            (axes[0, 0], "3A", "3A  Fixed and uniform starts", "Uniform starts in training (%)"),
            (axes[0, 1], "3B", "3B  Even and odd starts", "Odd starts in training (%)")):
        subset = [r for r in rows if r["experiment"] == group]
        candidate = analysis[group]["candidate"]
        if candidate:
            level = candidate["percentage"]
            ax.axvline(level, color="#666c77", ls=":", lw=1.2, label=f"Criterion at {level:g}%")
        for i, (name, metric) in enumerate((("Even test starts", "even_terminal_tv"),
                                             ("Odd test starts", "odd_terminal_tv"))):
            series(ax, subset, "percentage", metric, COLORS[i], name)
        ax.set(title=title, xlabel=label, ylabel="Terminal TV", xlim=(-2, 102), ylim=(0, 1))

    alpha = [r for r in rows if r["experiment"] == "4"]
    ax = axes[1, 0]
    ax.plot([0, 1], [0, 1], "--", lw=1, color="#666c77", label="Exact interior law")
    for i, group in enumerate(("fixed", "uniform")):
        subset = [r for r in alpha if r["component"] == group]
        series(ax, subset, "alpha", "predicted_alpha", COLORS[i], f"{group.title()} training starts")
        series(axes[1, 1], subset, "alpha", "all_terminal_tv", COLORS[i], f"{group.title()} training starts")
    ax.set(title="4  Learning the upward probability", xlabel="True α",
           ylabel="Predicted upward probability", xlim=(0, 1), ylim=(0, 1))
    axes[1, 1].set(title="4  Reflected-walk rollouts", xlabel="True α",
                   ylabel="Terminal TV", xlim=(0, 1), ylim=(0, 1))
    for ax in axes.flat:
        ax.title.set_weight("semibold")
        ax.grid(alpha=.20)
        ax.legend(frameon=False, fontsize=8, loc="best")
    fig.supxlabel("Means across 3 seeds ± sample SD. Terminal TV averages over the indicated test starts.",
                  fontsize=9, color="#41556e")
    save(fig, path, f"Phase 3 · Formal results at T={horizon:,}")


def render(root, runs, seeds, rollouts, conditional, status):
    n, mode = runs[0].n, runs[0].mode
    horizon = max(BUDGETS[mode].horizons)
    short_horizon = min(BUDGETS[mode].horizons)
    long = [r for r in seeds if r["horizon"] == horizon]
    complete = [r for r in long if r["all_starts_complete"]]
    common = [r for r in conditional if r["probe"] == "common_history"]
    first_step = [{**r, "testing_start": r["state"], "first_step_tv": r["tv"]}
                  for r in conditional if r["probe"] == "single"]
    figures, panels = defaultdict(list), []

    def output(section, filename):
        relative = f"figures/{filename}.png"
        figures[section].append(relative)
        return root / relative

    for group in GRIDS:
        seed_rows = [r for r in long if r["experiment"] == group]
        if not seed_rows:
            continue
        rollout_rows = [r for r in rollouts if r["experiment"] == group and r["horizon"] == horizon]
        levels = sorted({r.percentage for r in runs if group in r.study_groups})
        x_label = "Uniform trajectories (%)" if group == "3A" else "Odd-start trajectories (%)"
        title = f"Experiment {group} · {mode} · T={horizon}"
        seed_title = title + (" · seed mean ± sample SD" if mode == "formal" else " · seed 11")
        plotted = [r for r in complete if r["experiment"] == group]
        terminal = (("Terminal TV", (("Even starts", "even_terminal_tv"), ("Odd starts", "odd_terminal_tv"),
                                      ("All starts", "all_terminal_tv"))),)
        curve_panel(output(group, f"{group}_terminal_tv"), seed_title, plotted, terminal, "percentage", x_label)
        parity = (("Signed parity gap", (("Odd − even", "signed_gap"),)),
                  ("Absolute parity gap", (("All starts", "absolute_gap"),)),
                  ("Wrong terminal parity", (("Even", "even_wrong_terminal_parity_rate"),
                                             ("Odd", "odd_wrong_terminal_parity_rate"))),
                  ("Wrong next-state parity mass", (("Single", "single_wrong_next_parity_mass"),
                                                    ("Common history", "wrong_next_parity_mass"))))
        parity_rows = [{**r, **{k: None for k in ("even_wrong_terminal_parity_rate",
                                                 "odd_wrong_terminal_parity_rate")}}
                       if not r["all_starts_complete"] else r for r in seed_rows]
        curve_panel(output(group, f"{group}_parity_metrics"), seed_title, parity_rows, parity, "percentage", x_label)
        quality = [(label, ((label, key),)) for key, label in (
            ("common_tv", "Conditional TV"), ("conditional_first_step_tv", "First-step TV"),
            ("illegal_mass", "Illegal probability mass"), ("all_illegal_transition_rate", "Illegal transition rate"),
            ("input_coverage", "Training input coverage"), ("unseen_tv", "Unseen-state TV"),
            ("test_excess_nll", "Test excess NLL"), ("training_parity_position_mi_bits", "State and position parity MI (bits)"))]
        quality_rows = [{**r, "all_illegal_transition_rate": None} if not r["all_starts_complete"] else r
                        for r in seed_rows]
        curve_panel(output(group, f"{group}_learning_quality"), seed_title, quality_rows, quality,
                    "percentage", x_label)
        heatmap_panel(output(group, f"{group}_test_start_heatmaps"),
                      f"{title} · available-seed means · categorical percentage rows",
                      rollout_rows, levels, "testing_start", "percentage", list(ROLLOUT.items()),
                      "Testing start", x_label, n,
                      first_steps=[r for r in first_step if r["experiment"] == group])
        short_rows = [r for r in rollouts if r["experiment"] == group and r["horizon"] == short_horizon]
        if short_rows:
            heatmap_panel(output(group, f"{group}_test_start_T{short_horizon}"),
                          f"Experiment {group} · {mode} · T={short_horizon} · categorical percentage rows",
                          short_rows, levels, "testing_start", "percentage", list(ROLLOUT.items()),
                          "Testing start", x_label, n,
                          first_steps=[r for r in first_step if r["experiment"] == group])
    alpha_rows = [r for r in long if r["experiment"] == "4"]
    if alpha_rows:
        groups = ("fixed", "uniform")
        stats = [(label, tuple((g.capitalize(), field) for g in groups)) for field, label in (
            ("predicted_alpha", "Learned alpha"), ("alpha_error", "State-balanced alpha error"),
            ("common_tv", "Conditional TV"), ("illegal_mass", "Illegal probability mass"),
            ("all_illegal_transition_rate", "Illegal transition rate"), ("all_terminal_tv", "Terminal TV"),
            ("signed_gap", "Signed parity gap"), ("test_excess_nll", "Test excess NLL"),
            ("input_coverage", "Training input coverage"), ("legal_alpha_error", "Legal-only alpha error"),
            ("weighted_alpha_error", "Visitation-weighted alpha error"), ("boundary_error", "Boundary error"))]
        rows = [{**r, "all_illegal_transition_rate": None, "all_terminal_tv": None}
                if not r["all_starts_complete"] else r for r in alpha_rows]
        title = f"Reflected walk · {mode} · T={horizon} · seed mean ± sample SD"
        curve_panel(output("4", "alpha_sweep"), title, rows, stats, "alpha", "True α", groups)
        levels = sorted({r.alpha_percent / 100 for r in runs if r.alpha_percent is not None})
        for group in groups:
            state_rows = [row for row in common if row["experiment"] == "4" and row["component"] == group]
            heatmap_panel(output("4", f"alpha_{group}_state"), f"Reflected walk · {group} starts · common histories",
                          state_rows, levels, "state", "alpha",
                          (("up", "Upward probability"), ("down", "Downward probability"),
                           ("illegal_mass", "Illegal mass"), ("tv", "Conditional TV"),
                           ("input_observed", "Training input coverage")), "Current state", "True α", n)
            rollout_rows = [r for r in rollouts if r["experiment"] == "4" and r["component"] == group
                            and r["horizon"] == horizon]
            heatmap_panel(output("4", f"alpha_{group}_test_start"), f"Reflected walk · {group} starts · T={horizon}",
                          rollout_rows, levels, "testing_start", "alpha", list(ROLLOUT.items())[:4],
                          "Testing start", "True α", n,
                          first_steps=[r for r in first_step if r["experiment"] == "4" and r["component"] == group])
            short_rows = [r for r in rollouts if r["experiment"] == "4" and r["component"] == group
                          and r["horizon"] == short_horizon]
            if short_rows:
                heatmap_panel(output("4", f"alpha_{group}_test_start_T{short_horizon}"),
                              f"Reflected walk · {group} starts · T={short_horizon}",
                              short_rows, levels, "testing_start", "alpha", list(ROLLOUT.items())[:4],
                              "Testing start", "True α", n,
                              first_steps=[r for r in first_step if r["experiment"] == "4" and r["component"] == group])
        comparison(output("4", "ehrenfest_reflected_comparison"), common, n)
    for run in runs:
        archive = run_dir(root, run) / "conditional_probabilities.npz"
        if not status["runs"][run.key]["conditional"]:
            continue
        relative = f"figures/matrices/{run.key}.png"
        with np.load(archive) as matrices:
            destination = root / relative
            if not destination.is_file() or destination.stat().st_mtime < archive.stat().st_mtime:
                detail = (f"α={run.alpha_percent / 100:g} · {run.component}" if run.experiment == "4"
                          else f"{'/'.join(run.study_groups)} · {run.percentage:g}%")
                matrix_panel(destination, f"{detail} · seed {run.seed} · {run.mode} · {n+1} × {n+1}", matrices)
        panels.append({**run.record(), "figure": relative, "archive": archive.relative_to(root).as_posix()})
    relative = "figures/trajectory_diagnostics.png"
    if trajectories(root / relative, root, runs, horizon, status):
        figures["diagnostics"].append(relative)
    return figures, panels
