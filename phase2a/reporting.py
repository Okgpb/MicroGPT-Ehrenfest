"""Rebuild scientific tables, a self-contained dashboard, and bilingual reports."""

from collections import defaultdict
import csv
import html
import json
from pathlib import Path

import numpy as np

from phase2a.figures import (boundary_figures, conditional_figures, cross_start_figures,
                            curve_comparisons, mean_sd, paired_figure, STRATEGY_LABEL)
from phase2a.protocol import BUDGETS, atomic_file, read_json, run_dir


def csv_export(path, rows, primary):
    fields = list(dict.fromkeys([*primary, *(key for row in rows for key in row)]))
    with atomic_file(path, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, id_fields, kind):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in id_fields)].append(row)
    for group, entries in groups.items():
        columns = dict.fromkeys(key for entry in entries for key, value in entry.items()
                                if key not in (*id_fields, "seed") and type(value) in (int, float))
        for metric in columns:
            observed = [entry for entry in entries if entry.get(metric) is not None]
            if observed:
                mean, sd = mean_sd(observed, metric)
                yield {"kind": kind, **dict(zip(id_fields, group)), "metric": metric, "mean": mean,
                       "seed_sd": sd if len(observed) > 1 else None, "seed_count": len(observed),
                       "seeds": ",".join(str(seed) for seed in sorted({r["seed"] for r in observed}))}


def collect(root, runs):
    status = read_json(root / "experiment_status.json")
    stages = {row["run_id"]: row for row in status["runs"]}
    tables = {key: [] for key in ("training", "probes", "conditional", "coverage", "rollout", "dashboard")}
    tables["histories"] = defaultdict(dict)
    tables["short_predictions"] = defaultdict(dict)
    designs = defaultdict(list)
    for run in runs:
        designs[run.n, run.length, run.strategy].append(run.start)
        record = run.record()
        directory = run_dir(root, run)
        stage = stages[run.key]
        display = {**stage, "href": directory.relative_to(root).as_posix(), "rollouts": []}
        tables["dashboard"].append(display)
        if not (directory / "training.json").exists():
            continue
        training = read_json(directory / "training.json")
        tables["histories"][run.n, run.length, run.start, run.seed][run.strategy] = training["milestones"]
        training_row = {**record, **{key: training[key] for key in
                                     ("updates", "supervised_tokens", "training_online_nll",
                                      "training_window_nll", "fit_seconds", "wall_seconds",
                                      "peak_cuda_bytes", "parameter_count", "trainable_parameters",
                                      "unused_position_rows", "checkpoint_sha256", "precision")}}
        tables["training"].append(training_row)
        display.update(training_nll=training["training_window_nll"])
        if not (directory / "conditional.json").exists():
            continue
        result = read_json(directory / "conditional.json")
        coverage = result["coverage"]
        probes = result["probes"]
        for name, probe in probes.items():
            tables["probes"].append({**record, "probe": name, **probe["summary"]})
            tables["conditional"].extend({**record, "probe": name, **row} for row in probe["states"])
        tables["coverage"].extend({**record, **row} for row in coverage)
        training_row.update(**result["coverage_summary"], training_exact_nll=result["training_exact_nll"],
                            validation_nll=probes["validation"]["summary"]["nll"],
                            validation_exact_nll=probes["validation"]["summary"]["exact_nll"],
                            test_nll=probes["test"]["summary"]["nll"],
                            test_exact_nll=probes["test"]["summary"]["exact_nll"],
                            conditional_seconds=result["seconds"])
        display.update(balanced_tv=probes["common_history"]["summary"]["state_balanced_tv"],
                       input_coverage=result["coverage_summary"]["input_coverage"])
        destination = root / "figures" / "models" / run.key
        with np.load(directory / "conditional_probabilities.npz") as arrays:
            conditional_figures(destination, run, arrays, coverage, probes)
            if run.length == 10:
                tables["short_predictions"][run.n, run.start, run.seed][run.strategy] = arrays["single"]
        display["figures"] = destination.relative_to(root).as_posix()
        for file in sorted(directory.glob("rollouts/start*/metrics.json")):
            rollout = read_json(file)
            for horizon, metrics in rollout["horizons"].items():
                row = {**record, "testing_start": rollout["start"], "horizon": int(horizon), **metrics,
                       "paths": rollout["count"], "seconds": rollout["seconds"],
                       "transitions_per_second": rollout["transitions_per_second"],
                       "inference_engine": rollout.get("inference_engine", "eager_lookup"),
                       "peak_cuda_bytes": rollout["peak_cuda_bytes"]}
                tables["rollout"].append(row)
                display["rollouts"].append({
                    key: row[key] for key in ("testing_start", "horizon", "terminal_tv", "illegal_transition_rate",
                                              "wrong_terminal_parity_rate", "mean_trajectory_rmse")
                } | {"href": file.parent.relative_to(root).as_posix()})
        if run.start == run.n:
            boundary = boundary_figures(root, run, directory, result, BUDGETS[run.mode])
            if boundary:
                display["boundary"] = boundary.relative_to(root).as_posix()
    designs = {key: list(dict.fromkeys(starts)) for key, starts in designs.items()}
    return status, tables, designs


def dashboard(root, mode, status, tables):
    plot_links = defaultdict(list)
    for path in sorted((root / "figures").glob("*/*.png")):
        plot_links[path.parent.name].append((path.stem, path.relative_to(root).as_posix()))
    sections = []
    for group, title in (
        ("sequence_length", "Training sequence length"),
        ("context", "Variable versus fixed context"),
        ("training_start", "Training starting conditions"),
        ("cross_start", "Cross-initial-condition generalization"),
    ):
        links = "".join(f'<li><a href="{href}">{html.escape(label)}</a></li>' for label, href in plot_links[group])
        sections.append(f'<details><summary>{title}</summary><ul>{links or "<li>Awaiting results</li>"}</ul></details>')
    for n in (50, 100):
        links = []
        critical = f"critical_generalization/train{n}_test0/metrics.csv"
        if (root / critical).exists():
            links.append(f'<li><a href="{critical}">Seed-level result table</a></li>')
        for row in tables["dashboard"]:
            if row["n"] == n and row.get("boundary"):
                prefix = row["boundary"]
                links.append(f'<li>{html.escape(row["run_id"])} · '
                             f'<a href="{prefix}/boundary_generalization.png">Boundary analysis</a> · '
                             f'<a href="{prefix}/four_panel_comparison.png">Four-panel comparison</a></li>')
        sections.append(f'<details><summary>Train from {n} → test from 0</summary>'
                        f'<ul>{"".join(links) or "<li>Awaiting results</li>"}</ul></details>')
    artifacts = {"Manifest": "experiment_manifest.json", "Status": "experiment_status.json",
                 "Training CSV": "training_summary.csv", "Conditional CSV": "conditional_probability.csv",
                 "Coverage CSV": "state_coverage.csv", "Rollout CSV": "generalization_metrics.csv",
                 "Aggregated CSV": "aggregated_metrics.csv", "English report": "reports/report_en.md",
                 "中文报告": "reports/report_zh.md", "Summary": "reports/summary.md",
                 "Benchmark": "benchmark_report.md", "Rollout benchmark": "rollout_benchmark.json"}
    nav = " · ".join(f'<a href="{href}">{label}</a>' for label, href in artifacts.items()
                     if (root / href).exists())
    data = json.dumps(tables["dashboard"], separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    replacements = {"MODE": mode, "SECTIONS": "".join(sections), "ARTIFACTS": nav, "DATA": data,
                    "HORIZON_OPTIONS": json.dumps(BUDGETS[mode].horizons),
                    "TRAINED": status["training_completed"], "PLANNED": status["training_planned"],
                    "CONDITIONAL": status["conditional_completed"], "ROLLOUTS": status["rollout_starts_completed"],
                    "ROLLOUT_PLAN": status["rollout_starts_planned"]}
    for key, value in replacements.items():
        template = template.replace("{{" + key + "}}", str(value))
    with atomic_file(root / "index.html", "w", encoding="utf-8") as stream:
        stream.write(template)


def fmt(value, digits=3):
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def grouped_report(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    lines = []
    for group, entries in groups.items():
        cells = []
        for metric in metrics:
            mean, sd = mean_sd(entries, metric)
            known = sum(row.get(metric) is not None for row in entries)
            cells.append(f"{fmt(mean)} ± {fmt(sd)}" if known > 1 else fmt(mean))
        lines.append("| " + " | ".join((*map(str, group), str(len(entries)), *cells)) + " |")
    return "\n".join(lines)


def table(header, body):
    if not body:
        return "—"
    return "\n".join(("| " + " | ".join(header) + " |",
                      "| " + " | ".join("---" for _ in header) + " |", body))


def report_material(root, mode, status, tables):
    budget = BUDGETS[mode]
    common = [row for row in tables["probes"] if row["probe"] == "common_history"]
    single = [row for row in tables["probes"] if row["probe"] == "single"]
    row_keys = ("n", "length", "start", "strategy", "seed")
    coverage = {tuple(row[key] for key in row_keys): row for row in tables["training"]}
    grouped = []
    for row in common:
        group = tuple(row[key] for key in row_keys)
        grouped.append({**coverage[group], **row})
    condition_table = table(
        ("N", "L", "Train start", "Context", "Seeds", "Balanced TV", "Weighted TV",
         "Illegal mass¹", "Input coverage", "Δ empirical TV²", "Test NLL", "Exact test NLL"),
        grouped_report(grouped, row_keys[:-1], ("state_balanced_tv", "visitation_weighted_tv",
                       "state_balanced_illegal_mass", "input_coverage", "model_minus_empirical_observed_tv",
                       "test_nll", "test_exact_nll")))
    n_table = table(("N", "L", "Context", "Configurations × seeds", "Balanced TV", "Weighted TV", "Input coverage"),
                    grouped_report(grouped, ("n", "length", "strategy"),
                                   ("state_balanced_tv", "visitation_weighted_tv", "input_coverage")))
    critical_tables, critical_final = {}, []
    for n in (50, 100):
        critical = [row for row in tables["rollout"]
                    if row["n"] == n and row["start"] == n and row["testing_start"] == 0]
        critical_final.extend(row for row in critical if row["horizon"] == max(budget.horizons))
        critical_tables[n] = table(
            ("L", "Context", "T", "Seeds", "First-step TV", "Illegal rate", "Any illegal",
             "Wrong parity", "Terminal TV", "Simulator terminal TV", "Mean RMSE"),
            grouped_report(critical, ("length", "strategy", "horizon"),
                           ("first_step_tv", "illegal_transition_rate", "fraction_with_illegal",
                            "wrong_terminal_parity_rate", "terminal_tv", "reference_terminal_tv",
                            "mean_trajectory_rmse")))
    pairs = defaultdict(dict)
    for row in common:
        pairs[tuple(row[k] for k in ("n", "length", "start", "seed"))][row["strategy"]] = row
    deltas = [(key, p["variable_context"]["state_balanced_tv"] - p["fixed_context"]["state_balanced_tv"])
              for key, p in pairs.items() if len(p) == 2]
    short_differences = [float(np.max(abs(pair["variable_context"] - pair["fixed_context"])))
                         for pair in tables["short_predictions"].values() if len(pair) == 2]
    context_rows = [{"n": key[0], "length": key[1], "delta": delta} for key, delta in deltas]
    context_table = table(("N", "L", "Matched start/seed pairs", "Variable − fixed balanced TV"),
                          grouped_report(context_rows, ("n", "length"), ("delta",)))
    changes = defaultdict(dict)
    for row in grouped:
        if row["n"] == 50:
            changes[tuple(row[k] for k in ("start", "strategy", "seed"))][row["length"]] = row
    length_rows = [{"start": key[0], "strategy": key[1],
                    **{metric: lengths[1000][metric] - lengths[10][metric]
                       for metric in ("state_balanced_tv", "input_coverage")}}
                   for key, lengths in changes.items() if 10 in lengths and 1000 in lengths]
    length_table = table(("Train start", "Context", "Matched seeds", "Δ balanced TV", "Δ input coverage"),
                         grouped_report(length_rows, ("start", "strategy"),
                                        ("state_balanced_tv", "input_coverage")))
    central_occupancy = defaultdict(float)
    for row in tables["coverage"]:
        if row["n"] == 50 and row["strategy"] == "variable_context" and 20 <= row["state"] <= 30:
            central_occupancy[row["start"], row["seed"], row["length"]] += row["occupancy"]
    occupancy_rows = [{"start": start, "seed": seed, "l10": fraction, "l1000": other}
                      for (start, seed, length), fraction in central_occupancy.items() if length == 10
                      and (other := central_occupancy.get((start, seed, 1000))) is not None]
    occupancy_table = table(("Train start", "Matched seeds", "L=10 share", "L=1000 share"),
                            grouped_report(occupancy_rows, ("start",), ("l10", "l1000")))
    uniform_comparison = defaultdict(dict)
    for row in grouped:
        uniform_comparison[tuple(row[k] for k in ("n", "length", "strategy", "seed"))][row["start"]] = row
    uniform = []
    for key, conditions in uniform_comparison.items():
        if "uniform" in conditions and len(conditions) >= 2:
            fixed = [row["state_balanced_tv"] for name, row in conditions.items() if name != "uniform"]
            uniform.append({"n": key[0], "length": key[1], "strategy": key[2],
                            "delta": conditions["uniform"]["state_balanced_tv"] - np.mean(fixed)})
    uniform_table = table(("N", "L", "Context", "Matched seeds", "Uniform − available fixed-start mean TV"),
                          grouped_report(uniform, ("n", "length", "strategy"), ("delta",)))
    history = [row for row in tables["conditional"] if row["probe"] == "common_history" and row["count"]]
    comparable_coverage = [row for row in single if row["unseen_tv"] is not None and row["observed_tv"] is not None]
    starts = [r for r in tables["rollout"] if r["horizon"] == max(budget.horizons)]
    short = [r for r in tables["rollout"] if r["horizon"] == min(budget.horizons)]
    start_averages = defaultdict(list)
    rollout_measures = ("illegal_transition_rate", "fraction_with_illegal", "terminal_tv",
                        "wrong_terminal_parity_rate", "mean_trajectory_rmse")
    for row in starts:
        start_averages[tuple(row[key] for key in row_keys)].append(row)
    by_seed = [{**dict(zip(row_keys, config)),
                **{metric: mean_sd(rows, metric)[0] for metric in rollout_measures}}
               for config, rows in start_averages.items()]
    rollout_table = table(
        ("N", "L", "Train start", "Context", "Seeds", "Illegal rate", "Any illegal",
         "Terminal TV", "Wrong parity", "Mean RMSE"),
        grouped_report(by_seed, row_keys[:-1], rollout_measures))
    coverage_table = table(
        ("N", "L", "Train start", "Context", "Seeds", "Unseen TV", "Rare TV", "Observed TV", "Boundary TV"),
        grouped_report(single, row_keys[:-1], ("unseen_tv", "rare_tv", "observed_tv", "boundary_tv")))
    benchmark_path = root / "benchmark_results.json"
    performance = ""
    if benchmark_path.exists():
        benchmarks = read_json(benchmark_path)
        hardware = benchmarks["environment"]
        gpu = (hardware.get("gpu") or {}).get("name", "CPU")
        performance = (f"{gpu} · PyTorch {hardware['torch']} · {hardware['precision']}\n\n"
                       + table(("N", "L", "Context", "ms/update", "Seconds/full start (estimate)",
                                "Peak train MiB", "Rolling logit error"),
                               "\n".join(
                                   f"| {r['n']} | {r['length']} | {r['strategy']} | "
                                   f"{r['seconds_per_update'] * 1000:.2f} | "
                                   f"{r['estimated_seconds_per_full_start']:.2f} | "
                                   f"{fmt(r['train_peak_cuda_bytes'] / 2**20 if r['train_peak_cuda_bytes'] else None)} | "
                                   f"{r['rolling_logit_max_abs_error']:.2e} |"
                                   for r in benchmarks["benchmarks"]))
                       + f"\n\nEstimated training hours / 训练估计小时数 · "
                       f"{benchmarks['serial_formal_training_estimated_seconds'] / 3600:.2f}\n\n"
                       f"Eager step-based rollout estimate / 逐步生成估计小时数 · "
                       f"{benchmarks['serial_formal_rollout_estimated_seconds'] / 3600:.2f}")
    graph_path = root / "rollout_benchmark.json"
    if graph_path.exists():
        graph = read_json(graph_path)
        performance += ("\n\n" + table(
            ("N", "L", "Context", "Eager seconds", "Graph seconds", "Graph setup seconds", "Bitwise equal"),
            "\n".join(f"| {r['n']} | {r['length']} | {r['strategy']} | {fmt(r['eager_seconds'])} | "
                      f"{fmt(r['graph_seconds'])} | {fmt(r['graph_setup_seconds'])} | "
                      f"{'✓' if r['bitwise_equal'] else '—'} |" for r in graph["benchmarks"]))
                        + f"\n\nWhole-start generation projection / 整起点评估生成耗时估计 · "
                        f"{graph['serial_generation_estimated_seconds'] / 3600:.2f} h")
    start_rollouts = status["rollout_starts_completed"]
    measures = {
        "MODE": mode.upper(), "TRAINED": status["training_completed"], "PLANNED": status["training_planned"],
        "CONDITIONAL": status["conditional_completed"], "ROLLOUTS": start_rollouts,
        "ROLLOUT_PLAN": status["rollout_starts_planned"], "TOKENS": f"{sum(r['supervised_tokens'] for r in tables['training']):,}",
        "TRANSITIONS": f"{start_rollouts * budget.rollouts * max(budget.horizons):,}",
        "TRAIN_COUNT": budget.train, "VAL_COUNT": budget.validation, "TEST_COUNT": budget.test,
        "HIST_COUNT": budget.histories_per_start, "HIST_LENGTH": budget.history_length,
        "PATH_COUNT": budget.rollouts, "HORIZONS": ", ".join(map(str, budget.horizons)),
        "CONDITIONAL_TABLE": condition_table, "COVERAGE_TABLE": coverage_table,
        "CONTEXT_TABLE": context_table, "LENGTH_TABLE": length_table, "OCCUPANCY_TABLE": occupancy_table,
        "UNIFORM_TABLE": uniform_table, "N_TABLE": n_table, "BOUNDARY_50": critical_tables[50],
        "BOUNDARY_100": critical_tables[100], "BENCHMARK": performance or "—", "ROLLOUT_TABLE": rollout_table,
        "BOUNDARY_PATHS": f"{sum(row['paths'] for row in critical_final):,}",
        "BOUNDARY_FAILED": f"{sum(round(row['paths'] * row['fraction_with_illegal']) for row in critical_final):,}",
        "LENGTH_DELTA": fmt(mean_sd(length_rows, "state_balanced_tv")[0]),
        "UNIFORM_DELTA": fmt(mean_sd(uniform, "delta")[0]),
        "HISTORY_SD": fmt(mean_sd(history, "full_distribution_history_sd_l2")[0]),
        "UNSEEN_TV": fmt(mean_sd(single, "unseen_tv")[0]),
        "OBSERVED_TV": fmt(mean_sd(single, "observed_tv")[0]),
        "COVERAGE_PAIRS": len(comparable_coverage),
        "PAIRED_UNSEEN_TV": fmt(mean_sd(comparable_coverage, "unseen_tv")[0]),
        "PAIRED_OBSERVED_TV": fmt(mean_sd(comparable_coverage, "observed_tv")[0]),
        "EMPIRICAL_DELTA": fmt(mean_sd(common, "model_minus_empirical_observed_tv")[0]),
        "VARIABLE_BETTER": sum(delta < 0 for _, delta in deltas), "MATCHED_CONTEXT": len(deltas),
        "SHORT_PAIRS": len(short_differences),
        "SHORT_FIRST_DIFFERENCE": f"{max(short_differences):.3g}" if short_differences else "—",
        "AVAILABLE_ILLEGAL": fmt(mean_sd(starts, "illegal_transition_rate")[0]),
        "AVAILABLE_PARITY": fmt(mean_sd(starts, "wrong_terminal_parity_rate")[0]),
        "AVAILABLE_TERMINAL": fmt(mean_sd(starts, "terminal_tv")[0]),
        "REFERENCE_TERMINAL": fmt(mean_sd(starts, "reference_terminal_tv")[0]),
        "FRACTION_ILLEGAL_SHORT": fmt(mean_sd(short, "fraction_with_illegal")[0]),
        "FRACTION_ILLEGAL_LONG": fmt(mean_sd(starts, "fraction_with_illegal")[0]),
        "SHORT_HORIZON": min(budget.horizons), "LONG_HORIZON": max(budget.horizons),
    }
    for name in ("report_en", "report_zh", "summary"):
        template = (Path(__file__).with_name("report_templates") / f"{name}.md").read_text(encoding="utf-8")
        for key, value in measures.items():
            template = template.replace("{{" + key + "}}", str(value))
        with atomic_file(root / "reports" / f"{name}.md", "w", encoding="utf-8") as stream:
            stream.write(template)


def rebuild(root, runs):
    mode = runs[0].mode
    headings = ("experiment", "n", "length", "start", "strategy", "context", "seed", "run_id")
    status, tables, designs = collect(root, runs)
    for key, name, columns in (
        ("training", "training_summary", headings), ("conditional", "conditional_probability", (*headings, "probe", "state")),
        ("probes", "conditional_summary", (*headings, "probe")), ("coverage", "state_coverage", (*headings, "state")),
        ("rollout", "generalization_metrics", (*headings, "testing_start", "horizon")),
    ):
        csv_export(root / f"{name}.csv", tables[key], columns)
    for n in (50, 100):
        selected = [row for row in tables["rollout"]
                    if row["n"] == row["start"] == n and row["testing_start"] == 0]
        csv_export(root / "critical_generalization" / f"train{n}_test0" / "metrics.csv",
                   selected, (*headings, "testing_start", "horizon"))
    keys = ("experiment", "n", "length", "start", "strategy", "context")
    aggregates = [row for key, indices in (("training", keys), ("probes", (*keys, "probe")),
                                           ("rollout", (*keys, "testing_start", "horizon")))
                  for row in aggregate(tables[key], indices, key)]
    csv_export(root / "aggregated_metrics.csv", aggregates, ("kind", *keys, "metric", "mean", "seed_sd", "seed_count"))
    common = [row for row in tables["probes"] if row["probe"] == "common_history"]
    design_pairs = {(n, length): starts for (n, length, _), starts in designs.items()}
    last_horizon = max(BUDGETS[mode].horizons)
    paired_rollout = [row for row in tables["rollout"] if row["horizon"] == last_horizon]
    for (n, length), starts in design_pairs.items():
        if any((row["n"], row["length"]) == (n, length) for row in tables["training"]):
            paired_figure(root, n, length, starts, tables["training"], common, paired_rollout,
                          tables["histories"])
    curve_comparisons(root, designs, tables["conditional"], tables["coverage"], tables["rollout"])
    cross_start_figures(root, designs, tables["rollout"], tables["conditional"], BUDGETS[mode].horizons)
    report_material(root, mode, status, tables)
    dashboard(root, mode, status, tables)
