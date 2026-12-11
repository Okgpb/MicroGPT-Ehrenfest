"""Regenerate seed-level tables, figures, bilingual reports, and the offline dashboard."""

from collections import defaultdict
from html import escape
from math import log2
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from phase2.protocol import atomic_file, read_json, write_json
from phase2.reporting import csv_export
from phase2.training import file_hash
from phase3.parity_analysis import RULE, summarize_starts, threshold_analysis
from phase3.protocol import BUDGETS, GRIDS, SEEDS, refinements, run_dir


def identity(run, group):
    return {"run_id": run.key, "experiment": group, "seed": run.seed, "mode": run.mode,
            "percentage": run.percentage, "component": run.component, "alpha_percent": run.alpha_percent,
            "alpha": run.alpha_percent / 100 if run.alpha_percent is not None else None}


def position_parity_information(odd_start_percent):
    """The state/position parity mutual information for full, even-length trajectories."""
    odd = odd_start_percent / 100
    return 1 + odd * log2(odd) + (1 - odd) * log2(1 - odd) if 0 < odd < 1 else 1.


def collect(root, runs, snapshot=None, *, include_state_rows=True):
    budget = BUDGETS[runs[0].mode]
    training, conditional, rollout, summaries, matching = [], [], [], [], []
    for run in runs:
        directory = run_dir(root, run)
        row = snapshot["runs"][run.key] if snapshot is not None else None
        if not (row["trained"] if row is not None else (directory / "training.json").exists()):
            continue
        train = read_json(directory / "training.json")
        split = train["dataset"]["splits"]["train"]
        trained = {**identity(run, run.experiment), "updates": train["updates"],
                   **{key: train[key] for key in ("supervised_tokens", "training_window_nll",
                                                  "training_online_nll", "checkpoint_sha256", "precision",
                                                  "fit_seconds", "wall_seconds", "peak_cuda_bytes")},
                   "actual_odd_percent": split["odd_start_percent"],
                   "actual_even_percent": split["even_start_percent"],
                   "training_parity_position_mi_bits": position_parity_information(split["odd_start_percent"]),
                   "fixed_count": split["fixed_component"], "alternative_count": split["alternative_component"],
                   "input_coverage": split["input_state_coverage"],
                   "training_dataset_hash": train["data_hashes"]["train"]}
        training.append(trained)
        if not (row["conditional"] if row is not None else (directory / "conditional.json").exists()):
            continue
        probe = read_json(directory / "conditional.json")
        common = probe["probes"]["common_history"]["summary"]
        single = probe["probes"]["single"]["summary"]
        test = probe["probes"]["test"]["summary"]
        trained.update({key: probe[key] for key in ("training_exact_nll", "training_excess_nll")})
        trained.update(conditional_seconds=probe["seconds"], test_excess_nll=test["excess_nll"])
        interior = [c["up"] for c in probe["probes"]["common_history"]["states"][1:-1] if c["up"] is not None]
        positional = probe["parity"]["matched_position"]
        per_start = defaultdict(list)
        files = (directory.glob("rollouts/start*/metrics.json") if row is None else
                 (directory / "rollouts" / f"start{s:03d}" / "metrics.json" for s in row["starts"]))
        for file in sorted(files):
            result = read_json(file)
            start = result["start"]
            for horizon, metrics in result["horizons"].items():
                per_start[int(horizon)].append({"testing_start": start, "horizon": int(horizon),
                                               "testing_parity": "odd" if start % 2 else "even",
                                               "paths": result["count"], "seconds": result["seconds"],
                                               "archive_seconds": result["archive_seconds"],
                                               "transitions_per_second": result["transitions_per_second"],
                                               "peak_cuda_bytes": result["peak_cuda_bytes"],
                                               "inference_engine": result["inference_engine"], **metrics})
        for group in run.study_groups:
            row_id = identity(run, group)
            if include_state_rows:
                for name, result in probe["probes"].items():
                    conditional.extend({**row_id, "probe": name, **cover, **state}
                                       for cover, state in zip(probe["coverage"], result["states"]))
                matching.extend({**row_id, "state": state, "even_position_samples": a, "odd_position_samples": b,
                                 "has_common_support": a > 0, "tv_between_mean_laws": tv}
                                for state, (a, b, tv) in enumerate(zip(*positional["state_counts_by_position_parity"],
                                                                       positional["state_tv_between_mean_laws"])))
            for horizon in budget.horizons:
                current = per_start[horizon]
                rollout.extend({**row_id, **result} for result in current)
                summaries.append({
                    **row_id, "scope": "seed", "horizon": horizon, **summarize_starts(current, run.n),
                    "actual_odd_percent": split["odd_start_percent"], "actual_even_percent": split["even_start_percent"],
                    "training_parity_position_mi_bits": trained["training_parity_position_mi_bits"],
                    "input_coverage": trained["input_coverage"], "common_tv": common["state_balanced_tv"],
                    "weighted_common_tv": common["visitation_weighted_tv"], "unseen_tv": common["unseen_tv"],
                    "wrong_next_parity_mass": common["state_balanced_wrong_parity_mass"],
                    "single_wrong_next_parity_mass": single["state_balanced_wrong_parity_mass"],
                    "conditional_first_step_tv": single["state_balanced_tv"],
                    "illegal_mass": common["state_balanced_illegal_mass"], "test_excess_nll": test["excess_nll"],
                    "training_excess_nll": probe["training_excess_nll"], "predicted_alpha": mean(interior) if interior else None,
                    "alpha_error": common["state_balanced_alpha_error"],
                    "mean_absolute_alpha_error": common["mean_absolute_alpha_error"],
                    "weighted_alpha_error": common["visitation_weighted_alpha_error"],
                    "legal_alpha_error": common["state_balanced_legal_alpha_error"],
                    "boundary_error": common["state_balanced_boundary_error"],
                    "matched_adjacent_pair_tv": positional["mean_adjacent_pair_tv"],
                    **probe["parity"]["common_history"],
                })
    return training, conditional, rollout, summaries, matching


def seed_summaries(root, runs):
    return collect(root, runs, include_state_rows=False)[3]


def aggregated(seed_rows):
    id_fields = ("experiment", "mode", "percentage", "alpha", "alpha_percent", "component", "horizon")
    groups = defaultdict(list)
    for row in seed_rows:
        groups[tuple(row[k] for k in id_fields)].append(row)
    for identity_key, rows in groups.items():
        for metric in dict.fromkeys(k for row in rows for k, v in row.items()
                                    if k not in (*id_fields, "seed") and type(v) in (float, int)):
            eligible = [(r["seed"], r[metric]) for r in rows if r[metric] is not None
                        and (r["all_starts_complete"] or not metric.startswith(
                            ("even_terminal", "odd_terminal", "all_", "even_wrong_terminal", "odd_wrong_terminal",
                             "even_illegal", "odd_illegal", "even_residual", "odd_residual", "even_first_step",
                             "odd_first_step", "even_fraction", "odd_fraction")))]
            if eligible:
                seeds, values = zip(*sorted(eligible))
                yield {**dict(zip(id_fields, identity_key)), "scope": "seed_aggregate", "metric": metric,
                       "mean": mean(values), "sample_sd": stdev(values) if len(values) > 1 else None,
                       "seeds": ",".join(map(str, seeds)), "seed_count": len(values)}


def write_text(path, content):
    with atomic_file(path, "w", encoding="utf-8") as stream:
        stream.write(content)


def show(value):
    if value is None:
        return "—"
    if type(value) is int:
        return str(value)
    return f"{value:.4f}"


def data_table(rows, fields, labels):
    header = "| " + " | ".join(labels) + " |\n|" + "|".join("---" for _ in fields) + "|\n"
    body = ["| " + " | ".join(show(row.get(key)) if isinstance(row.get(key), (int, float))
                              else str(row.get(key) or "—") for key in fields) + " |" for row in rows]
    return header + "\n".join(body) + "\n"


def full_seed_rows(seed_rows, horizon, *, complete=False):
    wanted = set(SEEDS) if seed_rows and seed_rows[0]["mode"] == "formal" else {11}
    groups = defaultdict(list)
    for row in seed_rows:
        if row["horizon"] == horizon and (row["all_starts_complete"] or not complete):
            groups[row["experiment"], row["percentage"], row["alpha"], row["component"]].append(row)
    for (experiment, percentage, alpha, component), rows in groups.items():
        if {r["seed"] for r in rows} == wanted:
            numeric = {k: mean([r[k] for r in rows]) if all(r[k] is not None for r in rows) else None
                       for k in rows[0] if type(rows[0][k]) in (float, int)}
            yield {**numeric, "experiment": experiment, "percentage": percentage, "alpha": alpha,
                   "component": component, "all_starts_complete": all(r["all_starts_complete"] for r in rows)}


def matrix_diagnostics(root, panels):
    for panel in panels:
        with np.load(root / panel["archive"]) as matrices:
            exact = matrices["exact"]
            current, following = np.indices(exact.shape)
            off = exact == 0
            masks = {"self_loop_mass": current == following,
                     "same_parity_off_diagonal_mass": off & (current != following) & ((current - following) % 2 == 0),
                     "opposite_parity_illegal_mass": off & ((current - following) % 2 == 1)}
            for probe in ("single", "common_history"):
                p = matrices[probe]
                eligible = np.isfinite(p).all(1)
                if not eligible.any():
                    continue
                outside = np.where(off & eligible[:, None], p, 0)
                largest = np.unravel_index(outside.argmax(), outside.shape)
                yield {"run_id": panel["run_id"], "experiment": panel["experiment"], "seed": panel["seed"],
                       "percentage": panel["percentage"], "alpha_percent": panel["alpha_percent"],
                       "component": panel["component"], "probe": probe, "states": int(eligible.sum()),
                       **{key: float(np.where(mask, p, 0).sum(1)[eligible].mean()) for key, mask in masks.items()},
                       "largest_illegal_current": int(largest[0]), "largest_illegal_next": int(largest[1]),
                       "largest_illegal_probability": float(outside[largest])}


def report(root, status, runs, seed, rollout, analysis, figures, panels, matrix_rows):
    mode = runs[0].mode
    size = runs[0].n + 1
    horizon = max(BUDGETS[mode].horizons)
    complete = list(full_seed_rows(seed, horizon, complete=True))
    learned = list(full_seed_rows(seed, horizon))
    endpoints = [r for r in complete if r["experiment"] in GRIDS and r["percentage"] in (0, 1, 5, 10, 50, 90, 99, 100)]
    percentage_rows = sorted((r for r in learned if r["experiment"] in GRIDS),
                             key=lambda r: (r["experiment"], r["percentage"]))
    selected_alpha = [r for r in learned if r["experiment"] == "4" and r["alpha"] in (.05, .25, .5, .75, .95)]
    matched = [r for r in learned if (r["experiment"] == "3A" and r["percentage"] in (0, 100))
               or (r["experiment"] == "4" and r["alpha"] in (.05, .5, .95))]
    for row in matched:
        if not row["all_starts_complete"]:
            for metric in ("all_terminal_tv", "signed_gap", "all_fraction_with_illegal"):
                row[metric] = None
        row["chain_label"] = "Ehrenfest" if row["alpha"] is None else f"α={row['alpha']:g}"
    verified = root / "integrity_audit.json"
    integrity = read_json(verified) if verified.is_file() else None
    mode_title = mode.upper()
    status_en = (f"**{mode_title}** · {status['base_configurations_complete']} fully evaluated base configurations · "
                 f"{status['training_completed']}/{len(runs)} trained · {status['conditional_completed']} conditional · "
                 f"{status['rollouts_completed']}/{status['planned_rollouts']} rollout tasks · "
                 f"{status['refinement_configurations']} refinement configurations.")
    status_zh = (f"**{mode_title}** · {status['base_configurations_complete']} 个基础配置完成全部评价 · "
                 f"{status['training_completed']}/{len(runs)} 次训练 · {status['conditional_completed']} 次条件评价 · "
                 f"{status['rollouts_completed']}/{status['planned_rollouts']} 个自由生成任务 · "
                 f"{status['refinement_configurations']} 个局部加密配置。")
    transitions_en, transitions_zh = [], []
    for group, item in analysis.items():
        candidate = item["candidate"]
        if candidate:
            left, right = candidate["previous_evaluated"], candidate["percentage"]
            transitions_en.append(f"- {group} first met the operational criterion at {right:g}% "
                                  f"with the preceding sampled level at {left:g}%. All three paired seeds improved "
                                  "each required metric at the qualifying level.")
            transitions_zh.append(f"- {group} 在 {right:g}% 首次达到操作性标准，前一个实测点为 {left:g}%。"
                                  "该点的三个配对种子均改善了标准要求的指标。")
        elif item["coarse_complete"]:
            transitions_en.append(f"- {group} met the operational threshold at none of the evaluated percentages.")
            transitions_zh.append(f"- {group} 的已评估比例均未达到操作性转变标准。")
        else:
            transitions_en.append(f"- {group} has {len(item['complete_percentages'])} fully evaluated percentages. "
                                  "The transition estimate awaits the complete coarse sweep.")
            transitions_zh.append(f"- {group} 有 {len(item['complete_percentages'])} 个比例完成全量评价。"
                                  "转变区间须待粗扫描完成后判断。")
        if group == "3B" and item["reversals"]:
            for reversal in item["reversals"]:
                pairs = reversal["seed_signed_gap"].values()
                count = sum(a * b <= 0 and a != b for a, b in pairs)
                lo, hi = reversal["left"], reversal["right"]
                transitions_en.append(f"- The mean signed gap crossed zero between {lo:g}% and {hi:g}% "
                                      f"with {count} of three seed-level reversals.")
                transitions_zh.append(f"- 平均有符号差值在 {lo:g}% 至 {hi:g}% 之间跨过零，"
                                      f"三个种子中有 {count} 个在同一区间反转。")
    english = [f"# Phase 3 research report\n\n{status_en}",
               "## Parity and the percentage sweeps\n\n" + "\n".join(transitions_en),
               f"The horizon for threshold analysis is T={horizon}. {RULE}",
               "The prior archive showed parity-dependent behavior under a fixed even start. "
               "Matched position-parity probes compare true histories ending in the same state within adjacent "
               "pairs of lengths. Those histories and their initial states vary. "
               "The positional-embedding mechanism remains a hypothesis.",
               "## Simplified reflected walks\n\n"
               "The boundary moves are deterministic. Exact finite-time laws retain period two. "
               "The stationary distribution follows detailed balance, with half-weight endpoints at α=0.5.",
               "## Conditional and free generation diagnostics\n\n"
               f"Single-state and history-averaged {size} × {size} matrices are oriented with current-state rows and "
               "next-state columns. History averages use true paths from each start of the corresponding chain. "
               "Conditional TV averages prefix-level TV across histories. The matrix error compares the "
               "averaged probability vector with the exact row. Illegal probability remains in each full row. "
               "Terminal TV includes wrong-parity mass, with the nonnegative difference archived as residual TV."]
    chinese = [f"# Phase 3 研究报告\n\n{status_zh}",
               "## 奇偶性与比例扫描\n\n" + "\n".join(transitions_zh),
               f"转变标准使用 T={horizon}。绝对奇偶差的种子均值须降至 0% 基线的 20% 或以下，"
               "且三个配对种子的绝对差、共同历史状态均衡 TV 和错误下一状态奇偶质量均须下降。",
               "Phase 2 存档显示了固定偶数起点下的奇偶偏差。配对探针对相邻长度且终止于同一当前状态的"
               "真实历史进行等量比较。历史及起点随条件变化，绝对位置嵌入机制仍属待检验假设。",
               "## 简化反射随机游走\n\n边界以概率 1 向内移动。固定时刻分布保持周期二。"
               "平稳分布由细致平衡得到，α=0.5 时端点各有内部状态一半的平稳质量。",
               f"## 条件概率与自由生成\n\n完整 {size} × {size} 矩阵以当前状态为行、下一状态为列。"
               "共同历史由每条真实链从所有起点独立生成，历史平均矩阵保留全部非法概率。"
               "逐历史 TV 与平均概率向量的 TV 分别保存。终点 TV 减错误终点奇偶率得到非负的残差 TV。"]
    overview = figures.get("overview")
    if overview:
        english.append(f"[Formal results overview](../{overview[0]})")
        chinese.append(f"[正式结果总览图](../{overview[0]})")
    findings_en, findings_zh = [], []
    for group in GRIDS:
        finished = [r for r in percentage_rows if r["experiment"] == group]
        if len(finished) > 1:
            first, last = finished[0], finished[-1]
            findings_en.append(f"- {group} common-history TV changed from {first['common_tv']:.4f} at "
                               f"{first['percentage']:g}% to {last['common_tv']:.4f} at {last['percentage']:g}%. "
                               f"Wrong next-state parity mass changed from {first['wrong_next_parity_mass']:.4f} "
                               f"to {last['wrong_next_parity_mass']:.4f}.")
            findings_zh.append(f"- {group} 的共同历史 TV 从 {first['percentage']:g}% 的 {first['common_tv']:.4f}"
                               f"变为 {last['percentage']:g}% 的 {last['common_tv']:.4f}。"
                               f"错误下一状态奇偶质量从 {first['wrong_next_parity_mass']:.4f}"
                               f"变为 {last['wrong_next_parity_mass']:.4f}。")
        baselines = {r["percentage"]: r for r in complete if r["experiment"] == group}
        if 0 in baselines and 100 in baselines:
            a, b = baselines[0], baselines[100]
            findings_en.append(f"- {group} signed terminal-TV gap changed from {a['signed_gap']:.4f} at 0% "
                               f"to {b['signed_gap']:.4f} at 100%. Common-history TV changed from "
                               f"{a['common_tv']:.4f} to {b['common_tv']:.4f}.")
            findings_zh.append(f"- {group} 的有符号终点 TV 差值从 0% 的 {a['signed_gap']:.4f} "
                               f"变为 100% 的 {b['signed_gap']:.4f}。共同历史 TV 从 "
                               f"{a['common_tv']:.4f} 变为 {b['common_tv']:.4f}。")
    if endpoints:
        fields = ("experiment", "percentage", "even_terminal_tv", "odd_terminal_tv", "signed_gap",
                  "absolute_gap", "common_tv", "wrong_next_parity_mass", "all_fraction_with_illegal")
        english.insert(3, data_table(endpoints, fields, ("Study", "%", "Even TV", "Odd TV", "Signed gap",
                                                        "Absolute gap", "Conditional TV", "Wrong next parity", "Any illegal")))
        chinese.insert(3, data_table(endpoints, fields, ("实验", "%", "偶数 TV", "奇数 TV", "有符号差",
                                                        "绝对差", "条件 TV", "下一步错误奇偶", "有非法跳跃")))
    if findings_en:
        english.insert(3, "\n".join(findings_en))
        chinese.insert(3, "\n".join(findings_zh))
    if percentage_rows:
        fields = ("experiment", "percentage", "actual_odd_percent", "input_coverage", "training_parity_position_mi_bits", "common_tv",
                  "wrong_next_parity_mass", "illegal_mass", "test_excess_nll")
        english.insert(3, "### Completed conditional evaluations\n\n" + data_table(percentage_rows, fields, (
            "Study", "%", "Actual odd %", "Input coverage", "Parity MI (bits)", "Common TV",
            "Wrong next parity", "Illegal mass", "Excess NLL")))
        chinese.insert(3, "### 已完成的条件评价\n\n" + data_table(percentage_rows, fields, (
            "实验", "%", "实际奇数起点 %", "输入覆盖率", "奇偶互信息（bit）", "共同历史 TV",
            "下一步错误奇偶", "非法质量", "超额 NLL")))
    if selected_alpha:
        fields = ("alpha", "component", "predicted_alpha", "alpha_error", "weighted_alpha_error",
                  "legal_alpha_error", "illegal_mass", "boundary_error")
        english.insert(-1, data_table(selected_alpha, fields, ("α", "Start", "Mean up", "Alpha MAE",
                        "Weighted MAE", "Legal-only MAE", "Illegal mass", "Boundary error")))
        chinese.insert(-1, data_table(selected_alpha, fields, ("α", "起点", "平均向上概率", "α 平均绝对误差",
                        "访问加权误差", "合法条件误差", "非法质量", "边界误差")))
        values = [r for r in selected_alpha if r["alpha"] == .5]
        if len(values) == 2:
            fixed, uniform = sorted(values, key=lambda row: row["component"])
            findings_en.append(f"- At α=0.50, state-balanced full-vocabulary alpha MAE was {fixed['alpha_error']:.4f} "
                               f"with fixed starts and {uniform['alpha_error']:.4f} with uniform starts.")
    if matched:
        fields = ("chain_label", "component", "training_excess_nll", "common_tv", "illegal_mass", "input_coverage",
                  "unseen_tv", "all_terminal_tv", "signed_gap", "all_fraction_with_illegal")
        english.extend(("### Matched chain comparison\n\n"
                        "Excess NLL uses the exact law's NLL on the same training targets. "
                        "Coverage and transition entropy vary across chains.",
                        data_table(matched, fields, ("Chain", "Starts", "Excess NLL", "TV", "Illegal mass",
                                   "Coverage", "Unseen TV", "Terminal TV", "Gap", "Any illegal"))))
        chinese.extend(("### 匹配链比较\n\n超额 NLL 以同一组训练目标的真实法则 NLL 为基准。"
                        "不同链的覆盖率和转移熵同时变化。",
                        data_table(matched, fields, ("链", "起点", "超额 NLL", "TV", "非法质量",
                                   "覆盖率", "未见 TV", "终点 TV", "奇偶差", "有非法跳跃"))))
    unique_roll = [r for r in rollout if r["experiment"] != "3B" or r["percentage"] != 0]
    if unique_roll:
        by_horizon = defaultdict(list)
        for row in unique_roll:
            by_horizon[row["horizon"]].append(row)
        keys = ("first_step_tv", "illegal_transition_rate", "fraction_with_illegal", "terminal_tv",
                "wrong_terminal_parity_rate", "residual_tv")
        rerows = [{"horizon": h, "tasks": len(rows), **{k: mean([r[k] for r in rows]) for k in keys}}
                  for h, rows in sorted(by_horizon.items())]
        english.append(data_table(rerows, ("horizon", "tasks", *keys), ("T", "Tasks", "First-step TV", "Illegal rate",
                                 "Any illegal", "Terminal TV", "Wrong parity", "Residual TV")))
        chinese.append(data_table(rerows, ("horizon", "tasks", *keys), ("T", "任务", "第一步 TV", "非法率",
                                 "有非法跳跃", "终点 TV", "错误奇偶", "残差 TV")))
    baseline = [row for row in matrix_rows if row["experiment"] == "3A" and row["percentage"] == 0
                and row["probe"] == "common_history"]
    if baseline:
        same = mean([r["same_parity_off_diagonal_mass"] for r in baseline])
        stay = mean([r["self_loop_mass"] for r in baseline])
        opposite = mean([r["opposite_parity_illegal_mass"] for r in baseline])
        count = len(baseline)
        english.append(f"Across {count} available 0% baseline seeds, common-history matrices put state-balanced "
                       f"mass {stay:.4f} on self-loops, {same:.4f} on other same-parity moves and {opposite:.4f} "
                       "on illegal opposite-parity destinations. Per-run maxima and their state pairs are archived.")
        chinese.append(f"0% 基线已完成的 {count} 个种子中，共同历史矩阵的状态均衡概率质量分别为"
                       f"自环 {stay:.4f}、其他同奇偶转移 {same:.4f}、非法异奇偶转移 {opposite:.4f}。"
                       "每次运行的最大非法概率及状态对均已存档。")
    audit_en = (f"The saved audit independently verified {integrity['verified_training']} checkpoints, "
                f"{integrity['verified_conditional']} conditional evaluations and {integrity['verified_rollouts']} rollouts. "
                f"Recorded discrepancies: {len(integrity['errors'])}." if integrity else "Artifact audit pending.")
    audit_zh = (f"已保存审计验证了 {integrity['verified_training']} 个检查点、"
                f"{integrity['verified_conditional']} 次条件评价以及 {integrity['verified_rollouts']} 个自由生成任务，"
                f"记录到 {len(integrity['errors'])} 个差异。" if integrity else "产物审计待完成。")
    if integrity and integrity.get("phase2", {}).get("all_start_endpoint_comparison"):
        fixed, uniform = integrity["phase2"]["all_start_endpoint_comparison"]
        english.append(f"The matched Phase 2 archive gives an absolute terminal-TV gap of "
                       f"{fixed['absolute_gap']:.4f} for fixed start 50 and {uniform['absolute_gap']:.4f} "
                       "for uniform starts, averaging seed-level magnitudes at T=1000.")
        chinese.append(f"Phase 2 的匹配存档中，T=1000 时固定起点 50 的绝对终点 TV 差为 "
                       f"{fixed['absolute_gap']:.4f}，均匀起点为 {uniform['absolute_gap']:.4f}，"
                       "两者均先计算各个种子的绝对差再取平均。")
    links = "[Offline dashboard](../index.html) · [Per-seed percentage data](../percentage_summary.csv) · [Alpha data](../alpha_summary.csv)"
    english.extend(("## Verification and scope\n\n" + audit_en, links))
    chinese.extend(("## 审计及范围\n\n" + audit_zh, links))
    reports = root / "reports"
    write_text(reports / "report_en.md", "\n\n".join(english) + "\n")
    write_text(reports / "report_zh.md", "\n\n".join(chinese) + "\n")
    summary = "\n\n".join(("# Phase 3 snapshot", status_en, "\n".join(transitions_en), audit_en,
                            "[English report](report_en.md) · [中文报告](report_zh.md) · " + links))
    write_text(reports / "summary.md", summary + "\n")
    key_links = [f"[{group} test-start heatmaps](../{path})" for group, paths in figures.items() if group in GRIDS
                 for path in paths if path.endswith("_test_start_heatmaps.png")]
    key_links[:0] = [f"[Formal results overview](../{path})" for path in figures.get("overview", ())]
    key_links.extend(f"[Run {p['run_id']}](../{p['figure']})" for p in panels
                     if p["experiment"] == "3A" and p["percentage"] == 0 and p["seed"] == 11)
    meeting = ["# Phase 3 meeting summary", status_en, "## Weekly objectives\n\n"
               "1. Vary the fixed/uniform and even/odd training mixtures and measure changes in parity bias.\n"
               "2. Test whether MicroGPT learns a reflected walk with constant internal α.\n"
               "3. Compare full predicted and exact transition matrices.",
               "The formal design contains 13 fixed/uniform levels, 17 even/odd levels and 19 alpha levels "
               "under two starting conditions. Three seeds per level yield 201 canonical base runs after sharing "
               "the three fixed baselines.", "## Main findings\n\n" + "\n".join(transitions_en + findings_en),
               "## Figures\n\n" + (" · ".join(key_links) if key_links else "Figures pending."),
               "The main comparison uses full-vocabulary probabilities. The parity shortcut remains a mechanism hypothesis.",
               audit_en, links]
    write_text(reports / "meeting_summary.md", "\n\n".join(meeting) + "\n")
    return status_en


def benchmark_report(root, training, rollouts, hardware):
    rows = [r for r in rollouts if r["horizon"] == max(BUDGETS[r["mode"]].horizons)
            and (r["experiment"] != "3B" or r["percentage"] != 0)]
    lines = ["# Phase 3 execution benchmark", "",
             f"Mode **{training[0]['mode'].upper()}**." if training else "Awaiting completed models.",
             f"Device {hardware.get('device', '—')} · {hardware.get('precision', '—')}."]
    gpu = hardware.get("gpu")
    if gpu:
        lines.append(f"{gpu['name']} with {gpu['total_bytes'] / 2**30:.2f} GiB VRAM. "
                     f"Workspace free space at launch was {hardware['disk_free_bytes'] / 2**30:.2f} GiB.")
    if training:
        lines.append(f"Median training fit time {median(r['fit_seconds'] for r in training):.2f} s.")
    if rows:
        lines.append(f"{len(rows)} measured rollout starts. Mean generation {mean([r['seconds'] for r in rows]):.3f} s/start, "
                     f"mean CPU diagnostics and archive {mean([r['archive_seconds'] for r in rows]):.3f} s/start. "
                     f"Mean generation throughput {mean([r['transitions_per_second'] for r in rows]):,.0f} transitions/s.")
        peak = max(r["peak_cuda_bytes"] or 0 for r in rows)
        if peak:
            lines.append(f"Peak observed CUDA allocation during generation {peak / 2**20:.1f} MiB.")
        if training and training[0]["mode"] == "formal":
            hours = 10251 * mean([r["seconds"] for r in rows]) / 3600
            lines.append(f"Current measured projection {hours:.2f} h of generation for 10,251 base starts alone.")
    elif training and training[0]["mode"] == "formal" and (root / "integrity_audit.json").exists():
        phase2 = read_json(root / "integrity_audit.json").get("phase2", {}).get("all_start_endpoint_comparison", [])
        seconds = [row["mean_generation_seconds"] for row in phase2 if "mean_generation_seconds" in row]
        if seconds:
            lines.append(f"The matching C=1000 Phase 2 starts averaged {mean(seconds):.2f} s to generate. "
                         f"This projects {10251 * mean(seconds) / 3600:.2f} h for the Phase 3 base generation grid, "
                         "before training, writing, refining the grid, and auditing.")
    endpoint_path = root / "formal_shape_endpoint_check.json"
    if endpoint_path.is_file():
        endpoint = read_json(endpoint_path)["results"]
        if len(endpoint) == 12:
            lines.append(f"An auxiliary endpoint check exercised 12 full-size tasks on formal checkpoints with "
                         f"{mean(r['seconds'] for r in endpoint):.2f} s mean generation under concurrent GPU training. "
                         "It covered three seeds each at 0% and 100% uniform training and test starts 0 and 1. "
                         "[Full-size endpoint check](formal_shape_endpoint_check.json)")
    lines.append("C=1000 uses the Phase 2 growing-prefix lookup during T=1000. A full rolling CUDA Graph block "
                 "requires additional steps beyond this horizon.")
    write_text(root / "benchmark_report.md", "\n\n".join(lines) + "\n")


def dashboard(root, status, figures, panels, analysis, headline):
    from json import dumps

    def images(group):
        return "".join(f'<a href="{src}"><img loading="lazy" src="{src}" alt="{Path(src).stem.replace("_", " ")}"></a>'
                       for src in figures[group])

    results = []
    for group, value in analysis.items():
        candidate = value["candidate"]
        outcome = (f"First qualifying value {candidate['percentage']:g}%." if candidate else
                   "No tested value met the operational criterion." if value["coarse_complete"] else
                   f"{len(value['complete_percentages'])} mixture levels have a complete per-seed start grid.")
        results.append(f"<li>{group} · {escape(outcome)}</li>")
    options = "".join(f'<option value="{index}">{escape(panel["run_id"])}</option>'
                      for index, panel in enumerate(panels))
    preset = {"3A": (0, 1, 5, 10, 20, 50, 100), "3B": (0, 5, 10, 50, 90, 95, 100)}
    refinement_levels = {(row["experiment"], row["percentage"]) for row in refinements(root)}
    representative = []
    for i, panel in enumerate(panels):
        p = panel["percentage"]
        if panel["seed"] != 11:
            continue
        alpha = panel["alpha_percent"]
        if (alpha in (5, 25, 50, 75, 95) or any(p in preset[group] or (group, p) in refinement_levels
                                                for group in panel["study_groups"] if group in preset)):
            label = f"α={alpha / 100:g} {panel['component']}" if alpha else f"{'/'.join(panel['study_groups'])} {p:g}%"
            representative.append(f'<button type="button" data-index="{i}">{escape(label)}</button>')
    catalog = dumps([(p["figure"], p["archive"]) for p in panels]).replace("<", "\\u003c")
    html = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>MicroGPT–Ehrenfest | Phase 3</title>
<style>
:root{font-family:system-ui,sans-serif;color:#182634;background:#f5f7fa}body{max-width:1180px;margin:auto;padding:1.6rem}
h1{margin:.2rem 0 .5rem}h2{margin:.1rem 0 .8rem}a{color:#174f80}nav{display:flex;gap:.9rem;flex-wrap:wrap}
section{background:#fff;padding:1.2rem;border:1px solid #dbe2eb;border-radius:.7rem;margin:1.25rem 0}
.plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:1rem}
img{width:100%;object-fit:contain}img[hidden]{display:none}select,button{font:inherit;max-width:100%;padding:.35rem .55rem}
button{margin:.15rem .25rem .15rem 0;background:#f3f7fb;border:1px solid #9aafc4;border-radius:.25rem}
ul{line-height:1.7}code{overflow-wrap:anywhere}small{color:#41556e}
</style></head><body>
"""
    html += f'<header><h1>MicroGPT–Ehrenfest · Phase 3</h1><p>{escape(headline.replace("**", ""))}</p></header>'
    entries = (("a", "Fixed / uniform"), ("b", "Even / odd"), ("transition", "Transition region"),
               ("alpha", "Reflected walks"), ("matrices", "Transition matrices"),
               ("diagnostics", "Parity and trajectories"), ("status", "Execution status"))
    html += '<nav aria-label="Dashboard sections">' + "".join(f'<a href="#{i}">{t}</a>' for i, t in entries) + "</nav>"
    if figures.get("overview"):
        html += f'<section><h2>Formal results overview</h2>{images("overview")}</section>'
    html += f'<section id="a"><h2>Fixed / uniform percentage sweep</h2><div class="plots">{images("3A")}</div></section>'
    html += f'<section id="b"><h2>Even / odd percentage sweep</h2><div class="plots">{images("3B")}</div></section>'
    html += (f'<section id="transition"><h2>Transition region</h2><p>{escape(RULE)}</p><ul>{"".join(results)}</ul>'
             '<a href="refinement_manifest.json">Refinement manifest</a> · '
             '<a href="threshold_analysis.json">Threshold analysis</a></section>')
    html += f'<section id="alpha"><h2>Reflected random walks</h2><div class="plots">{images("4")}</div></section>'
    html += ('<section id="matrices"><h2>Complete transition matrices</h2><p>Current state runs down the rows. '
             'Next state runs across the columns. History-conditioned panels average model probabilities over '
             'true prefixes generated from each state of the matching chain.</p>')
    if panels:
        html += (f'<p>{"".join(representative)}</p><label for="run">Model and seed </label>'
                 f'<select id="run">{options}</select> · <a id="raw" href="{panels[0]["archive"]}">Matrix archive</a>'
                 f'<img id="matrix" src="{panels[0]["figure"]}" alt="Exact, predicted, signed and absolute-error matrices">')
    else:
        html += "<p>Conditional evaluations are pending.</p>"
    html += f'</section><section id="diagnostics"><h2>Parity and trajectory diagnostics</h2>{images("diagnostics")}'
    html += """<ul>
<li><a href="parity_summary.csv">Seed metrics and paired parity summaries</a></li>
<li><a href="matched_position_diagnostics.csv">Matched position counts and law differences by state</a></li>
<li><a href="conditional_probability.csv">Conditional probability errors by state</a></li>
<li><a href="matrix_diagnostics.csv">Illegal probability by state-pair category</a></li>
<li><a href="generalization_metrics.csv">Full-vocabulary trajectory metrics by start and horizon</a></li>
</ul></section><section id="status"><h2>Formal execution status</h2><ul>
<li><a href="experiment_status.json">Saved execution status</a></li><li><a href="experiment_manifest.json">Run manifest</a></li>
<li><a href="training_summary.csv">Training summary</a></li><li><a href="benchmark_report.md">Benchmark</a></li>
"""
    if (root / "integrity_audit.json").exists():
        html += '<li><a href="integrity_audit.json">Independent integrity audit</a></li>'
    html += """</ul><p><a href="reports/meeting_summary.md">Meeting summary</a> ·
<a href="reports/report_en.md">English report</a> · <a href="reports/report_zh.md">中文报告</a></p></section>
"""
    if panels:
        html += f"""<script>
const panels = {catalog};
const picker = document.querySelector('#run');
function selectPanel() {{
  const [figure, archive] = panels[Number(picker.value)];
  document.querySelector('#matrix').src = figure;
  document.querySelector('#raw').href = archive;
}}
picker.addEventListener('change', selectPanel);
document.querySelectorAll('[data-index]').forEach(button => button.onclick = () => {{
  picker.value = button.dataset.index;
  selectPanel();
}});
</script>"""
    write_text(root / "index.html", html + "</body></html>\n")


def rebuild(root, runs, status):
    from phase3.figures import formal_overview, render

    training, conditional, rollout, seeds, matching = collect(root, runs, status)
    summaries = [*seeds, *aggregated(seeds)]
    alpha = [r for r in summaries if r["experiment"] == "4"]
    percentages = [r for r in summaries if r["experiment"] in GRIDS]
    columns = ["run_id", "experiment", "seed", "mode"]
    for file, rows, keys in (("training_summary", training, columns),
                            ("conditional_probability", conditional, [*columns, "probe", "state"]),
                            ("generalization_metrics", rollout, [*columns, "testing_start", "horizon"]),
                            ("matched_position_diagnostics", matching, [*columns, "state"]),
                            ("percentage_summary", percentages, ["experiment", "percentage", "seed", "horizon", "scope"]),
                            ("parity_summary", summaries, ["experiment", "percentage", "seed", "horizon", "scope"]),
                            ("alpha_summary", alpha, ["experiment", "alpha", "component", "seed", "horizon", "scope"])):
        csv_export(root / f"{file}.csv", rows, keys)
    mode = runs[0].mode
    groups = {group: (*grid, *(r["percentage"] for r in refinements(root) if r["experiment"] == group))
              for group, grid in GRIDS.items()}
    # Coarse completion is always evaluated against the preregistered grid.
    analysis = threshold_analysis(seeds, GRIDS, SEEDS, max(BUDGETS[mode].horizons))
    for group in groups:
        analysis[group]["planned_percentages"] = sorted(groups[group])
    write_json(root / "threshold_analysis.json", analysis)
    hardware = root / "hardware.json"
    benchmark_report(root, training, rollout, read_json(hardware) if hardware.exists() else {})
    figures, panels = render(root, runs, seeds, rollout, conditional, status)
    audit_path = root / "integrity_audit.json"
    complete_formal = (mode == "formal" and len(panels) == status["planned_runs"]
                       and status["rollouts_completed"] == status["planned_rollouts"] and audit_path.is_file())
    if complete_formal:
        audit = read_json(audit_path)
        complete_formal = audit["complete_scope"] and audit["verified_rollouts"] == status["planned_rollouts"]
    if complete_formal:
        horizon = max(BUDGETS[mode].horizons)
        relative = "figures/formal_overview.png"
        formal_overview(root / relative, [r for r in seeds if r["horizon"] == horizon], analysis, horizon)
        figures["overview"].append(relative)
    matrix_rows = list(matrix_diagnostics(root, panels))
    csv_export(root / "matrix_diagnostics.csv", matrix_rows, [*columns[:-1], "probe"])
    headline = report(root, status, runs, seeds, rollout, analysis, figures, panels, matrix_rows)
    dashboard(root, status, figures, panels, analysis, headline)
    if complete_formal:
        files = ("experiment_manifest.json", "experiment_status.json", "integrity_audit.json", "index.html")
        write_json(root / "publication_ready.json", {file: file_hash(root / file) for file in files})
