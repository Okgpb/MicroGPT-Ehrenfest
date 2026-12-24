"""Bilingual, data-derived findings and self-contained HTML."""
from base64 import b64encode
from html import escape
from statistics import mean, stdev

from core.common import write_json
from core.training import file_hash
from phase3.protocol import BUDGETS, run_dir
from phase3.reporting import write_text
from .protocol import COMMIT


def stats(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    if not values:
        return "—"
    def fmt(x):
        return f"{x:.3g}" if 0 < abs(x) < .0001 else f"{x:.4f}"
    return fmt(mean(values)) + (" ± " + fmt(stdev(values)) if len(values) > 1 else "")


def report(mode, state, audit, rows, thresholds, source, zh):
    def tr(cn, en):
        return cn if zh else en

    h = max(BUDGETS[mode].horizons)
    long = [r for r in rows if r["horizon"] == h]
    def selection(group, p):
        return [r for r in long if r["experiment"] == group and r["percentage"] == p]
    def value(group, p, metric):
        return stats(selection(group, p), metric)
    def metric(field, p=0):
        return value("6", p, field)

    out = ["# " + tr("从中心出发的 Ehrenfest 游走", "Ehrenfest walks from the center"),
           f"Task 6 · {mode} · {COMMIT}",
           tr(f"审计通过。{audit['verified_training']} 个模型，{audit['verified_rollouts']:,} 个起点批次，"
              f"{audit['verified_trajectories']:,} 条生成轨迹。加密 {state['refinement_configurations']} 个比例。",
              f"Audit passed for {audit['verified_training']} models, {audit['verified_rollouts']:,} start batches "
              f"and {audit['verified_trajectories']:,} generated paths. Added {state['refinement_configurations']} levels.")]
    if mode != "formal":
        out.append(tr("本次只验证执行流程。单种子小预算结果不用于推断正式阈值。",
                      "Single-seed pipeline check only. No formal threshold inference."))
    else:
        out += [tr("## 设计与判据", "## Design and criterion"),
                tr("原始 Ehrenfest，N=50。每个比例使用种子 11、17、29。1000 条训练序列按比例精确分配，"
                   "Uniform 可再次抽中 25。验证 128 条，测试 256 条，按最近整数分配。每条 1000 步，"
                   "上下文 1000。共享 MicroGPT 单层、4 头、宽度 16，Float64，逐序列更新 1000 次，"
                   "Adam 学习率从 0.01 线性衰减。每个起点自由生成 1000 条全词表轨迹，温度 1，"
                   "在同一条轨迹上读取 T=100 和 1000。未导入旧检查点。",
                   "Original Ehrenfest chain, N=50. Seeds 11, 17 and 29. Exact allocation of 1,000 training paths "
                   "allows Uniform to draw 25. Validation and test have 128 and 256 paths with nearest-integer "
                   "allocation. Length and context 1,000. Shared one-layer, four-head, width-16 MicroGPT in Float64. "
                   "One Adam update per path, 1,000 updates with linear decay from 0.01. Each start has 1,000 "
                   "unrestricted full-vocabulary paths at temperature one. Both horizons use the same paths. "
                   "No checkpoints were imported."),
                tr("表中为种子均值 ± 样本标准差。Conditional TV 先对每个状态的真实历史取 TV 均值，再对 51 个状态等权平均。"
                   "公共探针从每个起点取 32 条 100 步真实轨迹。矩阵显示平均概率，两者的 TV 计算顺序不同。"
                   "终点指标对 51 个测试起点等权。绝对差先逐种子取绝对值。",
                   "Values are seed means ± sample SD. Conditional TV averages per-history TV within state and then "
                   "weights all 51 states equally, using 32 true paths of 100 steps from each start. Matrix rows "
                   "show mean probabilities, so their TV can differ. Terminal metrics weight all starts equally. "
                   "Absolute gaps are computed before seed averaging."),
                tr("## 奇偶条纹与判据", "## Parity stripes and threshold")]
        same, opposite, signed = (metric(k) for k in ("same_terminal_tv", "opposite_terminal_tv", "signed_gap"))
        out.append(tr(f"0% 时，T=1000 的同奇偶起点（奇数）TV 为 {same}，异奇偶（偶数）为 {opposite}。"
                      f"奇减偶为 {signed}。训练状态与位置的奇偶互信息为 {metric('training_parity_position_mi_bits')} bit。",
                      f"At 0% and T=1,000, same-parity (odd) TV is {same} and opposite-parity (even) TV is "
                      f"{opposite}. Odd minus even is {signed}. Training state–position parity MI is "
                      f"{metric('training_parity_position_mi_bits')} bits."))
        out.append(tr("沿用 Phase 3A 判据，平均绝对差须降至 0% 的 20% 或以下，且三个配对种子的绝对差、"
                      "公共历史 TV 和下一步错误奇偶质量各自严格降低。仅按 T=1000 的基础网格选取一轮加密区间，"
                      "T=100 作为补充。首次满足仅指实测点，不代表单调、统计显著性检验或相变。",
                      "The mean absolute gap must reach at most 20% of its 0% value. Each matched seed must improve "
                      "in absolute gap, common TV and wrong next parity mass. One refinement pass uses the T=1,000 "
                      "base grid only. T=100 is supplementary. First attainment on a sampled grid does not establish "
                      "monotonicity, statistical significance or a phase transition."))
        for horizon, groups in thresholds.items():
            for key, analysis in groups.items():
                c = analysis["candidate"]
                label = "Task 6" if key == "6" else "Phase 3A"
                if c:
                    p, left = c["percentage"], c["previous_evaluated"]
                    gap = stats([r for r in rows if r["experiment"] == key and r["percentage"] == p
                                 and r["horizon"] == int(horizon)], "absolute_gap")
                    out.append(tr(f"{label}，T={horizon} 首次满足于 {p:g}%（前一实测点 {left:g}%）。"
                                  f"绝对差 {gap}，条件 TV {value(key,p,'common_tv')}，"
                                  f"下一步错误奇偶质量 {value(key,p,'wrong_next_parity_mass')}。",
                                  f"{label}, T={horizon}, first met at {p:g}% after {left:g}%. Absolute gap "
                                  f"{gap}, "
                                  f"conditional TV {value(key,p,'common_tv')}, wrong next parity mass "
                                  f"{value(key,p,'wrong_next_parity_mass')}."))
                else:
                    out.append(tr(f"{label}，T={horizon} 没有实测点满足全部条件。",
                                  f"{label}, T={horizon}, no level meets all conditions."))
        candidate = thresholds["1000"]["6"]["candidate"]
        if candidate:
            p = candidate["percentage"]
            previous = candidate["previous_evaluated"]
            cutoff = .2*candidate["baseline_mean_absolute_gap"]
            out.append(tr(f"T=1000 的判据线为 {cutoff:.5f}，{previous:g}% 的平均绝对差为 {metric('absolute_gap',previous)}。"
                          f"在 {p:g}% 时，每个种子相对 0% 的三项指标都降低了。20% 比例判据只施加于种子均值。"
                          f"此时终点 TV 为 {metric('all_terminal_tv',p)}，错误终点奇偶率为 "
                          f"{metric('all_wrong_terminal_parity_rate',p)}。仍有大量轨迹落在错误奇偶类。",
                          f"The T=1,000 cutoff is {cutoff:.5f}. At {previous:g}% the absolute gap is "
                          f"{metric('absolute_gap',previous)}. At {p:g}% all three metrics improve from baseline "
                          "for every seed. The 20% cutoff applies to the mean only. Terminal TV remains "
                          f"{metric('all_terminal_tv',p)} with wrong parity {metric('all_wrong_terminal_parity_rate',p)}."))
            out.append(f"| {p:g}% · seed | Absolute gap | Conditional TV | Wrong next parity |\n|---|---|---|---|\n" +
                       "\n".join(f"| {r['seed']} | {r['absolute_gap']:.5f} | {r['common_tv']:.5f} | "
                                 f"{r['wrong_next_parity_mass']:.5f} |" for r in selection("6", p)))
        out.append(tr("## 覆盖、边界与未见输入", "## Coverage, boundaries and unseen inputs"))
        for group, label in (("6", "Task 6"), ("3A", "Phase 3A")):
            if not selection(group, 0):
                continue
            def v(k):
                return value(group, 0, k)
            out.append(tr(f"{label} 在 0% 时输入覆盖率 {v('input_coverage')}，公共历史 TV {v('common_tv')}，"
                          f"未见状态 TV {v('unseen_tv')}。单状态边界正确概率 P(1|0) 为 {v('single_left_correct')}，"
                          f"P(49|50) 为 {v('single_right_correct')}。真实历史对应为 {v('common_history_left_correct')} 和 "
                          f"{v('common_history_right_correct')}。",
                          f"{label} at 0% has input coverage {v('input_coverage')}, common TV {v('common_tv')} "
                          f"and unseen TV {v('unseen_tv')}. Single-state P(1|0) and P(49|50) are "
                          f"{v('single_left_correct')} and {v('single_right_correct')}. True-history values are "
                          f"{v('common_history_left_correct')} and {v('common_history_right_correct')}."))
            for probe, cn, en in (("single", "单状态", "Single"), ("common_history", "公共历史", "True history")):
                lower, upper, both, high = [v(probe+"_unseen_"+k) for k in ("lower","upper","center_neighbors","n_minus_one")]
                out.append(tr(f"{label} {cn}在未见输入上分给 24、26 的概率分别为 {lower}、{upper}，"
                              f"合计 {both}，分给 49 的概率为 {high}。",
                              f"{label} · {en} on unseen inputs assigns {lower} to 24, {upper} to 26 "
                              f"({both} combined) and {high} to 49."))
        if source["available"]:
            out.append(tr("## 与 Phase 3A 的配对比较", "## Matched comparison with Phase 3A"))
            reverse = all(a["signed_gap"]*b["signed_gap"] < 0 for a in selection("6",0)
                          for b in selection("3A",0) if a["seed"] == b["seed"])
            out.append(tr(f"50 起点的奇减偶为 {value('3A',0,'signed_gap')}。"
                          + ("三个配对种子的条纹方向均反转。" if reverse else "三个种子的条纹反转并不一致。")
                          + "起点位置和初始奇偶性同时改变，无法分离二者的因果贡献。两组未见状态集合可能不同。"
                          "100% 时已无固定成分，同异奇偶仅指相对名义固定起点的分组。两次扫描的加密网格不同。"
                          "两组的阈值各以自己的 0% 为基准，不能根据首次达标的先后判断哪组更好。",
                          f"Start 50 has odd minus even {value('3A',0,'signed_gap')}. "
                          + ("All three paired seeds reverse direction. " if reverse else "Reversal varies by seed. ")
                          + "Start position and initial parity change together, precluding separate causal attribution. "
                          "Unseen sets can differ. At 100% the grouping uses the nominal fixed state only. "
                          "The refinement grids differ. Each cutoff uses its own 0% baseline, so earlier attainment "
                          "alone cannot rank the models."))
            baseline = {r["seed"]: r for r in selection("3A", 0)}
            delta = [{k: r[k] - baseline[r["seed"]][k] for k in
                      ("input_coverage", "common_tv", "conditional_first_step_tv")}
                     for r in selection("6", 0)]
            cov, tv, first = [stats(delta, k) for k in ("input_coverage", "common_tv", "conditional_first_step_tv")]
            shared = sorted({r["percentage"] for r in long if r["experiment"]=="6"} &
                            {r["percentage"] for r in long if r["experiment"]=="3A"} - {100})
            worse = sum(mean(r["common_tv"] for r in selection("6",p)) >
                        mean(r["common_tv"] for r in selection("3A",p)) for p in shared)
            out.append(tr(f"0% 时，以中心减边界计算，覆盖率差为 {cov}，条件 TV 差为 {tv}，首步 TV 差为 {first}。"
                          f"中心组的首步平均误差稍小，但两个边界的正确概率都接近零。50 起点组对右端保留高正确率。"
                          f"在低于 100% 的 {len(shared)} 个共有实测比例中，中心组有 {worse} 个比例的平均条件 TV 更高。"
                          "按公共真实历史衡量，没有证据表明改用中心起点能改善全局学习。"
                          "固定起点 50 的每条路径必经右端并先走到 49，中心起点则缺少这种对边界的直接监督。",
                          f"At 0%, paired center minus edge differences are {cov} for coverage, {tv} for conditional "
                          f"TV and {first} for first-step TV. The center model has slightly lower mean first-step "
                          "error but near-zero accuracy at both boundaries. Starting at 50 preserves right-edge "
                          f"accuracy. At {worse} of {len(shared)} shared levels below 100%, center training has "
                          "higher mean conditional TV. The common histories provide no evidence of improved global "
                          "learning. Every path starting at 50 supplies the deterministic 50 to 49 example. "
                          "Center starts lack this direct supervision at the boundary."))
            controls = list(source["uniform_controls"].values())
            identical = sum(c["identical_rollout_batches"] for c in controls)
            equal = sum(all(c[k] for k in ("split_hashes_equal","initialization_equal","final_equal")) for c in controls)
            out.append(tr(f"对照读取了历史档案中 {source['runs']} 个 Phase 3A 模型。100% 重新训练后，"
                          f"{equal}/3 个种子的数据、初始及最终权重完全一致，{identical}/153 个起点批次的轨迹哈希相同。"
                          "跨比例与组间共享随机流，统计单位为种子。",
                          f"Comparison uses {source['runs']} archived Phase 3A models. At 100%, {equal}/3 seeds "
                          f"matched in data, initial and final weights after fresh training. {identical}/153 path "
                          "batch hashes matched. Random streams are shared across conditions. The seed is the "
                          "replication unit."))
        else:
            out.append(tr("本机未找到 Phase 3A 原始档案。", "No local Phase 3A archive found."))
        out.append(tr("## 怎样解读差距缩小", "## Interpreting the smaller gap"))
        out.append(tr(f"从 0% 到 5%，同奇偶起点的终点 TV 从 {same} 升至 {metric('same_terminal_tv',5)}，"
                      f"异奇偶从 {opposite} 降至 {metric('opposite_terminal_tv',5)}。这两种变化都会缩小差距。"
                      f"在 10% 时训练已覆盖所有状态，条件 TV 仍为 {metric('common_tv',10)}。"
                      "未见输入上的竖线主要指向 26，24 次之，两列并不对称。加入真实历史后集中度降低。"
                      "因此中心训练重现了 Phase 3A 中固定起点的奇偶偏差和对特定列的依赖，但依赖的列发生了变化。",
                      f"From 0% to 5%, same-parity terminal TV rises from {same} to {metric('same_terminal_tv',5)} "
                      f"while opposite-parity TV falls from {opposite} to {metric('opposite_terminal_tv',5)}. "
                      f"Both changes narrow the gap. At 10% every state was visited, yet conditional TV is "
                      f"{metric('common_tv',10)}. On unseen inputs the single-state stripe favors 26 over 24. "
                      "True histories weaken this concentration. The fixed-start parity shortcut and concentration "
                      "on specific output columns recur with a different preferred column."))
        out.append(tr(f"100% 时条件 TV 为 {metric('common_tv',100)}，终点 TV 为 {metric('all_terminal_tv',100)}，"
                      f"平均绝对奇偶差为 {metric('absolute_gap',100)}，错误终点奇偶率为 {metric('all_wrong_terminal_parity_rate',100)}，"
                      f"非法转移率为 {metric('all_illegal_transition_rate',100)}。奇偶差小仍可能伴随两组都错，"
                      "需结合条件分布、非法质量及终点 TV 减错误奇偶率的残差判断。只有三个种子，终点 TV 也受有限采样影响。",
                      f"At 100%, conditional TV is {metric('common_tv',100)}, terminal TV is {metric('all_terminal_tv',100)} "
                      f"with absolute gap {metric('absolute_gap',100)}, wrong terminal parity {metric('all_wrong_terminal_parity_rate',100)} "
                      f"and illegal transition rate {metric('all_illegal_transition_rate',100)}. A small parity "
                      "gap permits similar errors in both groups. Check the conditional laws, illegal mass and "
                      "terminal TV minus wrong parity. Only three seeds are available and terminal TV includes sampling error."))
    out.append(f"## Task 6 · T={h}")
    out.append("| Uniform | TV odd | TV even | Mean abs gap | Conditional TV | Wrong next parity | Input coverage | Residual TV |\n"
               "|---|---|---|---|---|---|---|---|\n" + "\n".join(
                   f"| {p:g}% | " + " | ".join(metric(k, p) for k in (
                       "odd_terminal_tv", "even_terminal_tv", "absolute_gap", "common_tv",
                       "wrong_next_parity_mass", "input_coverage", "all_residual_tv")) + " |"
                   for p in sorted({r["percentage"] for r in long if r["experiment"] == "6"})))
    return "\n\n".join(out) + "\n"


def article(text):
    html = []
    for block in text.strip().split("\n\n"):
        if block.startswith("|"):
            html.append("<div class=wrap><table>")
            for i, line in enumerate(block.splitlines()):
                if i == 1:
                    continue
                tag = "td" if i else "th"
                html.append("<tr>" + "".join(f"<{tag}>{escape(v)}</{tag}>" for v in line.strip("|").split("|")) + "</tr>")
            html.append("</table></div>")
        else:
            tag = "h1" if block.startswith("# ") else "h2" if block.startswith("## ") else "p"
            html.append(f"<{tag}>{escape(block.lstrip('# '))}</{tag}>")
    return "".join(html)


def publish(root, runs, state, audit, combined, thresholds, charts, source):
    def picture(path):
        data = b64encode((root / path).read_bytes()).decode("ascii")
        return f'<img alt="{escape(str(path))}" loading="lazy" src="data:image/png;base64,{data}">'

    documents = {}
    for lang in ("zh", "en"):
        body = report(runs[0].mode, state, audit, combined, thresholds, source, lang == "zh")
        write_text(root / f"reports/report_{lang}.md", body)
        documents[lang] = article(body)
    parts = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MicroGPT · Ehrenfest · Task 6</title>
<style>body{margin:auto;max-width:1120px;background:#f3f6f9;color:#162f47;font:16px/1.7 system-ui;padding:2vw}
nav{display:flex;gap:1.5em;flex-wrap:wrap;background:#13344d;color:white;padding:1em}
nav a{color:#bcece4}h1,h2{line-height:1.3}section,details,figure{background:white;padding:1.3em;margin:1em 0}
p{max-width:88ch}summary{cursor:pointer;color:#146257;font-weight:600}img{display:block;width:100%;height:auto}
.wrap{overflow:auto}table{white-space:nowrap;font-size:.84em;border-collapse:collapse}
td,th{padding:.5em;text-align:right;border-bottom:1px solid #dee6ec}th{background:#e4f3f0}
</style><nav>MICROGPT / 06 <a href="#zh">中文</a><a href="#en">English</a>
<a href="#curves">Curves</a><a href="#models">Matrices</a></nav>""",
             '<section id="zh">' + documents["zh"] + '</section>',
             '<details id="en"><summary>English report</summary>' + documents["en"] + '</details>',
             '<h2 id="curves">Percentage sweep</h2>']
    for path in charts:
        parts.append("<figure>" + picture(path) + "</figure>")
    parts.append('<h2 id="models">Transition matrices</h2>')
    for run in sorted(runs, key=lambda r: (r.percentage, r.seed)):
        parts.append(f'<details><summary>Uniform {run.percentage:g}% · seed {run.seed}</summary>'
                     + picture(f"figures/matrices/{run.key}.png") + "</details>")
    if source.get("available"):
        for path in sorted((root / "figures/comparison_matrices").glob("*.png"), key=lambda f: float(f.stem[1:])):
            parts.append(f'<details><summary>25 vs 50 · Uniform {path.stem[1:]}%</summary>'
                         + picture(path.relative_to(root).as_posix()) + "</details>")
    write_text(root / "index.html", "\n".join(parts) + "</html>")
    files = [*root.glob("*.csv"), *root.glob("reports/*.md"), *root.glob("figures/**/*.png"),
             root / "index.html", root / "integrity_audit.json", root / "threshold_analysis.json",
             root / "experiment_status.json", root / "experiment_manifest.json",
             *(run_dir(root, r) / "conditional_probabilities.npz" for r in runs)]
    write_json(root / "publication_checksums.json",
               {path.relative_to(root).as_posix(): file_hash(path) for path in files})
