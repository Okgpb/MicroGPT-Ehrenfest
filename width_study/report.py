"""English research report and a portable, self-contained HTML view."""
from base64 import b64encode
from html import escape
from pathlib import Path

from core.common import read_json
from phase3.reporting import write_text
from .protocol import ARMS, BASE_COMMIT, BUDGETS, WIDTHS


def fmt(x):
    if x is None:
        return "—"
    if x==0:
        return "0"
    if abs(x)<.0001:
        return f"{x:.3g}"
    if abs(x)>1000:
        return f"{x:,.0f}"
    return f"{x:.4f}"


def table(head,rows):
    def line(values):
        return "| " + " | ".join(map(str,values)) + " |"
    return "\n".join([line(head),line(["---"]*len(head)),*(line(r) for r in rows)])


def research(root,mode,summary,audit):
    b = BUDGETS[mode]
    h = max(b.horizons)
    lookup = {(x["arm"],x["width"],x["horizon"],x["metric"]):x for x in summary}

    def cell(arm,w,k,t=h,delta=False):
        row = lookup.get((arm,w,t,k))
        if row is None:
            return "—"
        m,s = ("delta_mean","delta_sample_sd") if delta else ("mean","sample_sd")
        return fmt(row[m])+(" ± "+fmt(row[s]) if row[s] is not None and k!="parameters" else "")

    def grid(keys,names,t=h,delta=False):
        return table(["Training start","d",*names],
                     [[a.title(),w,*[cell(a,w,k,t,delta) for k in keys]] for a in ARMS for w in WIDTHS])

    primary = ("common_tv","illegal_transition_rate","terminal_tv")
    names = ("Conditional TV","Illegal step rate","Terminal TV")
    text = ["# Model width and the Ehrenfest transition law",
            f"MicroGPT  /  {mode.upper()}  /  {audit['models']} models  /  {audit['paths']:,} generated paths"]
    if mode!="formal":
        text += ["Single-seed pipeline and runtime check. These values are excluded from the scientific comparison."]
        if mode=="pilot":
            forecast = read_json(root/"forecast.json")
            text += [f"Estimated full compute time {forecast['estimated_hours']:.2f} hours and storage "
                     f"{forecast['estimated_GiB']:.2f} GiB. "+forecast["assumptions"]]
        return "\n\n".join(text+[grid(primary,names)])
    text += ["## Main findings"]
    for a in ARMS:
        effects = [lookup[a,24,h,k] for k in primary]
        text.append(f"{a.title()} training, d=24 relative to d=16. Mean conditional TV changed by "
                    f"{effects[0]['delta_mean']:+.4f}, illegal step rate by "
                    f"{100*effects[1]['delta_mean']:+.4f} percentage points and terminal TV by "
                    f"{effects[2]['delta_mean']:+.4f}. "
                    f"Terminal TV decreased in {sum(effects[2]['delta_'+str(s)]<0 for s in (11,17,29))} of 3 seeds.")
    text += ["## Design",
             "The original N=50 Ehrenfest chain moves up with probability (50−x)/50 and down with probability x/50. "
             "One arm starts every training path at 50. The other samples each initial state uniformly from 0 through 50. "
             "Within each arm and seed, only width varies. Four heads give head sizes 3, 4, 5 and 6. The one-block "
             "model retains RMSNorm, residuals, a ReLU MLP of width 4d, learned state and position embeddings, "
             "and an untied 51-logit output. The parameter count is 1,102d + 12d².",
             "For each seed (11, 17, 29) and start law, all widths share 1,000 training, 128 validation and 256 test "
             "paths, each 1,000 transitions long. The context spans the full input. A shuffled pass gives 1,000 "
             "Adam updates and 1,000,000 supervised tokens. Learning rate 0.01 decays linearly, with β=(0.85,0.99) "
             "and ε=10⁻⁸. We use Float64 and the original seeded normal initialization (SD 0.08). The tensors have "
             "different shapes. Width also changes the size of each head and MLP. Compute varies at equal token count.",
             "Each testing state supplies 1,000 unmasked autoregressive paths at temperature one. We evaluate the same "
             "paths at 100 and 1,000 steps. A separate exact sampler uses the same number of paths. Common true histories "
             "consist of 32 paths of length 100 from each state. We take TV against the exact next-state law before "
             "averaging over histories within state, then weight all states equally. The visitation-weighted version "
             "weights all probe tokens equally. A one-token probe exposes first-step behavior. The saved matrices show "
             "mean distributions. Their TV can be smaller than mean per-history TV.",
             "## Prespecified primary outcomes",
             "Values are means ± sample SD over three seeds. Each rollout metric first weights all 51 test starts "
             "equally. The primary rollout horizon is 1,000. Lower values are better for all three metrics.",
             grid(primary,names),
             "## Matched differences from d=16",
             "Each entry subtracts the d=16 result within arm and seed before taking the mean and sample SD. "
             "Negative changes indicate smaller errors. The paired sample size is three.",
             grid(primary,names,delta=True)]
    for a in ARMS:
        rows = []
        for w in (12,20,24):
            for k,name in zip(primary,names):
                item = lookup[a,w,h,k]
                rows.append([w,name,*[fmt(item[f"delta_{s}"]) for s in (11,17,29)]])
        text += [f"### {a.title()} paired changes",table(["d","Metric","11","17","29"],rows)]
    text += ["## Conditional learning and generalization",
             grid(("train_nll","validation_nll","test_nll","test_excess_nll"),("Train NLL","Validation NLL","Test NLL","Test excess")),
             "NLL is in nats per transition. Excess NLL subtracts the exact law on the same observed targets. "
             "Rare edge states can contribute little to this score. History dispersion is the state-balanced "
             "root mean square L2 deviation of individual laws from their state's mean, computed within state first.",
             grid(("single_state_balanced_tv","common_history_visitation_weighted_tv","common_history_state_balanced_illegal_mass",
                   "common_history_state_balanced_wrong_parity_mass","history_sd_l2"),
                  ("First-step TV","Weighted TV","Illegal mass","Wrong next parity","History dispersion")),
             grid(("common_history_state_balanced_up_error","common_history_state_balanced_down_error",
                   "common_history_state_balanced_boundary_error","test_excess_nll"),
                  ("Up error","Down error","Boundary TV","Test excess NLL")),
             grid(("coverage","common_history_unseen_tv","common_history_rare_tv","common_history_observed_tv","worst_terminal_tv"),
                  ("Coverage","Unseen TV","Rare TV","Frequent TV","Worst terminal TV")),
             "Unseen, rare and frequent correspond to 0, 1–99 and at least 100 training inputs. A dash marks "
             "an empty stratum. Worst terminal TV averages each seed's highest start-specific error.",
             "## Parity and coverage",
             "For fixed training, even testing states share the parity of 50. Odd testing states have the opposite parity. "
             "The signed gap is odd minus even. As a sensitivity analysis, each odd state is also contrasted with the "
             "average of its two adjacent even states. We retain triples only when all three training counts are at least 100. "
             "This balances local position and removes unseen and rare states. Residual count differences and curvature "
             "can remain. Within seed these comparisons use exactly the same states across widths. Uniform has no "
             "preferred training parity.",
             grid(("even_terminal_tv","odd_terminal_tv","signed_gap","absolute_gap","matched_gap_terminal_tv",
                   "matched_triplets"),("Even TV","Odd TV","Signed gap","Abs. gap","Local gap","Triples"))]
    for t in b.horizons:
        text += [f"## Free generation at T={t}",
                 grid(("terminal_tv","reference_terminal_tv","wrong_terminal_parity_rate","residual_tv","time_dependent_tv_mean"),
                      ("Terminal TV","Exact sampler TV","Wrong parity","Residual TV","Mean time TV"),t),
                 grid(("illegal_transition_rate","fraction_with_illegal","mean_first_illegal_if_any",
                       "restricted_mean_legal_steps","mean_trajectory_rmse","occupation_tv_finite_exact"),
                      ("Illegal rate","Any illegal","First event","Legal steps","Mean path RMSE","Occupation TV"),t)]
    text += ["The first event is the mean step of the first illegal transition among affected paths. The legal-step "
             "mean counts the initial legal prefix, capped at the horizon. Survival is the probability that this prefix "
             "lasts through a given step. Occupation compares the latter half of each ensemble to the finite-time law. "
             "The exact-sampler TV quantifies finite sampling against analytic theory. It cannot simply be subtracted "
             "as an unbiased error correction. Wrong parity is impossible for the exact chain. Residual TV subtracts "
             "wrong terminal parity mass from TV and is not a conditional distance.",
             "## Cost and efficiency",
             grid(("parameters","fit_s","ms_update","inference_steps_s","training_peak_MiB","inference_peak_MiB"),
                  ("Parameters","Fit s","ms/update","Transitions/s","Fit MiB","Rollout MiB")),
             "Fit time includes synchronized optimization steps and excludes milestone evaluation, checkpoint I/O "
             "and final scoring. Throughput divides generated transitions by synchronized generation time including "
             "device transfer. CPU archival can overlap. Memory is peak allocated CUDA memory as recorded by the shared "
             "runner. Timing depends on hardware, power, thermal state and kernel shapes. Execution order rotates "
             "within matched blocks. The speed results describe this device and batch size."]
    interpretation = Path(__file__).with_name("interpretation.md")
    if interpretation.exists():
        # Only attach the commentary to the actual archived measurements.
        from core.training import file_hash
        if (interpretation.with_suffix(".sha256").read_text().strip()==file_hash(root/"summary.csv")):
            text.append(interpretation.read_text(encoding="utf8").strip())
    text += ["## Scope and limits",
             "With three seeds, uncertainty is descriptive. The trajectories share streams within paired comparisons "
             "and do not constitute independent training replicates. The fixed learning rate and update budget can "
             "favor a particular width. A wider network can represent more state-specific rules while also fitting "
             "position cues. Extra capacity cannot supply missing visits to a boundary. This experiment cannot isolate "
             "the individual roles of head size, MLP size, optimization and state coverage, or establish an optimum outside "
             "the four tested widths.",f"Source base {BASE_COMMIT}. Full seed values, paired changes and sample SD are in summary.csv."]
    return "\n\n".join(text)+"\n"


def html_report(body):
    parts = []
    for block in body.strip().split("\n\n"):
        if block.startswith("|"):
            parts.append('<div class="wide"><table>')
            for i,line in enumerate(block.splitlines()):
                if i==1:
                    continue
                tag = "td" if i else "th"
                parts.append("<tr>"+"".join(f"<{tag}>{escape(s.strip())}</{tag}>"
                                            for s in line.strip("|").split("|"))+"</tr>")
            parts.append("</table></div>")
        else:
            n = len(block)-len(block.lstrip("#"))
            tag = f"h{n}" if n else "p"
            parts.append(f"<{tag}>{escape(block.lstrip('# '))}</{tag}>")
    return "".join(parts)


def publish(root,mode,data,summary,charts,audit):
    report = research(root,mode,summary,audit)
    write_text(root/"report_en.md",report)
    hardware = read_json(root/"hardware.json")
    tests = (root.parent/"regression.log")
    logs = tests.read_text(encoding="utf-8-sig") if tests.exists() else ""
    validation = ["# Validation record",f"{mode.upper()} · {hardware['device']} · PyTorch {hardware['torch']} · "
                  f"Python {hardware['python']} · NumPy {hardware['numpy']}",
                  f"Checked {audit['models']} models and {audit['batches']} start batches containing "
                  f"{audit['paths']:,} paths. Discrepancies {len(audit['errors'])}.",
                  "The audit regenerated all splits and membership masks, compared split hashes, reconstructed the "
                  "shuffle permutation and learning rate schedule, verified parameter totals and initial weights, "
                  "loaded final checkpoints, compared optimized and full-context logits, checked matrix support, "
                  "normalization and TV, regenerated simulator references and recomputed metrics from archived paths. "
                  "Sampling seeds and batch shapes match across widths. Generated tokens may diverge.",
                  "The CPU and CUDA test cases cover all four widths, resume, rejection of mismatched checkpoint "
                  "widths, gradients and last-token lookup. Full dataset equivalence is tested against both Phase 3A endpoints."]
    if data.get("legacy_check"):
        validation += ["Historical d=16 controls were compared after fresh training. No checkpoint was imported.",
                       table(["Run","Data","Initial","Final","Path batches"],
                             [[r["run_id"],*[r.get(k,"—") for k in ("split_hashes","initial_weights","final_weights",
                                                                   "matching_path_batches")]] for r in data["legacy_check"]])]
    if logs:
        validation += ["## Regression log","\n".join("    "+s for s in logs.splitlines())]
    write_text(root/"validation.md","\n\n".join(validation))
    html = ["""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MicroGPT | Width study</title><style>
body{max-width:1190px;margin:0 auto;background:#f3f6f9;color:#16314a;font:16px/1.65 system-ui;padding:2vw}
header{background:#15344d;color:#fff;padding:2em}header h1{font-size:2.3em;margin:0 0 .35em}
nav{display:flex;flex-wrap:wrap;gap:1.8em;padding:1em;background:#d9eae8}
a,summary{color:#126659;font-weight:650;cursor:pointer}
article,figure,details{background:white;margin:1em 0;padding:1.4em}
img{width:100%;display:block}p{max-width:95ch}.wide{overflow-x:auto}
th,td{padding:.45em .75em;text-align:right;border-bottom:1px solid #d6dfe6;white-space:nowrap}
th{background:#e7f1f3}table{border-collapse:collapse;font-size:.85em}h2{margin-top:1.6em}
tr:hover{background:#f4f8f9}</style><header><h1>MicroGPT / Width study</h1>""",
            f"{mode.upper()} · {audit['models']} models · {audit['paths']:,} paths · archive audit passed</header>",
            '<nav><a href="#primary">Outcomes</a><a href="#study">Report</a><a href="#plots">Diagnostics</a>'
            '<a href="#matrices">Transition matrices</a></nav>']
    def picture(name):
        png = b64encode((root/name).read_bytes()).decode("ascii")
        return f'<img loading="lazy" alt="{name}" src="data:image/png;base64,{png}">'
    html += ['<figure id="primary">'+picture(charts[0])+picture(charts[1])+'</figure>',
             '<article id="study">'+html_report(report)+'</article>','<h2 id="plots">Diagnostics</h2>']
    html.extend("<figure>"+picture(p)+"</figure>" for p in charts[2:] if "/matrices/" not in p)
    html.append('<h2 id="matrices">Transition matrices</h2>')
    for p in charts:
        if "/matrices/" in p:
            html.append("<details><summary>"+Path(p).stem.replace("_"," ")+"</summary>"+picture(p)+"</details>")
    write_text(root/"index.html","\n".join(html)+"</html>")
    from .checks import check
    check(root,mode)
