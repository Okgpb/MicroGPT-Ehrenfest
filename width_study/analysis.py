"""Width summaries. Aggregate starts within model before comparing matched seeds."""
from collections import defaultdict
from statistics import mean, median, stdev

import numpy as np
import torch

from core.common import read_json, write_json
from core.output import csv_export
from core.generation import rollout_dir
from phase3.protocol import Run as Original
from phase3.verify import require
from .protocol import ARMS, BUDGETS, WIDTHS, ROOT, runs, starts, run_dir

ID = ["arm","width","seed","run_id"]
GEN = ("illegal_transition_rate","fraction_with_illegal","restricted_mean_legal_steps",
       "terminal_tv","wrong_terminal_parity_rate","residual_tv","mean_trajectory_rmse",
       "time_dependent_tv_mean","occupation_tv_stationary","occupation_tv_finite_exact","first_step_tv")
PROBE = ("tv","illegal_mass","wrong_parity_mass","up_error","down_error","boundary_error")


def summarize(rows, groups, fields):
    """Long-form marginal and paired results with available-case sample SD."""
    sets = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in groups)
        sets[key][row["seed"]] = row
    output = []
    for key, seeds in sets.items():
        labels = dict(zip(groups,key))
        base = sets[tuple(16 if k == "width" else labels[k] for k in groups)]
        for metric in fields:
            values = {s:r[metric] for s,r in seeds.items() if r.get(metric) is not None}
            if not values:
                continue
            diff = {s:v-base[s][metric] for s,v in values.items() if base[s].get(metric) is not None}
            output.append({**labels,"metric":metric,"n":len(values),"mean":mean(values.values()),
                           "sample_sd":stdev(values.values()) if len(values)>1 else None,
                           "paired_n":len(diff), "delta_mean":mean(diff.values()) if diff else None,
                           "delta_sample_sd":stdev(diff.values()) if len(diff)>1 else None,
                           **{f"seed_{s}":v for s,v in values.items()},
                           **{f"delta_{s}":v for s,v in diff.items()}})
    return output


def conditioned(rows):
    # Match each odd start to its two adjacent even starts. All three must
    # have >=100 training inputs; local linear trends then cancel.
    by = {r["testing_start"]:r for r in rows}
    odd = [i for i in sorted(by) if i%2 and all(j in by and by[j]["input_count"] >= 100
                                                for j in (i-1,i,i+1))]
    result = {"matched_triplets":len(odd)}
    for field in ("terminal_tv","wrong_terminal_parity_rate","illegal_transition_rate","first_step_tv"):
        for label,parity in (("even",0),("odd",1)):
            values = [row[field] for i,row in by.items() if i%2==parity]
            result[f"{label}_{field}"] = mean(values) if values else None
        for label in ("unseen","rare","observed"):
            values = [r[field] for r in rows if r["coverage_group"]==label]
            result[f"{label}_{field}"] = mean(values) if values else None
        result["matched_gap_"+field] = mean(by[i][field]-(by[i-1][field]+by[i+1][field])/2
                                             for i in odd) if odd else None
    if result["odd_terminal_tv"] is not None and result["even_terminal_tv"] is not None:
        result["signed_gap"] = result["odd_terminal_tv"]-result["even_terminal_tv"]
        result["absolute_gap"] = abs(result["signed_gap"])
    return result


def compare_legacy(r,d):
    old = ROOT.parents[2]/"phase3"/"results"/"formal"
    legacy = Original("3A",r.mixture_tenths,None,r.seed,r.mode)
    ref = run_dir(old,legacy)
    if not (ref/"final.pt").exists():
        return dict(run_id=r.key, available=False)
    def same(file):
        a,b = [torch.load(folder/file,map_location="cpu",weights_only=True)["model"] for folder in (ref,d)]
        return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    train,prev = (read_json(folder/"training.json") for folder in (d,ref))
    return dict(run_id=r.key,available=True,split_hashes=train["data_hashes"]==prev["data_hashes"],
                initial_weights=same("step_0.pt"),final_weights=same("final.pt"),
                matching_path_batches=sum(read_json(rollout_dir(ref,i)/"metrics.json")["paths_sha256"] ==
                                          read_json(rollout_dir(d,i)/"metrics.json")["paths_sha256"]
                                          for i in starts(r)))


def collect(root,mode):
    b = BUDGETS[mode]
    tables = defaultdict(list)
    exact_curves = {}
    for r in runs(mode):
        d = run_dir(root,r)
        ident = dict(arm=r.component,width=r.width,seed=r.seed,run_id=r.key)
        tr,con = (read_json(d/f"{name}.json") for name in ("training","conditional"))
        if r.width==16 and mode=="formal":
            tables["legacy_check"].append(compare_legacy(r,d))
        common = con["probes"]["common_history"]
        validation = {v["step"]:v["validation_window_nll"] for v in tr["milestones"]}
        for event in [dict(step=0), *tr["history"]]:
            tables["learning_curves"].append({**ident,**event,"validation_nll":validation.get(event["step"])})
        base = dict(**ident,parameters=tr["parameter_count"],trainable=tr["trainable_parameters"],
                    fit_s=tr["fit_seconds"],training_wall_s=tr["wall_seconds"],ms_update=1000*tr["fit_seconds"]/b.train,
                    training_peak_MiB=tr["peak_cuda_bytes"]/2**20 if tr["peak_cuda_bytes"] else None,
                    train_nll=tr["training_window_nll"], train_online_nll=tr["training_online_nll"],
                    train_exact_nll=con["training_exact_nll"],train_excess_nll=con["training_excess_nll"],
                    coverage=con["input_coverage"],common_tv=common["summary"]["state_balanced_tv"],
                    history_sd_l2=mean(v["full_distribution_history_sd_l2"] for v in common["states"]),
                    adjacent_position_tv=con["parity"]["matched_position"]["mean_adjacent_pair_tv"])
        for name,probe in con["probes"].items():
            for state,coverage in zip(probe["states"],con["coverage"]):
                tables["conditional_states"].append({**ident,"probe":name,**coverage,**state})
            for key,v in probe["summary"].items():
                if key in ("nll","exact_nll","excess_nll","unseen_tv","rare_tv","observed_tv") or any(
                        key==prefix+field for prefix in ("state_balanced_","visitation_weighted_") for field in PROBE):
                    base[name+"_"+key] = v
        np.testing.assert_allclose(base["validation_nll"],validation[b.train],rtol=0,atol=1e-10)
        by_horizon = defaultdict(list)
        curves = []
        times,peaks = [],[]
        for i in sorted(starts(r)):
            folder = rollout_dir(d,i)
            marker = read_json(folder/"metrics.json")
            times.append(marker["seconds"])
            if marker["peak_cuda_bytes"]:
                peaks.append(marker["peak_cuda_bytes"])
            ref = root/"reference"/f"N{r.n}_ehrenfest"/f"start{i:03d}"
            if i not in exact_curves:
                with np.load(ref/"trajectories.npz") as paths, np.load(ref/"theory.npz") as law:
                    x = paths["paths"]
                    counts = np.bincount((x+np.arange(x.shape[1])*(r.n+1)).ravel(),
                                         minlength=x.shape[1]*(r.n+1)).reshape(x.shape[1],-1)
                    exact_curves[i] = .5*np.abs(counts/b.rollouts-law["probabilities"]).sum(1)
            with np.load(folder/"diagnostics.npz") as arrays:
                for h in b.horizons:
                    first = arrays[f"T{h}_first_illegal"]
                    events = first[first>0]
                    coverage = con["coverage"][i]
                    fields = marker["horizons"][str(h)]
                    row = dict(**ident,horizon=h,testing_start=i,input_count=coverage["input_count"],
                               coverage_group=coverage["coverage_group"],parity="odd" if i%2 else "even",
                               sampling_seed=marker["seed"],seconds=times[-1],peak_cuda_bytes=marker["peak_cuda_bytes"],
                               paths=marker["count"],transitions_per_s=marker["transitions_per_second"],
                               mean_first_illegal_if_any=float(events.mean()) if len(events) else None,
                               median_first_illegal_if_any=float(np.median(events)) if len(events) else None,
                               **fields)
                    tables["by_start"].append(row)
                    by_horizon[h].append(row)
                prefix = f"T{max(b.horizons)}_"
                curves.append(np.stack([arrays[prefix+k] for k in ("legality_survival","time_tv","mean_trajectory")]
                                       +[exact_curves[i]]))
        avg = np.mean(curves,axis=0)
        for t,(surv,tv,mu,ref_tv) in enumerate(avg.T):
            tables["time_curves"].append(dict(**ident,step=t,survival=surv,time_tv=tv,
                                              mean_state=mu,reference_tv=ref_tv))
        base.update(inference_steps_s=len(times)*max(b.horizons)*b.rollouts/sum(times),
                    median_steps_s=b.rollouts*max(b.horizons)/median(times),
                    inference_peak_MiB=max(peaks)/2**20 if peaks else None,
                    generation_s=sum(times))
        for h,rows in by_horizon.items():
            stats = {k:mean(x[k] for x in rows) for k in (*GEN, *("reference_"+k for k in GEN
                     if k not in ("residual_tv","first_step_tv")))}
            first = [(x["mean_first_illegal_if_any"],b.rollouts-x["first_illegal_censored_count"])
                     for x in rows if x["mean_first_illegal_if_any"] is not None]
            stats["mean_first_illegal_if_any"] = sum(v*n for v,n in first)/sum(n for _,n in first) if first else None
            stats["terminal_tv_start_sd"] = stdev(x["terminal_tv"] for x in rows)
            stats["worst_terminal_tv"] = max(x["terminal_tv"] for x in rows)
            tables["seed_metrics"].append({**base, "horizon":h, **stats, **conditioned(rows)})
    return tables


def build(root,mode):
    from .figures import render
    from .report import publish
    audit = read_json(root/"integrity_audit.json")
    require(audit["complete"] and not audit["errors"],"Successful audit required")
    data = collect(root,mode)
    for name,table in data.items():
        csv_export(root/f"{name}.csv",table,ID if name!="legacy_check" else ["run_id"])
    metrics = list(dict.fromkeys(k for row in data["seed_metrics"] for k in row if k not in ID+["horizon"]))
    groups = ["arm","width","horizon"]
    summary = summarize(data["seed_metrics"],groups,metrics)
    csv_export(root/"summary.csv",summary,groups+["metric"])
    write_json(root/"summary.json",summary)
    for name,keys,fields in (("by_start",groups+["testing_start"],GEN),
                             ("time_curves",["arm","width","step"],("survival","time_tv","reference_tv")),
                             ("learning_curves",["arm","width","step"],("nll","validation_nll"))):
        csv_export(root/f"{name}_summary.csv",summarize(data[name],keys,fields),keys+["metric"])
    charts = render(root,mode,data,summary)
    publish(root,mode,data,summary,charts,audit)
