"""Width plots with seed points, sample deviations and matched controls."""
import numpy as np
from core.output import plt, save
from phase3.figures import COLORS, matrix_panel
from .protocol import BUDGETS, WIDTHS, ARMS, runs, run_dir, starts

PALETTE = (*COLORS,"#834999")


def render(root,mode,data,summary):
    charts = []
    b = BUDGETS[mode]
    horizon = max(b.horizons)
    labels = ("Fixed 6" if mode=="smoke" else "Fixed 50","Uniform")
    meta = {(r["arm"],r["width"],r["horizon"],r["metric"]):r for r in summary}
    by_run = {(r.component,r.width,r.seed):r for r in runs(mode)}
    seeds = sorted({k[2] for k in by_run})

    def store(fig,name,title):
        path = "figures/"+name+".png"
        charts.append(path)
        save(fig,root/path,f"{title}  ·  {mode}")

    def width_panel(name,title,fields,*,parameters=False,delta=False):
        fig,axes = plt.subplots(1,len(fields),figsize=(4.45*len(fields),3.8),squeeze=False,layout="constrained")
        for j,(key,label,h) in enumerate(fields):
            ax = axes[0,j]
            for i,(arm,group) in enumerate(zip(ARMS,labels)):
                rows = [meta[arm,w,h,key] for w in WIDTHS]
                x = np.array([meta[arm,w,h,"parameters"]["mean"] for w in WIDTHS] if parameters else WIDTHS)
                shift = (.035 if i else -.035)*np.diff(x).min()
                ys = [v["delta_mean" if delta else "mean"] for v in rows]
                sd = [v["delta_sample_sd" if delta else "sample_sd"] or 0 for v in rows]
                ax.errorbar(x+shift,ys,yerr=sd,color=COLORS[i],label=group,fmt="o-",ms=4,capsize=3,lw=1.6)
                for seed,marker in zip(seeds,("o","s","^")):
                    ax.scatter(x+shift,[v[("delta_" if delta else "seed_")+str(seed)] for v in rows],
                               s=20,marker=marker,facecolors="none",edgecolors=COLORS[i],alpha=.65)
            if delta:
                ax.axhline(0,color=".4",ls=":",lw=1)
            elif key=="terminal_tv":
                ref = meta["fixed",16,h,"reference_terminal_tv"]["mean"]
                ax.axhline(ref,color=".35",ls="--",lw=1,label="Exact sampler")
            ax.set(xlabel="Parameters" if parameters else "Model width",xticks=x,ylabel=label)
            ax.grid(alpha=.2)
            ax.legend(frameon=key=="terminal_tv" and not delta,framealpha=.96,fontsize=8)
        fig.supxlabel("Open markers show seeds 11 (circle), 17 (square), 29 (triangle). Bars show sample SD."
                      if len(seeds)>1 else "Single seed 11 · benchmark only",fontsize=9)
        store(fig,name,title)

    primary = [("common_tv","State-balanced conditional TV",horizon),
               ("illegal_transition_rate","Illegal transition rate",horizon),
               ("terminal_tv","Terminal TV",horizon)]
    width_panel("primary","Primary outcomes at T="+str(horizon),primary)
    width_panel("paired","Paired difference from d=16 · lower favors the tested width",primary,delta=True)
    width_panel("parameters","Performance by parameter count",primary,parameters=True)
    width_panel("nll","Final NLL in nats per transition",[(k+"_nll",k.capitalize(),horizon)
                                                          for k in ("train","validation","test")])
    width_panel("conditional","Conditional quality",[
        ("single_state_balanced_tv","Single-state TV",horizon),
        ("common_history_visitation_weighted_tv","Visitation-weighted TV",horizon),
        ("common_history_state_balanced_wrong_parity_mass","Wrong next parity mass",horizon)])
    for key,label in (("terminal_tv","Terminal TV"),("wrong_terminal_parity_rate","Wrong terminal parity"),
                      ("illegal_transition_rate","Illegal transition rate"),("fraction_with_illegal","Paths with illegal jumps")):
        width_panel(key,label,[(key,"T="+str(h),h) for h in b.horizons])
    width_panel("efficiency","Measured cost and throughput",[
        ("fit_s","Training fit (s)",horizon),("inference_steps_s","Sampled transitions / s",horizon),
        ("inference_peak_MiB","Peak rollout allocation (MiB)",horizon)] if
        ("fixed",12,horizon,"inference_peak_MiB") in meta else [
        ("fit_s","Training fit (s)",horizon),("inference_steps_s","Sampled transitions / s",horizon)])
    if mode=="formal":
        width_panel("parity","Parity across testing starts",[
            ("even_terminal_tv","Even start TV",horizon),("odd_terminal_tv","Odd start TV",horizon),
            ("matched_gap_terminal_tv","Local odd − even TV",horizon)])
        fig,axs = plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for ax,arm,label in zip(axs,ARMS,labels):
            for w,color in zip(WIDTHS,PALETTE):
                rows = [r for r in data["seed_metrics"] if r["arm"]==arm and r["width"]==w and r["horizon"]==horizon]
                x = [r["fit_s"] for r in rows]
                y = [r["common_tv"] for r in rows]
                ax.scatter(x,y,alpha=.5,color=color)
                ax.errorbar(np.mean(x),np.mean(y),xerr=np.std(x,ddof=1),yerr=np.std(y,ddof=1),
                            fmt="D",color=color,label=f"d={w}",capsize=3)
            ax.set(title=label,xlabel="Fit time (s)",ylabel="Conditional TV")
            ax.grid(alpha=.2)
            ax.legend(frameon=False,fontsize=8)
        store(fig,"cost","Fit time and conditional accuracy")

    for source,name,title,fields in (
        ("learning_curves","loss","Loss vs update",(("nll","Training NLL"),("validation_nll","Validation NLL"))),
        ("time_curves","stability","Free generation",(("survival","Legality survival"),("time_tv","Time-dependent TV")))):
        fig,axes = plt.subplots(2,2,figsize=(12,6.8),layout="constrained")
        for row,(key,ylabel) in enumerate(fields):
            for ax,arm,label in zip(axes[row],ARMS,labels):
                for w,color in zip(WIDTHS,PALETTE):
                    lines = []
                    for seed in seeds:
                        records = [r for r in data[source] if r["run_id"]==by_run[arm,w,seed].key and r.get(key) is not None]
                        x = np.array([r["step"] for r in records])
                        y = np.array([r[key] for r in records])
                        if key=="nll" and len(x)>50:
                            y = np.convolve(y,np.ones(25)/25,"valid")
                            x = x[24:]
                        lines.append(y)
                        ax.plot(x,y,color=color,lw=.55,alpha=.24)
                    mu = np.mean(lines,axis=0)
                    ax.plot(x,mu,label=f"d={w}",color=color,lw=1.6,marker="o" if key=="validation_nll" else None,ms=4)
                    if len(lines)>1:
                        sd = np.std(lines,axis=0,ddof=1)
                        ax.fill_between(x,mu-sd,mu+sd,color=color,alpha=.11)
                if key=="time_tv":
                    ax.plot(x,[r["reference_tv"] for r in records],ls=":",lw=1,color="black",label="Exact sampler")
                ax.set(xlabel="Update" if name=="loss" else "Generated transitions",ylabel=ylabel,title=label)
                ax.legend(fontsize=8,ncol=2,frameon=False)
                ax.grid(alpha=.2)
        fig.supxlabel("Thin traces show seeds. Bands show ±1 sample SD where available." +
                      (" Training uses a trailing 25-update mean." if mode=="formal" and name=="loss" else ""),fontsize=9)
        store(fig,name,title)

    for h in b.horizons:
        fig,axes = plt.subplots(3,2,figsize=(13,7.2),layout="constrained")
        ids = sorted(starts(runs(mode)[0]))
        for row,field in enumerate(("terminal_tv","wrong_terminal_parity_rate","illegal_transition_rate")):
            matrices = []
            for arm in ARMS:
                records = [r for r in data["by_start"] if r["arm"]==arm and r["horizon"]==h]
                matrices.append(np.array([[np.mean([r[field] for r in records if r["width"]==w
                                                   and r["testing_start"]==i]) for i in ids] for w in WIDTHS]))
            for ax,mat,label in zip(axes[row],matrices,labels):
                im = ax.imshow(mat,aspect="auto",interpolation="nearest",origin="lower",vmin=0,
                               vmax=max(1e-8,np.max(matrices)),cmap="viridis")
                ticks = list(range(0,len(ids),5 if len(ids)>10 else 1))
                ax.set(title=label+" · "+field.replace("_"," "),xlabel="Testing start",ylabel="Width",
                       yticks=range(4),yticklabels=WIDTHS,xticks=ticks,xticklabels=[ids[t] for t in ticks])
                fig.colorbar(im,ax=ax,shrink=.8)
        store(fig,f"heatmap_T{h}",f"Testing start × width · seed means · T={h}")
    for r in runs(mode):
        d = run_dir(root,r)
        path = f"figures/matrices/{r.key}.png"
        if not (root/path).exists() or (root/path).stat().st_mtime < (d/"conditional_probabilities.npz").stat().st_mtime:
            with np.load(d/"conditional_probabilities.npz") as arrays:
                matrix_panel(root/path,f"{r.component} · d={r.width} · seed {r.seed} · {mode}",arrays)
        charts.append(path)
    return charts
