"""Vector and raster figures using only the frozen Task 2 exports."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"figures"
DATA=HERE/"results"
INK="#153143"
MUTED="#536c7a"
COL=["#2962ab","#af3971","#d77c10","#6952ac","#008375"]
STYLE={11:"solid",17:(0,(5,2)),29:(0,(1.1,1.6))}
CELLS=[(50,100),(50,1000),(100,100),(100,1000)]
NAMES={"D":"History sensitivity","E":"Prediction error"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
 "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#bcccd4",
 "text.color":INK,"axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":MUTED,
 "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":10,
 "axes.axisbelow":True,"grid.color":"#dde6ea","grid.linewidth":.68,"ytick.major.pad":5,
 "xtick.major.size":3,"ytick.major.size":0,"legend.frameon":False,"pdf.fonttype":42})


def starts(n):
    return ["0",str(2*n//5),str(4*n//5),str(n),"uniform"]


def family(n,s):
    return "Uniform" if s=="uniform" else ("Fixed boundary" if s in ("0",str(n)) else "Fixed interior")


def finish(fig,name,book=None):
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"{name}.{ext}",dpi=190,bbox_inches="tight",pad_inches=.22)
    if book:
        book.savefig(fig,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


def legend(fig,n=None):
    labels=["0","0.4N","0.8N","N","Uniform"] if n is None else starts(n)[:-1]+["Uniform"]
    handles=[Line2D([],[],color=c,lw=2.6,label=("Start "+a if a!="Uniform" else a)) for a,c in zip(labels,COL)]
    handles.extend(Line2D([],[],color=INK,lw=1.7,ls=s,label=f"Seed {k}") for k,s in STYLE.items())
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.51,-.012),
               ncol=8,columnspacing=1.25,handlelength=2.3,fontsize=9.5)


def draw(ax,g,k,n,top,wide=False):
    for i,start in enumerate(starts(n)):
        for seed,style in STYLE.items():
            v=g[(g.start==start)&(g.seed==seed)]
            ax.plot(v.x,v[k],color=COL[i],ls=style,lw=1.23 if wide else .88,alpha=.92)
    ax.set_xticks([1,n//5,2*n//5,3*n//5,4*n//5,n-1])
    ax.set(xlim=(.65,n-.65),ylim=(-.002,top))
    ax.grid(axis="y")
    ax.tick_params(labelsize=9)


def overview(df,keys,name):
    fig,axes=plt.subplots(len(keys),4,figsize=(16,3.45*len(keys)+.85),squeeze=False,sharey="row")
    fig.subplots_adjust(wspace=.135,hspace=.28,bottom=.15 if len(keys)>1 else .24)
    for j,(n,l) in enumerate(CELLS):
        g=df[(df.N==n)&(df.L==l)]
        for i,k in enumerate(keys):
            ax=axes[i,j]
            draw(ax,g,k,n,.625 if k=="D" else 1.04)
            if not i:
                ax.set_title(f"N = {n}     L = {l}",size=12)
            if not j:
                ax.set_ylabel(f"{NAMES[k]}  {k}(x)",weight="bold")
            if i==len(keys)-1:
                ax.set_xlabel("Current state x")
    legend(fig)
    finish(fig,name)


def grid_pages(df):
    with PdfPages(OUT/"two_panel_atlas.pdf") as book:
        for n,l in CELLS:
            fig,axes=plt.subplots(2,1,figsize=(13.2,8.1))
            fig.subplots_adjust(hspace=.35,bottom=.125)
            g=df[(df.N==n)&(df.L==l)]
            for ax,k,label in zip(axes,("D","E"),("A","B")):
                top=np.ceil(g.D.max()*10+.1)/10 if k=="D" else 1.04
                draw(ax,g,k,n,top,True)
                ax.set_title(f"{label}    {NAMES[k]}    {k}(x)",size=13)
                ax.set_ylabel("Total variation")
                ax.text(1,1.055,f"N = {n}    /    L = {l}",ha="right",transform=ax.transAxes,color=MUTED)
            axes[1].set_xlabel("Current state x")
            legend(fig,n)
            finish(fig,f"main_N{n}_L{l}",book)


def summaries(runs):
    fig,axes=plt.subplots(1,4,figsize=(13,8.4),sharey=True)
    ticks,labels=[],[]
    for j,(n,l) in enumerate(CELLS):
        for i,s in enumerate(starts(n)):
            g=runs[(runs.N==n)&(runs.L==l)&(runs.start==s)]
            y=-(6*j+i)
            ticks.append(y)
            labels.append(f"N{n}  ·  L{l}      "+("Uniform" if s=="uniform" else f"Fixed {s}"))
            for ax,k in zip(axes,["D_mean","E_mean","D_max","E_max"]):
                v=g[k].values
                ax.scatter(v,y+np.array([-.13,0,.13]),s=12,color=COL[i],alpha=.5)
                ax.errorbar(v.mean(),y,xerr=v.std(ddof=1),fmt="o",color=COL[i],ms=5,capsize=3)
    for ax,title in zip(axes,["Mean D","Mean E","Maximum D","Maximum E"]):
        ax.set_title(title)
        ax.set_yticks(ticks,labels,fontsize=9)
        ax.grid(axis="x")
        ax.set_xlabel("Total variation")
    fig.subplots_adjust(wspace=.18,left=.23)
    fig.text(.23,.046,"Large dots and bars show the mean ± sample SD across seeds. Small dots show the individual checkpoints.",color=MUTED)
    finish(fig,"start_summary")


def diagnostics(df,runs):
    groups=["Fixed boundary","Fixed interior","Uniform"]
    colors=[COL[0],COL[1],COL[-1]]
    for f in (df,runs):
        f["family"]=[family(n,s) for n,s in zip(f.N,f.start)]
    fig,axs=plt.subplots(2,3,figsize=(13.4,7),sharey="row")
    fig.subplots_adjust(wspace=.13,hspace=.36,bottom=.14)
    for j,(label,color) in enumerate(zip(groups,colors)):
        g=df[df.family==label]
        for i,k in enumerate("DE"):
            ax=axs[i,j]
            r=runs.loc[runs.family==label,"rho_"+k]
            ax.scatter(g.input_count+1,g[k],s=12,color=color,alpha=.43,edgecolors="none")
            ax.set_xscale("log")
            ax.set(xticks=[1,11,101,1001,10001,100001],xticklabels=["0","10","100","1k","10k","100k"],
                   xlim=(.6,210000),ylim=(-.013,.63) if i==0 else (-.02,1.04))
            ax.minorticks_off()
            ax.grid()
            ax.set_title(f"{label}     ρ = {r.mean():+.3f}",color=color,size=11.5)
            if not j:
                ax.set_ylabel(NAMES[k]+"  "+k)
    fig.supxlabel("Training input count  ·  log scale after adding one",y=.047,size=11)
    finish(fig,"coverage")

    fig,axs=plt.subplots(1,3,figsize=(14.4,4.8))
    fig.subplots_adjust(wspace=.28,bottom=.2)
    for ax,k,title,ylim in zip(axs,["D","pair_floor","gap"],
                          ["A    History sensitivity","B    Pairwise lower bound","C    Error hidden by averaging"],
                          [.63,.325,.124]):
        for label,color in zip(groups,colors):
            g=df[df.family==label]
            ax.scatter(g.E,g[k],s=13,alpha=.52,color=color,edgecolors="none",label=label)
        ax.set(xlim=(-.02,1.02),ylim=(-.025*ylim,ylim),xlabel="Prediction error E",title=title,
               ylabel={"D":"D","pair_floor":"D / 2","gap":"E − M"}[k])
        ax.grid()
    axs[0].plot([0,.31],[0,.62],"--",color=INK,lw=1)
    axs[1].plot([0,.31],[0,.31],"--",color=INK,lw=1)
    axs[1].text(.02,.255,"D / 2 = E",size=9)
    axs[0].text(.02,.51,"D = 2E",size=9)
    axs[1].legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.19),markerscale=2)
    finish(fig,"sensitivity_error")


def examples(df):
    cases=[("Largest averaging gap",df.gap.idxmax()),("Largest D",df.D.idxmax()),
           ("Smallest D",df.D.idxmin()),("Largest uniform D",df[df.start=="uniform"].D.idxmax()),
           ("Largest uniform E",df[df.start=="uniform"].E.idxmax())]
    fig,axes=plt.subplots(len(cases),1,figsize=(14,12.5))
    fig.subplots_adjust(hspace=.78,bottom=.095)
    for ax,(name,idx) in zip(axes,cases):
        r=df.loc[idx]
        with np.load(DATA/f"paired_N{r.N}.npz") as z:
            i=np.flatnonzero(z["run_id"]==r.run_id).item()
            for j,(key,c) in enumerate(zip(["q_minus","q_plus","P_x"],["#185990","#e07523","#182532"])):
                ax.bar(z["y"]+(j-1)*.302,z[key][i,r.x-1],width=.292,color=c,label=["q−","q+","Exact P"][j])
        ax.grid(axis="y")
        ax.set(ylabel="Probability",ylim=(0,1.04),yticks=[0,.5,1],xlim=(-.7,r.N+.7))
        ax.set_xticks(np.arange(0,r.N+1,r.N//20 if r.N==100 else 2))
        ax.tick_params(labelsize=9)
        ax.set_title(f"{name}     /     N = {r.N}    L = {r.L}    start {r.start}    seed {r.seed}    x = {r.x}",size=11.5)
        ax.text(1,1.11,f"D = {r.D:.6f}     E = {r.E:.6f}",transform=ax.transAxes,ha="right",color=MUTED)
    axes[-1].set_xlabel("Next state y")
    axes[-1].legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.38))
    finish(fig,"distributions")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    df=pd.read_csv(DATA/"pairs.csv",float_precision="round_trip")
    runs=pd.read_csv(DATA/"by_seed.csv")
    for keys,name in [("DE","main"),("D","sensitivity"),("E","error")]:
        overview(df,keys,name)
    grid_pages(df)
    summaries(runs)
    diagnostics(df,runs)
    examples(df)
