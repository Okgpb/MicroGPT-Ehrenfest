"""Paired-history probe. No training, model sampling or rollouts."""
import argparse
import csv
import io
import json
from hashlib import sha256
from pathlib import Path
import platform
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from core.common import save_npz, write_json
from core.diagnostics import coverage
from core.model import MicroGPT, PositionTokenLookup
from core.random_walk import EhrenfestModel, total_variation
from core.training import ARCHITECTURE
from phase2b.protocol import manifest, build_data, BUDGETS, array_hash

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
HANDOFF = "ec7cbe4e3cd35ecc37dfc236b13a860b6ddae2d0cf23a454bc94ed8ebbf5a3ff"
PREFIX = "trained_models_handoff/"
TOL = 1e-12
GROUP = ["N", "L", "start"]
IDENT = GROUP + ["seed"]
VECTORS = ["q_minus","q_plus","P_x"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def roster():
    return [r for n in (50,100) for length in (100,1000)
            for r in manifest(f"study_n{n}_l{length}")]


def select(archive):
    """Accept only the supplied archive, or the 60 local members locked by index."""
    rows = json.loads((HERE/"task1_index.json").read_text(encoding="utf8"))
    runs = roster()
    require(len(rows)==len(runs)==60 and set(rows)=={r.key for r in runs}, "Invalid model roster")
    selected = {}
    if archive is not None:
        require(sha256(archive.read_bytes()).hexdigest()==HANDOFF, "Handoff SHA-256 mismatch")
        with ZipFile(archive) as z:
            lines=z.read(PREFIX+"checkpoint_index.csv").decode("utf-8-sig").splitlines()
            used=[r for r in csv.DictReader(lines) if r["used_in_task1"]=="yes"]
            require(len(used)==60 and {r["model_id"]:r["sha256"] for r in used}==
                    {k:v["sha256"] for k,v in rows.items()}, "Unexpected selection")
            for k,row in rows.items():
                selected[k]=z.read(PREFIX+row["checkpoint_file"])
    else:
        for k,row in rows.items():
            selected[k]=(HERE/"inputs"/Path(row["checkpoint_file"]).name).read_bytes()
    for run in runs:
        row=rows[run.key]
        b=selected[run.key]
        require(row["checkpoint_file"]==f"checkpoints/task1_used/{run.data_key}.pt"
                and row["used_in_task1"]=="yes" and len(b)==int(row["file_bytes"])
                and sha256(b).hexdigest()==row["sha256"], f"Invalid checkpoint {run.key}")
    return rows,selected


def fingerprint(state):
    h=sha256()
    for name,t in sorted(state.items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def restore(run, row, raw):
    ck=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    require(ck["config"]==run.record() and ck["step"]==1000 and ck["precision"]=="torch.float64"
            and ck["architecture"]==ARCHITECTURE and ck["budget"]["train"]==1000
            and all(t.dtype==torch.float64 and torch.isfinite(t).all() for t in ck["model"].values())
            and sum(t.numel() for t in ck["model"].values())==int(row["parameter_count"]),
            f"Model metadata mismatch {run.key}")
    # The handoff contains final weights and the original data hashes, without training.json.
    net=MicroGPT(run.n,width=16,context=run.context).to(dtype=torch.float64,device="cpu")
    net.load_state_dict(ck["model"],strict=True)
    net.eval().requires_grad_(False)
    digest=fingerprint(ck["model"])
    require(digest==fingerprint(net.state_dict()), "Weights changed on load")
    data=build_data(run,BUDGETS[run.mode])
    hashes={k:array_hash(v) for k,v in data.items()}
    require(hashes==ck["data_hashes"], f"Cannot verify split reconstruction {run.key}")
    tr=data["train"]
    require(tr.shape==(1000,run.length+1) and tr.max()<=run.n and tr.min()>=0
            and np.all(np.abs(np.diff(tr.astype(np.int16)))==1)
            and (run.start=="uniform" or (tr[:,0]==run.start).all()), "Invalid paths")
    counts=np.array([r["input_count"] for r in coverage(tr,run.n)[0]])
    require(np.array_equal(counts,np.bincount(tr[:,:-1].ravel(),minlength=run.n+1))
            and counts.sum()==1000*run.length, "Invalid input counts")
    info=dict(config=ck["config"],architecture=ck["architecture"],precision=ck["precision"],
              step=ck["step"],budget=ck["budget"],optimizer=ck["optimizer_config"],
              split_hashes=hashes,weights_sha256=digest,seeds=run.seeds,
              checkpoint=row["checkpoint_file"],checkpoint_sha256=row["sha256"],
              training_input_counts=counts.tolist())
    return net, counts[1:-1], info


def histories(x):
    return tuple(np.column_stack((x,x+sign,x)) for sign in (-1,1))


def metrics(a,b,p):
    def tv(u,v):
        return np.array([total_variation(i,j) for i,j in zip(u,v,strict=True)])
    d,em,ep=tv(a,b),tv(a,p),tv(b,p)
    e=(em+ep)/2
    m=tv((a+b)/2,p)
    return dict(D=d,E=e,TV_minus=em,TV_plus=ep,TV_average=m,gap=e-m,
                pair_floor=d/2,excess=e-d/2)


@torch.inference_mode()
def probe(net,n):
    x=np.arange(1,n)
    p=EhrenfestModel(n).transition_matrix()[x]
    qs,diffs=[],[]
    lookup=PositionTokenLookup(net)
    for h in histories(x):
        ids=torch.tensor(h,dtype=torch.long)
        # The forward pass is stateless. Every row starts at position zero.
        q=net(ids)[:,-1,:].softmax(-1)
        single=torch.cat([net(row[None],last_only=True)[:,-1].softmax(-1) for row in ids])
        diffs.extend([float((q-single).abs().max()),float((q-lookup(ids).softmax(-1)).abs().max())])
        qs.append(q.numpy())
    a,b=qs
    v=np.stack([a,b,p])
    norm=float(abs(v.sum(-1)-1).max())
    require(v.shape==(3,n-1,n+1) and v.dtype==np.float64 and np.isfinite(v).all()
            and v.min()>=0 and v.max()<=1 and max(norm,*diffs)<=TOL, "Invalid probabilities")
    m=metrics(a,b,p)
    require(m["excess"].min()>=-TOL/2 and m["gap"].min()>=-TOL
            and (m["gap"]-m["pair_floor"]).max()<=TOL, "Invalid TV bound")
    audit=dict(max_sum_error=norm,min_q=float(v[:2].min()),max_q=float(v[:2].max()),
               max_single_delta=max(diffs[::2]),max_lookup_delta=max(diffs[1::2]),
               min_2E_minus_D=float(2*m["excess"].min()),
               triangle_violations=int((m["D"]>2*m["E"]+TOL).sum()))
    return dict(q_minus=a,q_plus=b,P_x=p,**m),audit


def summarize(df):
    stats=[]
    for key,g in df.groupby(IDENT,sort=False):
        rec=dict(zip(IDENT,key))
        for k in ("D","E","TV_average","gap","pair_floor","excess"):
            rec[k+"_mean"]=g[k].mean()
        for k in ("D","E"):
            rec[k+"_max"]=g[k].max()
            rec[k+"_argmax"]=g.loc[g[k].idxmax(),"x"]
            rec["rho_"+k]=g.input_count.rank().corr(g[k].rank())
        rec.update(rho_DE=g.D.rank().corr(g.E.rank()),unseen=int((g.input_count==0).sum()),
                   gap_count=int((g.gap>TOL).sum()))
        stats.append(rec)
    runs=pd.DataFrame(stats)
    runs.to_csv(OUT/"by_seed.csv",index=False)

    def aggregate(frame,keys,values,name):
        group=frame.groupby(keys,sort=False)
        result=group[values].agg(["mean","std"])
        result.columns=[k+("_mean" if s=="mean" else "_sd") for k,s in result.columns]
        result.insert(0,"n_seeds",group.size())
        result.to_csv(OUT/(name+".csv"))
    aggregate(runs,GROUP,[k for k in runs if k not in IDENT and "argmax" not in k],"by_start")
    aggregate(df,GROUP+["x"],["D","E","input_count","TV_average","gap"],"by_state")
    for name,field,table in [("coverage","coverage",df),("parity","parity",df)]:
        v=table.groupby(IDENT+[field],sort=False).agg(states=("x","size"),D=("D","mean"),
                                                     E=("E","mean")).reset_index()
        v.to_csv(OUT/(name+"_by_seed.csv"),index=False)
        aggregate(v,GROUP+[field],["states","D","E"],name)
    # Compare parity at the same position, with no edits to either predicted row.
    even=df[df.parity=="even"].set_index(IDENT).groupby(level=IDENT)[["D","E"]].mean()
    odd=df[df.parity=="odd"].set_index(IDENT).groupby(level=IDENT)[["D","E"]].mean()
    diff=(odd-even).reset_index()
    diff.to_csv(OUT/"odd_minus_even_by_seed.csv",index=False)
    aggregate(diff,GROUP,["D","E"],"odd_minus_even")


def export(models,records,audits):
    OUT.mkdir(exist_ok=True)
    meta=dict(repository="https://github.com/Okgpb/MicroGPT-Ehrenfest",
              shared_commit="9f0d9dce9ec5ce44844ea5c95424e54f7b59e14b",
              handoff_sha256=HANDOFF,selection="used_in_task1=yes",temperature=1,bos=False,
              positions=[0,1,2],masking=False,device="cpu",dtype="float64",
              python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
              pandas=pd.__version__,models=models)
    write_json(OUT/"manifest.json",meta)
    frames=[]
    for n in (50,100):
        subset=[i for i,m in enumerate(models) if m["config"]["n"]==n]
        group=[models[i] for i in subset]
        def col(k):
            return np.array([m["config"][k] for m in group])
        x=np.arange(1,n)
        hm,hp=histories(x)
        arrays={k:np.stack([records[i][k] for i in subset]) for k in records[0]}
        block=dict(N=np.array(n),L=col("length"),start=col("start"),seed=col("seed"),run_id=col("run_id"),
                   x=x,y=np.arange(n+1),h_minus=hm,h_plus=hp,**arrays)
        save_npz(OUT/f"paired_N{n}.npz",**block,models_json=np.array(json.dumps(group)))
        with (OUT/f"paired_N{n}.json").open("w",encoding="utf8") as f:
            json.dump(dict(models=group,**{k:v.tolist() for k,v in block.items()}),
                      f,allow_nan=False,separators=(",",":"))
        df=pd.DataFrame(dict(N=n,**{k:np.repeat(block[k],n-1) for k in ("L","start","seed","run_id")},
                             x=np.tile(x,len(group)),**{k:v.ravel() for k,v in arrays.items() if k not in VECTORS}))
        long=df.loc[df.index.repeat(n+1),IDENT+["x"]].reset_index(drop=True)
        long["y"]=np.tile(block["y"],len(df))
        for k in VECTORS:
            long[k]=arrays[k].ravel()
        long.to_csv(OUT/f"probabilities_N{n}.csv",index=False)
        frames.append(df)
    df=pd.concat(frames,ignore_index=True)
    df["coverage"]=np.select([df.input_count==0,df.input_count<100],["unseen","rare"],"observed")
    df["parity"]=np.where(df.x%2==0,"even","odd")
    df.to_csv(OUT/"pairs.csv",index=False)
    summarize(df)
    write_json(OUT/"validation.json",dict(models=len(models),pairs=len(df),predictions=2*len(df),
               tolerance=TOL,verified_split_hashes=3*len(models),checks=audits))


def main(archive):
    rows,raw=select(archive)
    torch.set_num_threads(1)
    models,records,audits=[],[],[]
    for run in roster():
        net,counts,info=restore(run,rows[run.key],raw[run.key])
        arr,audit=probe(net,run.n)
        require(info["weights_sha256"]==fingerprint(net.state_dict()),"Weights changed")
        models.append(info)
        records.append(dict(**arr,input_count=counts))
        audits.append(dict(run_id=run.key,**audit))
        if len(models)%15==0:
            print(len(models),"verified checkpoints",flush=True)
    require(len({m["weights_sha256"] for m in models})==60,"Duplicate weights")
    export(models,records,audits)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Original trained_models_handoff.zip, or omit for bundled inputs")
    main(parser.parse_args().archive)
