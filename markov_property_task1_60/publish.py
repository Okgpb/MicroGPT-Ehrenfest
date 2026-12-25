"""Render the English report, offline explorer, tables and audit."""
from pathlib import Path
from base64 import b64encode
import json
import re
import numpy as np
import pandas as pd
from markdown_it import MarkdownIt

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"


def read(path):
    return (HERE/path).read_text(encoding="utf8")


def write(path,s):
    (HERE/path).write_text(s,encoding="utf8")


def embed(source):
    def image(match):
        data=b64encode((HERE/match[1]).read_bytes()).decode()
        return 'src="data:image/png;base64,'+data+'"'
    return re.sub(r'src="(figures/\w+\.png)"', image, source)


def comparisons():
    """Descriptive tables, each derived from the same stored probes."""
    runs=pd.read_csv(OUT/"by_seed.csv",float_precision="round_trip",dtype={"start":str})
    is_uniform=runs.start=="uniform"
    keys=["N","L","seed"]
    fixed=runs[~is_uniform][keys+["start","D_mean","E_mean"]]
    control=runs[is_uniform][keys+["D_mean","E_mean"]]
    pairs=fixed.merge(control,how="left",on=keys,suffixes=("_fixed","_uniform"),validate="many_to_one")
    for k in "DE":
        pairs[k+"_fixed_minus_uniform"]=pairs[k+"_mean_fixed"]-pairs[k+"_mean_uniform"]
    if len(pairs)!=48 or (pairs.D_fixed_minus_uniform>0).sum()!=47 or (pairs.E_fixed_minus_uniform>0).sum()!=48:
        raise ValueError("Review manuscript contrasts before publishing")
    pairs.to_csv(OUT/"matched_comparisons.csv",index=False)
    family=np.select([is_uniform,(runs.start=="0")|(runs.start==runs.N.astype(str))],
                     ["uniform","boundary"],"interior")
    cols=["D_mean","E_mean","TV_average_mean","gap_mean","pair_floor_mean","excess_mean",
          "rho_D","rho_E","rho_DE"]
    for column,labels in (("family",family),("law",np.where(is_uniform,"uniform","fixed"))):
        grp=runs.groupby(pd.Series(labels,name=column))
        summary=grp[cols].mean()
        summary.insert(0,"checkpoints",grp.size())
        summary.to_csv(OUT/("by_"+column+".csv"))


def build_report(starts):
    lines=[]
    for _,r in starts.iterrows():
        cells=[r.N,r.L,r.start]
        for k in ["D_mean","E_mean","D_max","E_max"]:
            d=7 if k=="E_max" else 5
            cells.append(f"{r[k+'_mean']:.{d}f} ± {r[k+'_sd']:.{d}f}")
        lines.append("| "+" | ".join(map(str,cells))+" |")
    table=[]
    for (n,l),g in starts.groupby(["N","L"]):
        vals=[g.loc[(g.start=="uniform")==u,k+"_mean_mean"].mean() for k in "DE" for u in (False,True)]
        table.append(f"| {n} | {l} | "+" | ".join(f"{v:.6f}" for v in vals)+" |")
    md=read("manuscript.md").replace("__STARTS__","\n".join(lines)).replace("__COMPARISONS__","\n".join(table))
    write("report.md",md)
    body=MarkdownIt("commonmark").enable("table").render(md)
    header="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Does earlier history matter to MicroGPT?</title>
<style>
body{font:18px/1.62 Georgia,serif;color:#183246;margin:auto;max-width:960px;padding:32px 5%}
h1{font-size:2.45em;line-height:1.13;letter-spacing:-1px;margin:24px 0 0}
h2,h3,table,em,a{font-family:"Segoe UI",sans-serif}h2{color:#006f62;border-top:1px solid #d5dfe5;margin-top:1.6em;padding-top:.7em}
h3{line-height:1.35}a{color:#006d63}li{margin:.45em 0}img{width:100%}
em{font-size:.84em;color:#526677;display:block;font-style:normal}
table{border-collapse:collapse;width:100%;font-size:.83em;font-variant-numeric:tabular-nums}
th{background:#edf4f4}td,th{padding:.5em;text-align:left;border-bottom:1px solid #d5dfe5}
h1,h2,h3{break-after:avoid}tr,table,img{break-inside:avoid}
@media(max-width:750px){table{display:block;overflow:auto;white-space:nowrap}body{font-size:16px}}
@media print{body{font-size:10pt;padding:0}a{color:inherit}img{max-height:68vh;object-fit:contain}}
body{max-width:1060px}table{font-size:.8em}th,td{padding:.5em .35em}
@media(max-width:1000px){table{display:block;overflow-x:auto;white-space:nowrap}}
</style><body>"""
    write("report.html",embed(header+body+"</body></html>"))


def dashboard(starts):
    data={}
    for n in (50,100):
        with np.load(OUT/f"paired_N{n}.npz",allow_pickle=False) as z:
            arrays={k:z[k] for k in ("L","start","seed","q_minus","q_plus","P_x","D","E",
                                      "TV_average","TV_minus","TV_plus","gap","input_count")}
            data[n]=[{k:v[i].tolist() for k,v in arrays.items()} for i in range(30)]
    html=read("dashboard.template.html").replace("__PAIRS__",json.dumps(data,allow_nan=False,separators=(",",":")))
    html=html.replace("__SUMMARY__",json.dumps(starts.to_dict("records"),allow_nan=False))
    write("dashboard.html",embed(html))


def audit():
    checks=json.loads(read("results/validation.json"))["checks"]
    tests=read("results/tests.txt")
    if not tests.strip().endswith("OK"):
        raise ValueError("Run the numerical tests first")
    table=["# Task 2 · Verification", "",
           "60 distinct frozen models, 180 matched split hashes, 4,440 paired histories and 8,880 predictions.",
           "The absolute tolerance is 1e−12. Single and lookup columns give the largest absolute probability "
           "discrepancy against the batched causal forward pass. Sum error includes the reference row.",
           "", "| Checkpoint | Sum error | Minimum q | Single | Lookup | Min 2E − D | Violations |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for r in checks:
        table.append(f"| {r['run_id']} | {r['max_sum_error']:.3e} | {r['min_q']:.3e} | "
                     f"{r['max_single_delta']:.3e} | {r['max_lookup_delta']:.3e} | "
                     f"{r['min_2E_minus_D']:.8f} | {r['triangle_violations']} |")
    table.extend(["","## Tests","","~~~text",tests.strip(),"~~~",""])
    write("results/validation.md","\n".join(table))


if __name__=="__main__":
    starts=pd.read_csv(OUT/"by_start.csv",float_precision="round_trip",dtype={"start":str})
    starts["order"]=starts.start.map(lambda s:float("inf") if s=="uniform" else int(s))
    starts=starts.sort_values(["N","L","order"]).drop(columns="order")
    comparisons()
    audit()
    build_report(starts)
    dashboard(starts)
    for name in ("dashboard.html","report.html"):
        text=read(name)
        for href in re.findall('href="([^"]+)"',text):
            if not (HERE/href).is_file():
                raise FileNotFoundError(href)
        print(name,len(text))
