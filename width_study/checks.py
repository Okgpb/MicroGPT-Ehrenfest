"""Check human-facing deliverables against raw seed rows."""
import csv
from base64 import b64decode
from html.parser import HTMLParser
from statistics import mean, stdev
from math import isclose

from PIL import Image
from core.common import write_json
from core.training import file_hash
from phase3.verify import require
from .protocol import BUDGETS, runs, starts, PRIMARY


class Dashboard(HTMLParser):
    def __init__(self,root):
        super().__init__()
        self.root = root
        self.images = set()

    def handle_starttag(self,tag,attrs):
        if tag=="img":
            fields = dict(attrs)
            src = fields["src"]
            name = fields["alt"]
            require(src.startswith("data:image/png;base64,") and
                    b64decode(src.split(",",1)[1],validate=True)==(self.root/name).read_bytes(),name)
            self.images.add(name)


def check(root,mode):
    def rows(file):
        with (root/file).open(encoding="utf-8-sig",newline="") as f:
            yield from csv.DictReader(f)
    b = BUDGETS[mode]
    expected = {(r.key,s,h) for r in runs(mode) for s in starts(r) for h in b.horizons}
    for row in rows("by_start.csv"):
        expected.remove((row["run_id"],int(row["testing_start"]),int(row["horizon"])))
        require(isclose(float(row["terminal_tv"])-float(row["wrong_terminal_parity_rate"]),
                        float(row["residual_tv"]),abs_tol=1e-12),"Residual mismatch")
    require(not expected,"Incomplete testing starts")
    seeds = {(r["arm"],int(r["width"]),int(r["horizon"]),int(r["seed"])):r for r in rows("seed_metrics.csv")}
    require(len(seeds)==len(runs(mode))*len(b.horizons),"Missing seed records")
    models = {(r.component,r.width,r.seed):r for r in runs(mode)}
    primary = {(r.component,r.width,h,k) for r in runs(mode) for h in b.horizons for k in PRIMARY}
    count = 0
    for row in rows("summary.csv"):
        a,w,h,k = row["arm"],int(row["width"]),int(row["horizon"]),row["metric"]
        primary.discard((a,w,h,k))
        vals,diffs = [],[]
        for seed in sorted({r.seed for r in models.values()}):
            v,ref = (seeds[a,d,h,seed][k] for d in (w,16))
            if v:
                vals.append(float(v))
                if ref:
                    delta = float(v)-float(ref)
                    diffs.append(delta)
                    require(isclose(float(row[f"delta_{seed}"]),delta,abs_tol=1e-12),"Incorrect pair")
        for prefix,x in (("",vals),("delta_",diffs)):
            if x:
                require(isclose(float(row[prefix+"mean"]),mean(x),abs_tol=1e-12),"Incorrect mean")
            if len(x)>1:
                require(isclose(float(row[prefix+"sample_sd"]),stdev(x),abs_tol=1e-12),"Incorrect SD")
        count += 1
    require(not primary,"Missing primary outcomes")
    html = Dashboard(root)
    html.feed((root/"index.html").read_text(encoding="utf8"))
    for name in html.images:
        with Image.open(root/name) as img:
            img.verify()
    for r in models.values():
        require(f"figures/matrices/{r.key}.png" in html.images,"Missing matrix")
    require({p.relative_to(root).as_posix() for p in root.glob("figures/**/*.png")}==html.images,"Missing figures")
    paths = [*root.glob("*.csv"),*root.glob("*.md"),*root.glob("*.html"),
             *root.glob("figures/**/*.png"), *root.glob("experimentwidth/*/conditional_probabilities.npz"),
             root/"integrity_audit.json",root/"experiment_manifest.json",root/"summary.json"]
    result = dict(passed=True,seed_records=len(seeds),summary_rows=count,images=len(html.images))
    print(result)
    write_json(root/"output_audit.json",{**result,"sha256":{p.relative_to(root).as_posix():file_hash(p) for p in paths}})
