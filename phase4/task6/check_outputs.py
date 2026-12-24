"""Verify final table cardinalities, cross-study pairing and the embedded images."""
import argparse
import csv
from base64 import b64decode
from hashlib import sha256
from html.parser import HTMLParser
from statistics import mean, stdev

import numpy as np
from PIL import Image

from core.common import read_json, write_json
from core.training import file_hash
from phase3.protocol import BUDGETS, refinements
from phase3.verify import require
from .protocol import RESULTS, manifest


class Embedded(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = {}

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "img":
            uri = fields["src"]
            require(uri.startswith("data:image/png;base64,"), "External image")
            data = b64decode(uri.split(",", 1)[1], validate=True)
            self.images[fields["alt"]] = sha256(data).hexdigest()


def check(root):
    mode = root.name
    runs = manifest(mode, refinements(root))
    n, horizons = runs[0].n, BUDGETS[mode].horizons
    audit = read_json(root / "integrity_audit.json")
    require(audit["complete_scope"] and not audit["errors"], "Incomplete audit")
    files = read_json(root / "publication_checksums.json")
    html = Embedded()
    html.feed((root / "index.html").read_text(encoding="utf8"))
    for name, digest in files.items():
        require(file_hash(root / name) == digest, f"Checksum mismatch {name}")
        if name.endswith(".png"):
            with Image.open(root / name) as image:
                image.verify()
            require(html.images.get(name) == digest, f"Missing embedded image {name}")

    def table(name):
        with (root / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)

    expected = {(r.key, i, h) for r in runs for i in range(n+1) for h in horizons}
    for row in table("generalization_metrics"):
        i = int(row["testing_start"])
        expected.remove((row["run_id"], i, int(row["horizon"])))
        require((row["relative_parity"] == "same") == (i % 2 == (n//2) % 2), "Relative parity mismatch")
        np.testing.assert_allclose(float(row["terminal_tv"])-float(row["wrong_terminal_parity_rate"]),
                                   float(row["residual_tv"]), atol=1e-12)
    require(not expected, "Missing test start")
    expected = {(r.key, i, probe) for r in runs for i in range(n+1)
                for probe in ("common_history", "single", "validation", "test", "empirical")}
    for row in table("conditional_probability"):
        expected.remove((row["run_id"], int(row["state"]), row["probe"]))
    require(not expected, "Missing conditional rows")
    rows = list(table("percentage_summary"))
    raw = [r for r in rows if r["scope"] == "seed"]
    require(len(raw) == len(runs)*len(horizons), "Missing seed rows")
    for row in rows:
        if row["scope"] != "seed_aggregate":
            continue
        key = row["metric"]
        values = [float(r[key]) for r in raw if r["horizon"] == row["horizon"]
                  and r["percentage"] == row["percentage"] and r[key]]
        np.testing.assert_allclose(float(row["mean"]), mean(values), atol=1e-12)
        if len(values) > 1:
            np.testing.assert_allclose(float(row["sample_sd"]), stdev(values), atol=1e-12)
    for run in runs:
        require(f"figures/matrices/{run.key}.png" in files, "Missing model panel")
    result = dict(verified_files=len(files), embedded_images=len(html.images), models=len(runs),
                  verified_seed_rows=len(raw), passed=True)
    write_json(root / "output_audit.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=BUDGETS, required=True)
    check(RESULTS / parser.parse_args().mode)
