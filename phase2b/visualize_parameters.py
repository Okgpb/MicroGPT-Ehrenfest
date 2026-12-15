"""Export and plot the trained matrices from one final.pt checkpoint.

Example: python -m phase2b.visualize_parameters --n 50 --length 100 --start 50 --seed 11
This reads the final checkpoint; it does not train or change the model.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from phase2b.protocol import manifest, read_json, run_dir
from phase2b.training import file_hash


NAMES = (
    ("wte.weight", "State embedding E", "state"),
    ("wpe.weight", "Position embedding P", "position"),
    ("wq.weight", "Query matrix W_Q", "output component"),
    ("wk.weight", "Key matrix W_K", "output component"),
    ("wv.weight", "Value matrix W_V", "output component"),
    ("wo.weight", "Attention output W_O", "output component"),
    ("fc1.weight", "MLP first matrix W_1", "hidden component"),
    ("fc2.weight", "MLP second matrix W_2", "output component"),
    ("out.weight", "Next-state output W_out", "next state"),
)


def ticks(size):
    return np.unique(np.linspace(0, size - 1, min(size, 9)).round().astype(int))


def plot_matrix(ax, values, title, row_kind, *, colorbar=True):
    bound = float(np.max(np.abs(values)))
    if bound == 0:
        bound = 1.0
    view = ax.imshow(values, aspect="auto", interpolation="nearest", cmap="RdBu_r",
                     vmin=-bound, vmax=bound, origin="upper")
    ax.set_title(f"{title}  [{values.shape[0]} x {values.shape[1]}]", fontsize=10)
    ax.set_xlabel("input / embedding component")
    ax.set_ylabel(row_kind)
    ax.set_xticks(ticks(values.shape[1]))
    ax.set_yticks(ticks(values.shape[0]))
    if title.startswith(("Query", "Key", "Value")):
        for boundary in (4, 8, 12):
            ax.axhline(boundary - 0.5, color="black", linewidth=0.5)
    if title.startswith("Attention output"):
        for boundary in (4, 8, 12):
            ax.axvline(boundary - 0.5, color="black", linewidth=0.5)
    if colorbar:
        ax.figure.colorbar(view, ax=ax, fraction=0.046, pad=0.025, label="trained weight")


def write_csv(path, values, row_kind):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([row_kind] + [f"component_{i}" for i in range(values.shape[1])])
        for index, row in enumerate(values):
            writer.writerow([index] + [format(float(number), ".10g") for number in row])


def export(run, root, destination=None):
    directory = run_dir(root, run)
    checkpoint = directory / "final.pt"
    record_file = directory / "training.json"
    if not checkpoint.is_file() or not record_file.is_file():
        raise FileNotFoundError(f"Completed training checkpoint missing: {directory}")
    record = read_json(record_file)
    if file_hash(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash does not match training.json")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["config"] != run.record() or saved["step"] != record["updates"]:
        raise ValueError("Checkpoint configuration or update count does not match the selected run")
    weights = saved["model"]
    target = destination or directory / "parameter_visualization"
    target.mkdir(parents=True, exist_ok=True)
    arrays = {}
    descriptions = []
    for key, title, row_kind in NAMES:
        if key not in weights:
            raise KeyError(f"Missing parameter {key}")
        values = weights[key].detach().cpu().numpy()
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError(f"Expected a finite matrix for {key}")
        arrays[key] = values
        stem = key.replace(".weight", "")
        write_csv(target / f"{stem}.csv", values, row_kind)
        figure, ax = plt.subplots(figsize=(8, 5.5))
        plot_matrix(ax, values, title, row_kind)
        figure.tight_layout()
        figure.savefig(target / f"{stem}.png", dpi=180)
        plt.close(figure)
        descriptions.append({"key": key, "title": title, "shape": list(values.shape),
                             "min": float(values.min()), "max": float(values.max()),
                             "mean": float(values.mean()), "std": float(values.std())})
    figure, axes = plt.subplots(3, 3, figsize=(16, 13))
    for ax, (key, title, row_kind) in zip(axes.flat, NAMES):
        plot_matrix(ax, arrays[key], title, row_kind, colorbar=False)
    figure.suptitle(f"Trained parameters | {run.key}\nEach panel uses its own symmetric color scale",
                    fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(target / "overview.png", dpi=170)
    plt.close(figure)
    metadata = {"run_id": run.key, "checkpoint": str(checkpoint),
                "checkpoint_sha256": record["checkpoint_sha256"], "trained_updates": saved["step"],
                "total_parameters": int(sum(a.size for a in arrays.values())),
                "matrix_orientation": "CSV rows are output/state/position indices; columns are input components",
                "head_boundaries": "W_Q/W_K/W_V output rows and W_O input columns split into four groups of four",
                "plots": "Red is positive, blue is negative; each plot has its own symmetric color range",
                "parameters": descriptions}
    (target / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return target, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=(50, 100), required=True)
    parser.add_argument("--length", type=int, choices=(10, 100, 1000), required=True)
    parser.add_argument("--start", required=True, help="Training start: 0, N, 0.8N, 0.4N, or uniform")
    parser.add_argument("--seed", type=int, choices=(11, 17, 29), required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--out", type=Path, help="Output directory; default: within the selected run")
    args = parser.parse_args()
    mode = f"study_n{args.n}_l{args.length}"
    runs = [run for run in manifest(mode) if str(run.start) == args.start and run.seed == args.seed]
    if len(runs) != 1:
        parser.error(f"No run matches start={args.start}; select from N, 0.8N, 0.4N, 0, uniform")
    target, metadata = export(runs[0], args.results / mode, args.out)
    print(f"Saved {len(NAMES)} matrix PNGs, {len(NAMES)} numerical CSVs, and overview.png")
    print(f"Parameters: {metadata['total_parameters']}; checkpoint updates: {metadata['trained_updates']}")
    print(f"Output: {target}")


if __name__ == "__main__":
    main()
