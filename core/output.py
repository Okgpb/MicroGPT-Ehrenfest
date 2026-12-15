"""Shared generic output helpers; experiment-specific plots live elsewhere."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.common import atomic_file


def save(fig, path, title):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, fontsize=13, weight="semibold")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def csv_export(path, rows, primary):
    fields = list(dict.fromkeys([*primary, *(key for row in rows for key in row)]))
    with atomic_file(path, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
