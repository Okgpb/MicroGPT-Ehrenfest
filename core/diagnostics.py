"""Shared probability and training-state summaries."""

import numpy as np


def finite(value):
    return float(value) if np.isfinite(value) else None


def directions(p, x):
    n = p.shape[-1] - 1
    row = np.arange(len(x))
    up = np.where(x < n, p[row, np.minimum(x + 1, n)], 0)
    down = np.where(x > 0, p[row, np.maximum(x - 1, 0)], 0)
    return up, down


def coverage(paths, n):
    x, y = (part.astype(np.int64).ravel() for part in (paths[:, :-1], paths[:, 1:]))
    size = n + 1
    counts = np.bincount(size * x + y, minlength=size * size).reshape(size, size)
    inputs, targets = counts.sum(1), counts.sum(0)
    tokens = inputs + np.bincount(paths[:, -1], minlength=size)
    p = np.full((size, size), np.nan)
    np.divide(counts, inputs[:, None], out=p, where=inputs[:, None] > 0)
    up, down = directions(counts, np.arange(size))
    groups = np.where(inputs == 0, "unseen", np.where(inputs < 100, "rare", "observed"))
    rows = [
        {"state": state, "input_count": int(inputs[state]), "target_count": int(targets[state]),
         "token_count": int(tokens[state]), "up_count": int(up[state]), "down_count": int(down[state]),
         "occupancy": float(tokens[state] / tokens.sum()), "coverage_group": str(groups[state]),
         "input_observed": bool(inputs[state]), "target_observed": bool(targets[state]),
         "token_observed": bool(tokens[state])}
        for state in range(size)
    ]
    return rows, counts, p
