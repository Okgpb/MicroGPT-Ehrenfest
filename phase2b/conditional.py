"""Full-vocabulary single-state, held-out, and history-conditioned evaluation."""

from time import perf_counter

import numpy as np
import torch

from core.random_walk import EhrenfestModel
from phase2b.model import PositionTokenLookup
from phase2b.protocol import common_histories, read_json, save_npz, write_json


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
        {"state": x, "input_count": int(inputs[x]), "target_count": int(targets[x]),
         "token_count": int(tokens[x]), "up_count": int(up[x]), "down_count": int(down[x]),
         "occupancy": float(tokens[x] / tokens.sum()), "coverage_group": str(groups[x]),
         "input_observed": bool(inputs[x]), "target_observed": bool(targets[x]),
         "token_observed": bool(tokens[x])}
        for x in range(size)
    ]
    return rows, counts, p


def prob_metrics(p, states, n):
    up, down = directions(p, states)
    illegal = np.maximum(1.0 - up - down, 0.0)
    error_up = np.abs(up - (n - states) / n)
    error_down = np.abs(down - states / n)
    tv = (error_up + error_down + illegal) / 2
    return np.column_stack((up, down, illegal, tv, error_up, error_down))


METRICS = ("up", "down", "illegal_mass", "tv", "up_error", "down_error")


class HistoryStats:
    def __init__(self, n):
        self.n = n
        size = n + 1
        self.histories = np.zeros(size, dtype=np.int64)
        self.sums = np.zeros((size, size))
        self.moments = np.zeros((size, len(METRICS), 2))
        self.probability_squared_norm = np.zeros(size)
        self.nll = 0.0
        self.exact_nll = 0.0

    def add(self, log_probs, current, target, exact):
        p = np.exp(log_probs)
        stats = prob_metrics(p, current, self.n)
        size = self.n + 1
        self.histories += np.bincount(current, minlength=size)
        np.add.at(self.sums, current, p)
        self.probability_squared_norm += np.bincount(current, weights=(p * p).sum(1), minlength=size)
        for index, values in enumerate(stats.T):
            self.moments[:, index, 0] += np.bincount(current, weights=values, minlength=size)
            self.moments[:, index, 1] += np.bincount(current, weights=values ** 2, minlength=size)
        self.nll -= log_probs[np.arange(len(current)), target].sum()
        self.exact_nll -= np.log(exact[current, target]).sum()

    def finish(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            matrix = self.sums / self.histories[:, None]
            means, second = (self.moments / self.histories[:, None, None]).transpose(2, 0, 1)
            sd = np.sqrt(np.maximum(second - means ** 2, 0.0))
            vector_sd = np.sqrt(np.maximum(self.probability_squared_norm / self.histories
                                           - (matrix ** 2).sum(1), 0.0))
        count = self.histories.sum()
        return matrix, self.histories, means, sd, vector_sd, self.nll / count, self.exact_nll / count


@torch.inference_mode()
def teacher_force(net, lookup, paths, exact):
    """Use full causal prefixes, then evaluate shifted contexts in bounded batches."""
    n = net.n
    context = net.context
    stats = HistoryStats(n)
    length = paths.shape[1] - 1
    prefix = min(length, context)
    limit = 8192 if net.wte.weight.device.type == "cuda" else 2048
    batch = max(1, min(128, limit // prefix, 2_000_000 // (prefix * prefix)))
    device = net.wte.weight.device
    for offset in range(0, len(paths), batch):
        chunk = torch.as_tensor(paths[offset:offset + batch], dtype=torch.long, device=device)
        ids, target = chunk[:, :-1], chunk[:, 1:]
        p = net(ids[:, :prefix]).log_softmax(-1).flatten(0, 1).double().cpu().numpy()
        stats.add(p, ids[:, :prefix].flatten().cpu().numpy(),
                  target[:, :prefix].flatten().cpu().numpy(), exact)
        if length <= context:
            continue
        shifted = ids.unfold(1, context, 1)[:, 1:, :]
        for first in range(0, length - context, max(1, limit // len(chunk))):
            last = first + max(1, limit // len(chunk))
            windows = shifted[:, first:last].reshape(-1, context)
            y = target[:, context + first:context + last].flatten()
            log_probs = lookup(windows).log_softmax(-1).double().cpu().numpy()
            stats.add(log_probs, windows[:, -1].cpu().numpy(), y.cpu().numpy(), exact)
    return stats.finish()


def summarize(mean, counts, coverage_rows):
    def average(index, selected, *, weighted=False):
        mask = (counts > 0) & selected
        if not mask.any():
            return None
        return float(np.average(mean[mask, index], weights=counts[mask] if weighted else None))

    size = len(counts)
    visited = np.ones(size, dtype=bool)
    groups = np.asarray([row["coverage_group"] for row in coverage_rows])
    boundary = (np.arange(size) == 0) | (np.arange(size) == size - 1)
    summary = {f"state_balanced_{metric}": average(index, visited)
               for index, metric in enumerate(METRICS)}
    summary.update({f"visitation_weighted_{metric}": average(index, visited, weighted=True)
                    for index, metric in enumerate(METRICS)})
    for name, mask in (("boundary", boundary), *((g, groups == g)
                                                 for g in ("unseen", "rare", "observed"))):
        summary[f"{name}_tv"] = average(3, mask)
        summary[f"{name}_evaluated_states"] = int(np.count_nonzero((counts > 0) & mask))
    return summary


@torch.inference_mode()
def evaluate_conditions(root, directory, run, budget, data, net, training):
    path = directory / "conditional.json"
    if path.exists():
        result = read_json(path)
        if result["checkpoint_sha256"] != training["checkpoint_sha256"]:
            raise ValueError(f"Conditional checkpoint mismatch in {directory}")
        return result
    started = perf_counter()
    exact = EhrenfestModel(run.n).transition_matrix()
    rows, counts_matrix, empirical = coverage(data["train"], run.n)
    common, common_metadata = common_histories(root, run.n, budget)
    lookup = PositionTokenLookup(net)
    states = np.arange(run.n + 1)
    ids = torch.arange(run.n + 1, device=net.wte.weight.device)[:, None]
    single = lookup(ids).softmax(-1).double().cpu().numpy()
    single_mean = prob_metrics(single, states, run.n)
    empirical_mean = prob_metrics(empirical, states, run.n)
    splits = (("single", (single, np.ones_like(states), single_mean, None, None, None, None)),
              ("empirical", (empirical, counts_matrix.sum(1), empirical_mean, None, None, None, None)),
              *((name, teacher_force(net, lookup, paths, exact)) for name, paths in
                (("common_history", common), ("validation", data["validation"]), ("test", data["test"]))))
    matrices = {"exact": exact, "training_transition_counts": counts_matrix}
    result = {"checkpoint_sha256": training["checkpoint_sha256"], "coverage": rows,
              "coverage_summary": {f"{kind}_coverage": float(np.mean([row[f"{kind}_observed"]
                                                                       for row in rows]))
                                   for kind in ("input", "target", "token")},
              "training_exact_nll": float(-np.log(exact[data["train"][:, :-1],
                                                      data["train"][:, 1:]]).mean()),
              "training_supervised_tokens": int(counts_matrix.sum()),
              "common_dataset": common_metadata, "probes": {}}
    for name, (matrix, counts, mean, sd, vector_sd, nll, exact_nll) in splits:
        matrices[name] = matrix
        mean_law_tv = 0.5 * np.abs(matrix - exact).sum(1)
        summary = summarize(mean, counts, rows)
        if nll is not None:
            summary.update(nll=float(nll), exact_nll=float(exact_nll))
        if name in {"single", "common_history"}:
            eligible = (counts > 0) & (counts_matrix.sum(1) > 0)
            summary["model_minus_empirical_observed_tv"] = (
                float(np.mean(mean[eligible, 3] - empirical_mean[eligible, 3])) if eligible.any() else None)
        state_rows = []
        for x in states:
            row = {"state": int(x), "count": int(counts[x]), "tv_of_mean_law": finite(mean_law_tv[x]),
                   **{key: finite(value) for key, value in zip(METRICS, mean[x])}}
            if sd is not None:
                row.update({f"{key}_history_sd": finite(value) for key, value in zip(METRICS, sd[x])})
                row["full_distribution_history_sd_l2"] = finite(vector_sd[x])
            state_rows.append(row)
        result["probes"][name] = {"summary": summary, "states": state_rows}
    save_npz(directory / "conditional_probabilities.npz", **matrices)
    result["seconds"] = perf_counter() - started
    write_json(path, result)
    return result
