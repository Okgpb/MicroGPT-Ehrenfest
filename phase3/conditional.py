"""Full-vocabulary probabilities, alpha errors, and matched positional probes."""

from time import perf_counter

import numpy as np
import torch

from phase2.conditional import coverage, directions, finite
from phase2.model import PositionTokenLookup
from phase2.protocol import read_json, save_npz, write_json
from phase3.mixtures import common_histories
from phase3.random_walks import law


METRICS = ("up", "down", "illegal_mass", "tv", "wrong_parity_mass", "up_error", "down_error",
           "alpha_error", "legal_alpha", "legal_alpha_error", "boundary_error")


def probability_metrics(p, current, exact, alpha):
    """Evaluate the unmodified output law and the supplemental legal-only alpha."""
    current = np.asarray(current, dtype=np.int64)
    n = len(exact) - 1
    truth = exact[current]
    up, down = directions(p, current)
    true_up, true_down = directions(truth, current)
    boundary = (current == 0) | (current == n)
    same_parity = (current[:, None] - np.arange(n + 1)) % 2 == 0
    wrong_parity = np.where(same_parity, p, 0).sum(1)
    illegal = np.where(truth == 0, p, 0).sum(1)
    tv = .5 * np.abs(p - truth).sum(1)
    up_error, down_error = np.abs(up - true_up), np.abs(down - true_down)
    alpha_error = legal_alpha = legal_error = np.full(len(current), np.nan)
    if alpha is not None:
        alpha_error = np.where(boundary, np.nan, up_error)
        legal_alpha = np.full(len(current), np.nan)
        np.divide(up, up + down, out=legal_alpha, where=(~boundary & ((up + down) > 0)))
        legal_error = np.abs(legal_alpha - alpha)
    return np.column_stack((up, down, illegal, tv, wrong_parity, up_error, down_error,
                            alpha_error, legal_alpha, legal_error, np.where(boundary, tv, np.nan)))


def matched_positions(paths, n):
    """Within each state and adjacent even/odd position pair, retain equal counts."""
    current = paths[:, :-1]
    chosen = np.zeros(current.shape, dtype=bool)
    rng = np.random.default_rng(921_511)
    for left in range(0, current.shape[1] - 1, 2):
        for state in range(n + 1):
            indices = [np.flatnonzero(current[:, pos] == state) for pos in (left, left + 1)]
            count = min(map(len, indices))
            if count:
                for pos, rows in zip((left, left + 1), indices):
                    chosen[rng.choice(rows, size=count, replace=False), pos] = True
    return chosen


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan),
                     where=denominator > 0)


class Probe:
    def __init__(self, exact, alpha):
        self.exact, self.alpha = exact, alpha
        size = len(exact)
        self.counts = np.zeros(size, dtype=np.int64)
        self.sums = np.zeros_like(exact)
        self.vector_squares = np.zeros(size)
        self.valid = np.zeros((size, len(METRICS)), dtype=np.int64)
        self.moments = np.zeros((size, len(METRICS), 2))
        self.nll = self.exact_nll = 0.

    def add(self, log_p, current, target):
        size = len(self.exact)
        p = np.exp(log_p)
        values = probability_metrics(p, current, self.exact, self.alpha)
        self.counts += np.bincount(current, minlength=size)
        np.add.at(self.sums, current, p)
        self.vector_squares += np.bincount(current, weights=(p * p).sum(1), minlength=size)
        for column, metric in enumerate(values.T):
            keep = np.isfinite(metric)
            states, val = current[keep], metric[keep]
            self.valid[:, column] += np.bincount(states, minlength=size)
            self.moments[:, column, 0] += np.bincount(states, weights=val, minlength=size)
            self.moments[:, column, 1] += np.bincount(states, weights=val * val, minlength=size)
        self.nll -= log_p[np.arange(len(current)), target].sum()
        self.exact_nll -= np.log(self.exact[current, target]).sum()
        return p, values

    def finish(self):
        matrix = divide(self.sums, self.counts[:, None])
        mean = divide(self.moments[:, :, 0], self.valid)
        sd = np.sqrt(np.maximum(divide(self.moments[:, :, 1], self.valid) - mean ** 2, 0))
        vector = np.sqrt(np.maximum(divide(self.vector_squares, self.counts) - (matrix ** 2).sum(1), 0))
        count = self.counts.sum()
        return matrix, self.counts, mean, sd, vector, float(self.nll / count), float(self.exact_nll / count)


@torch.inference_mode()
def teacher_force(net, paths, exact, alpha, matched=None):
    """Score every prefix of a true trajectory under the common C=L protocol."""
    length = paths.shape[1] - 1
    if length > net.context:
        raise ValueError("The Phase 3 probes require histories that fit inside the context")
    size = len(exact)
    counts = np.zeros((length, size), dtype=np.int64)
    laws = np.zeros((2, size, size))
    pair_laws = np.zeros((length, size, size))
    groups = np.zeros((length, size, 2))
    start_totals = np.zeros((2, 3))
    probe = Probe(exact, alpha)
    device = net.wte.weight.device
    limit = 8192 if device.type == "cuda" else 2048
    batch = max(1, min(128, limit // length, 2_000_000 // length ** 2))
    for first in range(0, len(paths), batch):
        paths_batch = paths[first:first + batch]
        ids, targets = paths_batch[:, :-1], paths_batch[:, 1:]
        tensor = torch.as_tensor(ids, device=device, dtype=torch.long)
        log_p = net(tensor).log_softmax(-1).flatten(0, 1).cpu().numpy()
        p, values = probe.add(log_p, ids.ravel(), targets.ravel())
        start_parity = np.repeat(paths_batch[:, 0] % 2, length)
        for parity in (0, 1):
            mask = start_parity == parity
            start_totals[parity] += [mask.sum(), values[mask, 3].sum(), values[mask, 4].sum()]
        if matched is not None:
            rows, pos = np.nonzero(matched[first:first + batch])
            current = ids[rows, pos]
            idx = rows * length + pos
            np.add.at(counts, (pos, current), 1)
            np.add.at(laws, (pos % 2, current), p[idx])
            np.add.at(pair_laws, (pos, current), p[idx])
            np.add.at(groups, (pos, current), values[idx][:, [3, 4]])
    parity_summary = {}
    for name, (count, tv, wrong) in zip(("even", "odd"), start_totals):
        parity_summary[f"{name}_start_count"] = int(count)
        parity_summary[f"{name}_start_conditional_tv"] = float(tv / count) if count else None
        parity_summary[f"{name}_start_wrong_next_parity_mass"] = float(wrong / count) if count else None
    detail = {}
    if matched is not None:
        count_by_parity = np.stack((counts[::2].sum(0), counts[1::2].sum(0)))
        by_position = divide(pair_laws, counts[:, :, None])
        pair_tv = .5 * np.abs(by_position[:length // 2 * 2:2] - by_position[1::2]).sum(2)
        detail = {"position_counts": counts,
                  "position_tv_and_wrong_parity": divide(groups, counts[:, :, None]),
                  "matched_position_parity_laws": divide(laws, count_by_parity[:, :, None]),
                  "matched_position_parity_counts": count_by_parity,
                  "matched_adjacent_position_tv": pair_tv}
    return probe.finish(), parity_summary, detail


def summarize(matrix, counts, means, coverage_rows, exact, sd=None, vector=None, nll=None, exact_nll=None):
    size = len(exact)
    summary = {}
    for column, name in enumerate(METRICS):
        keep = np.isfinite(means[:, column])
        summary[f"state_balanced_{name}"] = float(means[keep, column].mean()) if keep.any() else None
        summary[f"visitation_weighted_{name}"] = (
            float(np.average(means[keep, column], weights=counts[keep])) if keep.any() else None)
    for label, mask in (("unseen", [not row["input_observed"] for row in coverage_rows]),
                        ("rare", [row["coverage_group"] == "rare" for row in coverage_rows]),
                        ("observed", [row["coverage_group"] == "observed" for row in coverage_rows])):
        values = means[mask, 3]
        summary[f"{label}_tv"] = finite(np.mean(values[np.isfinite(values)])) if np.isfinite(values).any() else None
        summary[f"{label}_evaluated_states"] = int(np.isfinite(values).sum())
    summary["mean_absolute_alpha_error"] = summary["visitation_weighted_alpha_error"]
    if nll is not None:
        summary.update(nll=nll, exact_nll=exact_nll, excess_nll=nll - exact_nll)
    state_rows = []
    for i in range(size):
        row = {"state": i, "count": int(counts[i]),
               "tv_of_mean_law": finite(.5 * np.abs(matrix[i] - exact[i]).sum()),
               **{name: finite(val) for name, val in zip(METRICS, means[i])}}
        if sd is not None:
            row.update({f"{name}_history_sd": finite(val) for name, val in zip(METRICS, sd[i])})
            row["full_distribution_history_sd_l2"] = finite(vector[i])
        state_rows.append(row)
    return {"summary": summary, "states": state_rows}


@torch.inference_mode()
def evaluate(root, directory, run, budget, data, net, training):
    marker = directory / "conditional.json"
    if marker.exists():
        saved = read_json(marker)
        if saved["checkpoint_sha256"] != training["checkpoint_sha256"]:
            raise ValueError(f"Conditional checkpoint mismatch in {directory}")
        return saved
    began = perf_counter()
    exact = law(run).transition_matrix()
    alpha = None if run.alpha_percent is None else run.alpha_percent / 100
    rows, transition_counts, empirical = coverage(data["train"], run.n)
    common, metadata = common_histories(root, run, budget)
    ids = torch.arange(run.n + 1, device=net.wte.weight.device)[:, None]
    single = PositionTokenLookup(net)(ids).softmax(-1).cpu().numpy()
    state = np.arange(run.n + 1)
    matrices = {"exact": exact, "training_transition_counts": transition_counts}
    probes, parity = {}, {}
    for name, matrix, counts in (("single", single, np.ones_like(state)),
                                 ("empirical", empirical, transition_counts.sum(1))):
        means = probability_metrics(matrix, state, exact, alpha)
        means[counts == 0] = np.nan
        probes[name] = summarize(matrix, counts, means, rows, exact)
        matrices[name] = matrix
    for name, paths in (("common_history", common), ("validation", data["validation"]), ("test", data["test"])):
        matched = matched_positions(paths, run.n) if name == "common_history" else None
        result, by_start, detail = teacher_force(net, paths, exact, alpha, matched)
        matrix, counts, mean, sd, vector, nll, exact_nll = result
        probes[name] = summarize(matrix, counts, mean, rows, exact, sd, vector, nll, exact_nll)
        parity[name] = by_start
        matrices[name] = matrix
        matrices.update(detail)
    for name in ("single", "common_history"):
        diff = matrices[name] - exact
        matrices[f"{name}_difference"] = diff
        matrices[f"{name}_absolute_error"] = np.abs(diff)
    matched_counts = matrices["matched_position_parity_counts"]
    state_tv = .5 * np.abs(np.diff(matrices["matched_position_parity_laws"], axis=0)[0]).sum(1)
    parity["matched_position"] = {
        "common_states": state[matched_counts[0] > 0].tolist(),
        "samples_per_position_parity": matched_counts.sum(1).tolist(),
        "state_counts_by_position_parity": matched_counts.tolist(),
        "state_tv_between_mean_laws": [finite(value) for value in state_tv],
        "mean_adjacent_pair_tv": finite(np.nanmean(matrices["matched_adjacent_position_tv"]))
        if np.isfinite(matrices["matched_adjacent_position_tv"]).any() else None,
    }
    training_exact = float(-np.log(exact[data["train"][:, :-1], data["train"][:, 1:]]).mean())
    result = {"checkpoint_sha256": training["checkpoint_sha256"], "coverage": rows,
              "input_coverage": sum(row["input_observed"] for row in rows) / len(rows),
              "common_dataset": metadata, "probes": probes, "parity": parity,
              "training_exact_nll": training_exact,
              "training_excess_nll": training["training_window_nll"] - training_exact,
              "seconds": perf_counter() - began}
    save_npz(directory / "conditional_probabilities.npz", **matrices)
    write_json(marker, result)
    return result
