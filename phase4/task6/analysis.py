"""Seed-paired analysis and read-only Phase 3A comparison."""
import os
from pathlib import Path

import numpy as np
import torch

from core.common import SEEDS, read_json, write_json
from core.output import csv_export
from core.training import file_hash
from phase3 import protocol as p3
from phase3.parity_analysis import threshold_analysis, ROLLOUT_METRICS
from phase3.reporting import aggregated, collect, matrix_diagnostics
from phase3.verify import require
from .protocol import GRID, current_status


def align(row, fixed):
    row["fixed_start"] = fixed
    same, opposite = ("odd", "even") if fixed % 2 else ("even", "odd")
    if "testing_start" in row:
        row["relative_parity"] = "same" if row["testing_start"] % 2 == fixed % 2 else "opposite"
        return
    for field in ROLLOUT_METRICS:
        for label, source in (("same", same), ("opposite", opposite)):
            row[f"{label}_{field}"] = row[f"{source}_{field}"] if row["all_starts_complete"] else None
    row["opposite_minus_same"] = (row["opposite_terminal_tv"] - row["same_terminal_tv"]
                                  if row["all_starts_complete"] else None)


def inspect_matrices(root, runs, summaries):
    diagnostics, columns, arrays, visits = [], [], {}, {}
    for run in runs:
        directory = p3.run_dir(root, run)
        archive = directory / "conditional_probabilities.npz"
        panel = {**run.record(), "archive": archive.relative_to(root).as_posix()}
        details = {}
        with np.load(archive) as saved:
            counts = saved["training_transition_counts"].sum(1)
            unseen = counts == 0
            center = run.n // 2
            key = (run.percentage, run.seed)
            visits[key] = counts
            arrays[key] = {k: saved[k] for k in ("single", "common_history", "exact")}
            for row in matrix_diagnostics(root, [panel]):
                name = row["probe"]
                matrix = saved[name]
                # Both boundaries have deterministic exact next states.
                details[name + "_left_correct"] = float(matrix[0, 1])
                details[name + "_right_correct"] = float(matrix[-1, -2])
                row["unseen_count"] = int(unseen.sum())
                row["legal_mass_below_half_rows"] = int(((matrix * (saved["exact"] > 0)).sum(1) < .5).sum())
                if unseen.any():
                    q = matrix[unseen].mean(0)
                    row.update(unseen_mode=int(q.argmax()), unseen_mode_mass=float(q.max()),
                               unseen_lower=float(q[center-1]), unseen_upper=float(q[center+1]),
                               unseen_center_neighbors=float(q[center-1] + q[center+1]),
                               unseen_n_minus_one=float(q[-2]),
                               unseen_argmax_on_neighbors=float(np.mean(np.isin(
                                   matrix[unseen].argmax(1), (center-1, center+1)))))
                    columns.extend({**{k: row[k] for k in ("run_id", "seed", "percentage", "probe")},
                                    "next_state": i, "unseen_mean_probability": float(v)}
                                   for i, v in enumerate(q))
                for field in ("unseen_lower", "unseen_upper", "unseen_center_neighbors",
                              "unseen_n_minus_one", "unseen_argmax_on_neighbors"):
                    details[name + "_" + field] = row.get(field)
                diagnostics.append(row)
        for summary in summaries:
            if summary["run_id"] == run.key:
                summary.update(details)
    return diagnostics, columns, arrays, visits


def historical(root, runs):
    candidates = [Path(os.environ["PHASE3_FORMAL"])] if "PHASE3_FORMAL" in os.environ else [
        Path(__file__).resolve().parents[i] / "phase3/results/formal" for i in (2, 3)]
    old = next((d.resolve() for d in candidates if (d / "experiment3a").is_dir()), None)
    if old is None:
        return [], {}, {}, {"available": False}
    previous = read_json(old / "integrity_audit.json")
    require(previous["complete_scope"] and not previous["errors"], "Phase 3 archive audit incomplete")
    source = read_json(old / "experiment_manifest.json")
    design = read_json(root / "experiment_manifest.json")
    for field in ("architecture", "optimizer", "budget", "precision", "temperature"):
        require(source[field] == design[field], f"Phase 3A {field} differs")
    old_runs = [r for r in p3.manifest("formal", p3.refinements(old)) if r.experiment == "3A"]
    old_rows = [r for r in collect(old, old_runs, include_state_rows=False)[3] if r["experiment"] == "3A"]
    require(all(r["all_starts_complete"] for r in old_rows) and len(old_rows) == 2*len(old_runs),
            "Incomplete Phase 3A metrics")
    for row in old_rows:
        align(row, 50)
    lookup = {(r.mixture_tenths, r.seed): r for r in old_runs}
    checks = {}
    for run in runs:
        other = lookup.get((run.mixture_tenths, run.seed))
        if other is None:
            continue
        a, b = p3.run_dir(root, run), p3.run_dir(old, other)
        t, u = (read_json(d / "training.json") for d in (a, b))
        require(t["seeds"] == u["seeds"] and t["updates"] == u["updates"], "Unpaired runs")
        for split in ("train", "validation", "test"):
            require(t["dataset"]["splits"][split]["member_hash"] ==
                    u["dataset"]["splits"][split]["member_hash"], "Mixture ranks differ")
        ca, cb = (read_json(d / "conditional.json") for d in (a, b))
        require(ca["common_dataset"] == cb["common_dataset"], "History panels differ")
        require(cb["checkpoint_sha256"] == u["checkpoint_sha256"] == file_hash(b / "final.pt"),
                "Phase 3A checkpoint mismatch")
        if run.percentage == 100:
            def identical(filename):
                x, y = (torch.load(d / filename, map_location="cpu", weights_only=True)["model"] for d in (a, b))
                return x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
            checks[run.seed] = dict(split_hashes_equal=t["data_hashes"] == u["data_hashes"],
                                    initialization_equal=identical("step_0.pt"), final_equal=identical("final.pt"),
                                    identical_rollout_batches=sum(
                                        read_json(a / f"rollouts/start{s:03}/metrics.json")["paths_sha256"] ==
                                        read_json(b / f"rollouts/start{s:03}/metrics.json")["paths_sha256"]
                                        for s in range(51)))
    diag, columns, arrays, visits = inspect_matrices(old, old_runs, old_rows)
    export(root, "phase3a_matrix_diagnostics", diag)
    export(root, "phase3a_unseen_predictions", columns)
    return old_rows, arrays, visits, dict(available=True, archive=str(old), runs=len(old_runs),
                                         audit_sha256=file_hash(old / "integrity_audit.json"),
                                         uniform_controls=checks)


def export(root, name, rows):
    csv_export(root / (name + ".csv"), rows, ["run_id", "seed", "percentage"])


def rebuild(root, runs):
    from .figures import render
    from .reporting import publish

    mode = runs[0].mode
    state = current_status(root, runs)
    audit = read_json(root / "integrity_audit.json")
    require(audit["complete_scope"] and audit["verified_rollouts"] == state["planned_rollouts"]
            and state["rollouts_completed"] == state["planned_rollouts"], "Full audit required")
    training, conditional, rollout, seeds, matching = collect(root, runs, state)
    for row in seeds + rollout:
        align(row, runs[0].fixed_start)
    diag, columns, arrays, visits = inspect_matrices(root, runs, seeds)
    old, old_arrays, old_visits, source = historical(root, runs) if mode == "formal" else ([], {}, {}, {})
    write_json(root / "comparison_source.json", source)
    tables = {"training_summary": training, "conditional_probability": conditional,
              "generalization_metrics": rollout, "matched_position_diagnostics": matching,
              "percentage_summary": seeds + list(aggregated(seeds)), "matrix_diagnostics": diag,
              "unseen_predictions": columns}
    combined = seeds + old
    tables["parity_summary"] = combined + list(aggregated(combined))
    if old:
        previous = {(r["percentage"], r["seed"], r["horizon"]): r for r in old}
        differences = []
        for row in seeds:
            partner = previous.get((row["percentage"], row["seed"], row["horizon"]))
            if partner is None:
                continue
            delta = {k: row[k] for k in ("run_id", "mode", "seed", "percentage", "component",
                                         "alpha", "alpha_percent", "horizon", "all_starts_complete")}
            delta.update(experiment="25_minus_50", scope="seed", reference_run_id=partner["run_id"])
            for k in ("common_tv", "conditional_first_step_tv", "input_coverage", "absolute_gap",
                      "signed_gap", "opposite_minus_same", "same_terminal_tv", "opposite_terminal_tv",
                      "all_terminal_tv", "wrong_next_parity_mass", "all_wrong_terminal_parity_rate",
                      "all_residual_tv", "single_left_correct", "single_right_correct", "boundary_error",
                      "all_illegal_transition_rate", "illegal_mass", "test_excess_nll"):
                delta[k] = row[k] - partner[k]
            differences.append(delta)
        tables["paired_differences"] = differences + list(aggregated(differences))
    for name, rows in tables.items():
        export(root, name, rows)
    groups = {**GRID, **({"3A": p3.GRIDS["3A"]} if old else {})}
    thresholds = {str(h): threshold_analysis(combined, groups, SEEDS, h) for h in p3.BUDGETS[mode].horizons}
    write_json(root / "threshold_analysis.json", thresholds)
    charts = render(root, runs, seeds, rollout, arrays, visits, old, old_arrays, old_visits)
    publish(root, runs, state, audit, combined, thresholds, charts, source)
