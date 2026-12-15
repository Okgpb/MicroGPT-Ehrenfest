"""Run, resume, refine, or report the Phase 3 experiment matrix."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from core.environment import inventory
from core.model import PositionTokenLookup
from core.common import SEEDS, read_json, write_json, writer_lock
from core.generation import cuda_sampler, rollout_dir, sample_start
from core.training import load_final, train
from phase3 import conditional, mixtures, rollout
from phase3.parity_analysis import propose_refinements, threshold_analysis
from phase3.protocol import BUDGETS, GRIDS, RESULTS, manifest, manifest_record, refinements, run_dir


def status(root, runs):
    inventory_rows, configs = {}, defaultdict(list)
    for run in runs:
        directory = run_dir(root, run)
        row = {"trained": (directory / "training.json").is_file(),
               "conditional": (directory / "conditional.json").is_file(),
               "starts": sorted(int(p.parent.name.removeprefix("start"))
                                for p in directory.glob("rollouts/start*/metrics.json"))}
        inventory_rows[run.key] = row
        configs[run.experiment, run.mixture_tenths, run.alpha_percent].append((run, row))
    base = {r.key for r in manifest(runs[0].mode)}
    return {"mode": runs[0].mode, "planned_runs": len(runs), "planned_configurations": len(configs),
            "planned_rollouts": sum(r.n + 1 for r in runs),
            "training_completed": sum(r["trained"] for r in inventory_rows.values()),
            "conditional_completed": sum(r["conditional"] for r in inventory_rows.values()),
            "rollouts_completed": sum(len(r["starts"]) for r in inventory_rows.values()),
            "verified_imported_checkpoints": 0,
            "canonical_shared_baselines_completed": sum(inventory_rows[r.key]["trained"] for r in runs
                                                        if len(r.study_groups) == 2),
            "base_configurations_trained": sum(group[0][0].key in base and all(row["trained"] for _, row in group)
                                               for group in configs.values()),
            "base_configurations_complete": sum(group[0][0].key in base
                                                and all(row["trained"] and row["conditional"]
                                                        and len(row["starts"]) == r.n + 1 for r, row in group)
                                                for group in configs.values()),
            "refinement_configurations": sum(group[0][0].key not in base for group in configs.values()),
            "runs": inventory_rows}


def save_status(root, runs):
    current = status(root, runs)
    write_json(root / "experiment_status.json", current)
    return current


def save_manifest(root, mode, runs, additions):
    marker = root / "experiment_manifest.json"
    current = manifest_record(mode, runs, additions)
    if marker.exists():
        previous = read_json(marker)
        chosen = {r["run_id"]: r for r in current["runs"]}
        if (any(previous.get(k) != current[k] for k in ("mode", "protocol_version", "budget",
                                                       "precision", "architecture", "optimizer"))
                or any(chosen.get(r["run_id"]) != r for r in previous["runs"])):
            raise ValueError(f"Existing output manifest disagrees with the selected protocol in {root}")
    write_json(marker, current)
    if not (root / "refinement_manifest.json").exists():
        write_json(root / "refinement_manifest.json", {"additions": [], "state": "awaiting coarse evidence"})


def run_training(root, runs, budget, device, environment, time_left, stage, update):
    for run in runs:
        if not time_left():
            break
        directory = run_dir(root, run)
        data = metadata = None
        if stage != "conditional" and not (directory / "training.json").exists():
            data, metadata = mixtures.datasets(directory, run, budget)
            print(f"training {run.key}", flush=True)
            train(directory, run, budget, data, metadata, device, torch.float64, environment)
            update()
        if stage == "training" or (directory / "conditional.json").exists():
            continue
        if (directory / "training.json").exists():
            if data is None:
                data, metadata = mixtures.datasets(directory, run, budget)
            model = load_final(directory, run, metadata, device, torch.float64)
            print(f"conditional {run.key}", flush=True)
            conditional.evaluate(root, directory, run, budget, data, model, read_json(directory / "training.json"))
            update()


def run_rollouts(root, runs, budget, device, time_left, choices, update):
    for run in runs:
        if not time_left():
            break
        directory = run_dir(root, run)
        if not (directory / "conditional.json").exists():
            continue
        starts = [s for s in choices(run) if not (rollout_dir(directory, s) / "metrics.json").exists()]
        if not starts:
            continue
        print(f"rollout {run.key} ({len(starts)} queued starts)", flush=True)
        metadata = read_json(directory / "dataset.json")
        model = load_final(directory, run, metadata, device, torch.float64)
        lookup = PositionTokenLookup(model)
        sampler = cuda_sampler(lookup, budget.rollouts, max(budget.horizons))
        engine = "cuda_graph_lookup" if sampler is not None else "eager_lookup"
        training, probe = (read_json(directory / name) for name in ("training.json", "conditional.json"))
        archive = partial(rollout.evaluate, root, directory, run, budget,
                          conditional=probe, training=training, engine=engine)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="archive") as writer:
            pending = None
            for start in starts:
                if not time_left():
                    break
                sample = sample_start(run, budget, start, lookup, sampler)
                if pending is not None:
                    pending.result()
                pending = writer.submit(archive, start, sample)
            if pending is not None:
                pending.result()
        update()


def rollout_order(run):
    first = (0, 1, run.n // 2, run.n - 1, run.n)
    return tuple(dict.fromkeys((*first, *range(run.n + 1))))


def selected(args, run):
    return ((args.experiment is None or args.experiment in run.study_groups)
            and (args.seed is None or run.seed == args.seed)
            and (args.run_id is None or args.run_id == run.key))


def refine(root, runs):
    from phase3.reporting import seed_summaries

    path = root / "refinement_manifest.json"
    previous = read_json(path)
    if previous.get("state") == "planned from complete coarse sweeps":
        return previous["additions"]
    analyses = threshold_analysis(seed_summaries(root, runs), GRIDS, SEEDS, 1000)
    if not all(row["coarse_complete"] for row in analyses.values()):
        write_json(path, {**previous, "coarse_analysis": analyses})
        return previous["additions"]
    existing = {(group, r.mixture_tenths) for r in runs for group in r.study_groups}
    additions = propose_refinements(analyses, existing)
    write_json(path, {"state": "planned from complete coarse sweeps", "additions": additions,
                      "coarse_analysis": analyses})
    return additions


def execute(root, args, runs, device, time_left):
    chosen = [r for r in runs if selected(args, r)]
    if not chosen:
        raise ValueError("No models match the selectors")
    budget = BUDGETS[args.mode]
    stage = args.stage
    environment = inventory(root, device, torch.float64)
    marker = root / "execution_protocol.json"
    execution = {"device_type": device.type, "precision": "float64", "tf32": False}
    if marker.exists() and read_json(marker) != execution:
        raise ValueError("Resume requires the recorded device type and precision")
    write_json(marker, execution)
    write_json(root / "hardware.json", environment)
    if args.testing_start is not None and any(s < 0 or s > chosen[0].n for s in args.testing_start):
        raise ValueError("Testing start outside the vocabulary")
    choices = ((lambda r: tuple(dict.fromkeys(args.testing_start))) if args.testing_start is not None
               else rollout_order)
    def update():
        save_status(root, runs)

    if stage == "all":
        # Train and probe all selected models first. The full percentage sweeps drive refinement.
        run_training(root, chosen, budget, device, environment, time_left, stage, update)
        percentage = [r for r in chosen if r.experiment in GRIDS]
        representatives = [r for r in chosen if (r.experiment in GRIDS and r.percentage in (0, 50, 100))
                           or r.alpha_percent in (5, 50, 95)]
        if args.mode == "formal" and args.testing_start is None:
            run_rollouts(root, representatives, budget, device, time_left, lambda r: rollout_order(r)[:5], update)
            run_rollouts(root, [r for r in representatives if r.experiment in GRIDS],
                         budget, device, time_left, choices, update)
        run_rollouts(root, percentage, budget, device, time_left, choices, update)
        if (args.mode == "formal" and args.testing_start is None
                and args.experiment is None and args.seed is None and args.run_id is None and time_left()):
            additions = refine(root, runs)
            runs = manifest(args.mode, additions)
            save_manifest(root, args.mode, runs, additions)
            base_keys = {r.key for r in manifest(args.mode)}
            new = [r for r in runs if r.key not in base_keys]
            run_training(root, new, budget, device, environment, time_left, stage, update)
            run_rollouts(root, new, budget, device, time_left, choices, update)
        remaining = [r for r in chosen if r.experiment == "4"]
        remaining.sort(key=lambda r: (r.alpha_percent not in (5, 50, 95), r.alpha_percent))
        run_rollouts(root, remaining, budget, device, time_left, choices, update)
    elif stage == "rollout":
        run_rollouts(root, chosen, budget, device, time_left, choices, update)
    else:
        run_training(root, chosen, budget, device, environment, time_left, stage, update)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=BUDGETS, default="formal")
    parser.add_argument("--stage", choices=("all", "manifest", "training", "conditional", "rollout",
                                            "refinement", "report"), default="all")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--experiment", choices=("3A", "3B", "4"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--run-id")
    parser.add_argument("--testing-start", nargs="+", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--time-budget", type=float)
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--snapshot", action="store_true", help="Report on saved markers while a worker is active")
    args = parser.parse_args()
    root = (args.out or RESULTS / args.mode).resolve()
    project = Path(__file__).resolve().parent.parent
    if root == project or (root.is_relative_to(project)
                           and root.relative_to(project).parts[0] in
                           ("phase2", "phase2a", "phase2b", ".phase2-publication", "results_N6", "results_sweep")):
        parser.error("Choose a dedicated Phase 3 output directory")
    if args.threads < 1 or (args.time_budget is not None and args.time_budget <= 0):
        parser.error("Thread count and time budget must be positive")
    if args.stage == "refinement" and args.mode != "formal":
        parser.error("Adaptive refinement requires formal results")
    if args.snapshot:
        if args.stage != "report" or args.no_report:
            parser.error("--snapshot requires --stage report")
        from phase3.reporting import rebuild
        runs = manifest(args.mode, refinements(root))
        rebuild(root, runs, status(root, runs))
        return
    began = perf_counter()
    time_left = lambda: args.time_budget is None or perf_counter() - began < args.time_budget
    with writer_lock(root):
        additions = refinements(root)
        runs = manifest(args.mode, additions)
        save_manifest(root, args.mode, runs, additions)
        try:
            if args.stage == "refinement":
                additions = refine(root, runs)
                save_manifest(root, args.mode, manifest(args.mode, additions), additions)
            elif args.stage not in ("manifest", "report"):
                name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
                if name == "cuda" and not torch.cuda.is_available():
                    parser.error("CUDA unavailable")
                torch.set_num_threads(args.threads)
                torch.set_float32_matmul_precision("highest")
                torch.backends.cudnn.allow_tf32 = False
                execute(root, args, runs, torch.device(name), time_left)
        finally:
            runs = manifest(args.mode, refinements(root))
            current = save_status(root, runs)
            print({k: v for k, v in current.items() if k != "runs"}, flush=True)
        if args.stage in ("all", "report") and not args.no_report:
            from phase3.reporting import rebuild
            rebuild(root, runs, current)


if __name__ == "__main__":
    main()
