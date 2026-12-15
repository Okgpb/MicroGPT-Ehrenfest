"""Run or resume the staged MicroGPT–Ehrenfest Phase 2 experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import traceback

import torch

from phase2b.benchmark import benchmark, benchmark_rollout, inventory
from phase2b.conditional import evaluate_conditions
from phase2b.model import PositionTokenLookup
from phase2b.protocol import (BUDGETS, PROTOCOL_VERSION, STRATEGIES, datasets,
                             manifest, read_json, run_dir, write_json, writer_lock)
from phase2b.rollout import cuda_sampler, rollout_dir, sample_start, save_evaluation
from phase2b.training import ARCHITECTURE, OPTIMIZER, load_final, train


def write_manifest(root, mode, runs):
    budget = BUDGETS[mode]
    starts_per_run = 5 if mode.startswith("study_n") else runs[0].n + 1
    definition = {
        "version": PROTOCOL_VERSION, "mode": mode, "budget": asdict(budget),
        "unique_configurations": len({run.key.rsplit("_seed", 1)[0] for run in runs}),
        "training_runs": len(runs), "rollout_tasks": len(runs) * starts_per_run,
        "sampled_transitions": len(runs) * starts_per_run * max(budget.horizons) * budget.rollouts,
        "architecture": ARCHITECTURE, "optimizer": OPTIMIZER,
        "sequence_length_definition": "L transitions, L+1 states, L targets",
        "training_positions": "Absolute positions reset to zero at each disjoint training window",
        "evaluation_positions": "Absolute positions renumbered from zero in the rolling suffix",
        "rollout": "Full vocabulary, inverse-CDF categorical, temperature 1, 1000 rows per batch",
        "runs": [{**run.record(), "seeds": run.seeds, "supervised_tokens": run.length * budget.train}
                 for run in runs],
    }
    path = root / "experiment_manifest.json"
    if path.exists():
        if read_json(path) != {**definition, "budget": {**definition["budget"],
                                                       "horizons": list(budget.horizons)}}:
            raise ValueError(f"Manifest has changed in {root}; choose a separate output root")
    else:
        write_json(path, definition)


def current_status(root, runs, active=None):
    records = []
    for run in runs:
        directory = run_dir(root, run)
        markers = {"training": directory / "training.json", "conditional": directory / "conditional.json"}
        expected = ((0, run.n // 4, run.n // 2, 3 * run.n // 4, run.n)
                    if run.mode.startswith("study_n") else range(run.n + 1))
        done = sum((rollout_dir(directory, start) / "metrics.json").is_file()
                   for start in expected)
        status = {}
        for stage in ("training", "conditional", "rollout"):
            error = directory / f"{stage}_error.json"
            complete = done == len(expected) if stage == "rollout" else markers[stage].is_file()
            if active == (run.key, stage):
                status[stage] = "running"
            elif error.exists():
                status[stage] = "failed"
            else:
                status[stage] = "completed" if complete else "pending"
        records.append({**run.record(), **status, "rollout_starts_completed": done,
                        "rollout_starts_planned": len(expected)})
    return {"training_completed": sum(row["training"] == "completed" for row in records),
            "conditional_completed": sum(row["conditional"] == "completed" for row in records),
            "rollout_starts_completed": sum(row["rollout_starts_completed"] for row in records),
            "rollout_starts_planned": sum(row["rollout_starts_planned"] for row in records),
            "training_planned": len(runs), "runs": records}


def validate_execution(root, device, dtype):
    path = root / "precision_protocol.json"
    protocol = {"torch_dtype": str(dtype), "device_type": device.type, "allow_tf32": False}
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Execution protocol differs from existing results; choose a new output root")
    if not path.exists():
        write_json(path, protocol)


def selected(args, run):
    return ((args.experiment is None or args.experiment == run.experiment)
            and (args.seed is None or args.seed == run.seed)
            and (args.length is None or args.length == run.length)
            and (args.n is None or args.n == run.n)
            and (args.start is None or args.start == str(run.start))
            and (args.strategy is None or args.strategy == run.strategy)
            and (args.run_id is None or args.run_id == run.key))


def execute(root, all_runs, runs, args, device, dtype, environment):
    budget = BUDGETS[args.mode]
    began = perf_counter()
    failures = set()
    status_path = root / "experiment_status.json"

    def time_left():
        return args.time_budget is None or perf_counter() - began < args.time_budget

    def task(run, stage, action):
        directory = run_dir(root, run)
        error = directory / f"{stage}_error.json"
        if (run.key, stage) in failures or not time_left():
            return
        if stage != "rollout" and (directory / f"{stage}.json").is_file() and not error.exists():
            return
        write_json(status_path, current_status(root, all_runs, (run.key, stage)))
        print(f"{stage} {run.key}", flush=True)
        try:
            action(directory)
            error.unlink(missing_ok=True)
        except Exception as problem:
            failures.add((run.key, stage))
            write_json(error, {"message": str(problem), "traceback": traceback.format_exc()})
            print(traceback.format_exc(), flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        finally:
            write_json(status_path, current_status(root, all_runs))

    def training(run, directory):
        data, metadata = datasets(root, run, budget)
        train(directory, run, budget, data, metadata, device, dtype, environment)

    def prerequisites(run, directory):
        data, metadata = datasets(root, run, budget)
        result = read_json(directory / "training.json")
        net = load_final(directory, run, metadata, device, dtype)
        return data, result, net

    def conditional(run, directory):
        data, result, net = prerequisites(run, directory)
        evaluate_conditions(root, directory, run, budget, data, net, result)

    def rollouts(run, directory, starts):
        _, result, net = prerequisites(run, directory)
        probe = read_json(directory / "conditional.json")
        lookup = PositionTokenLookup(net)
        sampler = cuda_sampler(lookup, budget.rollouts, max(budget.horizons))
        engine = "cuda_graph_lookup" if sampler is not None else "eager_lookup"
        # Keep at most one outstanding save. CPU metrics and compression can
        # overlap the following generation without staging the whole run in RAM.
        with ThreadPoolExecutor(max_workers=1) as writer:
            pending = None
            for start in starts:
                if not time_left():
                    break
                sample = sample_start(run, budget, start, lookup, sampler)
                if pending is not None:
                    print(f"  testing start {pending.result()['start']} complete", flush=True)
                pending = writer.submit(save_evaluation, root, directory, run, budget, start,
                                        sample, probe, result, engine)
            if pending is not None:
                print(f"  testing start {pending.result()['start']} complete", flush=True)

    if args.stage in ("all", "training"):
        for run in runs:
            task(run, "training", lambda directory: training(run, directory))
    if args.stage in ("all", "evaluation", "conditional", "rollout"):
        for run in runs:
            if (run_dir(root, run) / "training.json").exists():
                task(run, "conditional", lambda directory: conditional(run, directory))
    if args.stage in ("all", "evaluation", "rollout"):
        critical = [run for run in runs if run.start == run.n]
        passes = ((critical, "boundary"), (runs, "key"), (runs, "remaining")) if args.testing_start is None else (
            (runs, tuple(dict.fromkeys(args.testing_start))),)
        for group, subset in passes:
            for run in group:
                directory = run_dir(root, run)
                if not time_left() or not (directory / "conditional.json").exists():
                    continue
                if subset == "boundary":
                    choices = (0,)
                elif subset == "key":
                    choices = (0, run.n // 4, run.n // 2, 3 * run.n // 4, run.n)
                elif subset == "remaining":
                    choices = range(run.n + 1)
                else:
                    choices = subset
                todo = [start for start in choices if 0 <= start <= run.n
                        and not (rollout_dir(directory, start) / "metrics.json").exists()]
                if todo:
                    task(run, "rollout", lambda path: rollouts(run, path, todo))
    report = current_status(root, all_runs)
    write_json(status_path, report)
    print({key: value for key, value in report.items() if key != "runs"}, flush=True)
    return bool(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=BUDGETS, default="formal")
    parser.add_argument("--stage", choices=("all", "manifest", "training", "evaluation", "conditional",
                                             "rollout", "plotting", "benchmark", "benchmark-rollout"), default="all")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--experiment", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--n", type=int)
    parser.add_argument("--length", type=int)
    parser.add_argument("--start")
    parser.add_argument("--strategy", choices=STRATEGIES)
    parser.add_argument("--run-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--testing-start", type=int, nargs="+")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("float64", "float32"), default="float64")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--time-budget", type=float, help="Stop between durable tasks after this many seconds")
    args = parser.parse_args()
    root = (args.out or Path(__file__).with_name("results") / args.mode).resolve()
    all_runs = manifest(args.mode)
    if args.mode.startswith("study_n") and args.testing_start is None:
        n = all_runs[0].n
        args.testing_start = [0, n // 4, n // 2, 3 * n // 4, n]
    runs = [run for run in all_runs if selected(args, run)]
    if not runs:
        parser.error("No configurations match the selectors")
    if args.testing_start and any(not any(0 <= x <= run.n for run in runs) for x in args.testing_start):
        parser.error("A testing start is outside the selected state spaces")
    if args.threads < 1 or (args.time_budget is not None and args.time_budget <= 0):
        parser.error("Thread and time budgets must be positive")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    dtype = getattr(torch, args.precision)
    with writer_lock(root):
        write_manifest(root, args.mode, all_runs)
        write_json(root / "experiment_status.json", current_status(root, all_runs))
        if args.stage == "manifest":
            return
        if args.stage == "plotting":
            from phase2b.reporting import rebuild
            rebuild(root, all_runs)
            return
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        environment = inventory(root, device, dtype)
        validate_execution(root, device, dtype)
        if args.stage == "benchmark":
            benchmark(root, device, dtype, environment)
            return
        if args.stage == "benchmark-rollout":
            benchmark_rollout(root, device, dtype, environment)
            return
        failed = execute(root, all_runs, runs, args, device, dtype, environment)
        if args.stage == "all":
            from phase2b.reporting import rebuild
            rebuild(root, all_runs)
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
