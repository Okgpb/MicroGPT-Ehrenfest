"""Run and resume the width experiment from the repository root."""
import argparse
from statistics import median
import shutil

import torch
from core.common import SEEDS, read_json, write_json, writer_lock
from core.environment import inventory
from phase3.run_phase3 import run_rollouts, run_training
from .protocol import (ARMS, BUDGETS, ROOT, WIDTHS, fixed_record, key_starts, manifest,
                       run_dir, runs, starts, status)


def forecast(root):
    rows = []
    for r in runs("pilot"):
        d = run_dir(root,r)
        t = read_json(d/"training.json")
        c = read_json(d/"conditional.json")
        measures = [read_json(p) for p in (d/"rollouts").glob("start*/metrics.json")]
        seconds = median(m["seconds"] for m in measures)
        batch_bytes = sum(p.stat().st_size for p in (d/"rollouts").rglob("*") if p.is_file())/len(measures)
        fit = t["fit_seconds"] * 1000 / t["updates"]
        rows.append(dict(width=r.width, arm=r.component, time_per_batch=seconds,
                         estimated_fit_s=fit, conditional_s=c["seconds"], batch_bytes=batch_bytes,
                         estimated_model_s=fit+c["seconds"]+51*seconds))
    result = dict(measurements=rows, estimated_hours=3*sum(m["estimated_model_s"] for m in rows)/3600,
                  estimated_GiB=(3*51*sum(m["batch_bytes"] for m in rows) + 24*12e6 + 100e6)/2**30,
                  free_GiB=shutil.disk_usage(root).free/2**30,
                  assumptions="24 updates scaled to 1000, median generation over starts 0/25/50, "
                  "12 MB per model plus 100 MB overhead. Excludes validation milestones, final train "
                  "scoring, startup, audit, reporting and pauses. Compression depends on learned entropy.")
    write_json(root/"forecast.json", result)
    print({k:v for k,v in result.items() if k != "measurements"},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=BUDGETS)
    parser.add_argument("--width", type=int, choices=WIDTHS, nargs="+")
    parser.add_argument("--start", choices=ARMS, nargs="+")
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+")
    parser.add_argument("--stage", choices=("all","training","conditional","key","rollout","audit","report","status"),
                        default="all")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    mode, stage = args.mode, args.stage
    root = ROOT/mode
    chosen = [r for r in runs(mode) if (not args.width or r.width in args.width)
              and (not args.start or r.component in args.start) and (not args.seed or r.seed in args.seed)]
    if not chosen:
        parser.error("No matching configurations")
    if stage == "status":
        print(status(root,mode))
        return
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    b = BUDGETS[mode]
    with writer_lock(root):
        fixed_record(root/"experiment_manifest.json",manifest(mode))
        def update():
            current = status(root,mode)
            write_json(root/"experiment_status.json",current)
            return current
        if stage not in ("audit","report"):
            device = torch.device(args.device)
            if device.type == "cuda" and not torch.cuda.is_available():
                parser.error("CUDA unavailable")
            fixed_record(root/"execution.json",dict(device=args.device,tf32=False,precision="torch.float64"))
            hardware = inventory(root,device,torch.float64)
            if not (root/"hardware.json").exists():
                write_json(root/"hardware.json",hardware)
            update()
            try:
                for step in ("training","conditional"):
                    if stage in ("all",step):
                        run_training(root,chosen,b,device,hardware,lambda: True,step,update)
                if stage in ("all","key"):
                    run_rollouts(root,chosen,b,device,lambda: True,key_starts,update)
                if stage in ("all","rollout"):
                    run_rollouts(root,chosen,b,device,lambda: True,starts,update)
            finally:
                current = update()
                print({k:v for k,v in current.items() if k!="runs"},flush=True)
        else:
            current = status(root,mode)
        if current["completed_models"] != current["planned_models"]:
            if stage in ("audit","report"):
                parser.error("Full audit and reports require the complete mode")
            return
        if stage in ("all","audit"):
            from .verify import verify
            verify(root,mode)
            if mode == "pilot":
                forecast(root)
        if stage in ("all","report") and not args.no_report:
            from .analysis import build
            build(root,mode)


if __name__ == "__main__":
    main()
