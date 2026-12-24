"""Run or resume one isolated Task 6 sweep."""
import argparse

import torch

from core.common import read_json, write_json, writer_lock
from core.environment import inventory
from phase3.protocol import BUDGETS
from phase3.run_phase3 import run_training, run_rollouts, rollout_order
from .protocol import RESULTS, current_status, plan, save_design


def execute(root, mode, device, stage):
    runs = save_design(root, mode)
    budget = BUDGETS[mode]

    def update():
        state = current_status(root, runs)
        write_json(root / "experiment_status.json", state)
        return state

    update()
    if stage in ("report", "audit"):
        return runs
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    environment = inventory(root, device, torch.float64)
    execution = {"device_type": device.type, "precision": "float64", "tf32": False}
    marker = root / "execution_protocol.json"
    if marker.exists() and read_json(marker) != execution:
        raise ValueError("Use the original device type to resume")
    write_json(marker, execution)
    write_json(root / "hardware.json", environment)
    refinement = root / "refinement_manifest.json"
    try:
        while True:
            for step in ("training", "conditional"):
                if stage in ("all", step):
                    run_training(root, runs, budget, device, environment, lambda: True, step, update)
            if stage not in ("all", "rollout"):
                break
            run_rollouts(root, runs, budget, device, lambda: True, rollout_order, update)
            if stage != "all" or mode != "formal" or read_json(refinement)["state"] != "pending":
                break
            proposal = plan(root)
            write_json(refinement, proposal)
            runs = save_design(root, mode)
            print("Refinement levels", [a["percentage"] for a in proposal["additions"]], flush=True)
            if not proposal["additions"]:
                break
    finally:
        print({k: v for k, v in update().items() if k != "runs"}, flush=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=BUDGETS, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stage", choices=("all", "training", "conditional", "rollout", "audit", "report"), default="all")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    root = RESULTS / args.mode
    torch.set_num_threads(2)
    with writer_lock(root):
        runs = execute(root, args.mode, torch.device(args.device), args.stage)
        if args.stage in ("all", "audit"):
            from .verify import audit
            audit(root, runs)
        if args.stage in ("all", "report") and not args.no_report:
            from .analysis import rebuild
            from .check_outputs import check
            rebuild(root, runs)
            check(root)


if __name__ == "__main__":
    main()
