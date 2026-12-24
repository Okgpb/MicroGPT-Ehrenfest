"""Rebuild the design and verify every archived trajectory with Phase 3 checks."""
import json
import numpy as np

from core.common import read_json, write_json
from core.generation import rollout_dir
from phase3.protocol import BUDGETS, refinements, run_dir
from phase3.verify import check_training, check_conditional, check_rollout, require
from .protocol import current_status, plan, record


def audit(root, runs):
    mode = runs[0].mode
    budget = BUDGETS[mode]
    result = dict(mode=mode, planned_models=len(runs), planned_rollouts=len(runs)*(runs[0].n+1),
                  verified_training=0, verified_conditional=0, verified_rollouts=0,
                  complete_scope=False, errors=[])
    common, references = set(), set()
    try:
        require(read_json(root / "experiment_manifest.json") == record(mode, runs, refinements(root)),
                "Manifest differs")
        require(read_json(root / "experiment_status.json") == current_status(root, runs), "Status differs")
        if mode == "formal":
            require(json.loads(json.dumps(plan(root))) == read_json(root / "refinement_manifest.json"),
                    "Refinement plan differs")
        for run in runs:
            directory = run_dir(root, run)
            training = read_json(directory / "training.json")
            check_training(directory, run, budget, training)
            with np.load(directory / "dataset.npz") as arrays:
                for split in ("train", "validation", "test"):
                    selected = arrays[split + "_alternative"]
                    require(selected.sum() == (len(selected)*run.mixture_tenths + 500)//1000,
                            "Incorrect component size")
                    require(np.all(arrays[split][~selected, 0] == run.fixed_start), "Incorrect center")
            result["verified_training"] += 1
            probe = check_conditional(root, directory, run, budget, training, common)
            result["verified_conditional"] += 1
            for start in range(run.n + 1):
                path = rollout_dir(directory, start) / "metrics.json"
                check_rollout(root, path, run, budget, training, probe, references)
                result["verified_rollouts"] += 1
            print("Verified", run.key, result["verified_rollouts"], flush=True)
        result.update(complete_scope=True, verified_reference_starts=len(references),
                      verified_trajectories=budget.rollouts * result["verified_rollouts"])
    except Exception as error:
        result["errors"].append(repr(error))
        raise
    finally:
        write_json(root / "integrity_audit.json", result)
    return result
