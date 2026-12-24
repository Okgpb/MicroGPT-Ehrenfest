"""Only the fixed component and study identity differ from the Phase 3A design."""
from pathlib import Path

from core.common import SEEDS, read_json, write_json
from phase3 import protocol as p3
from phase3.parity_analysis import propose_refinements, threshold_analysis
from phase3.reporting import seed_summaries
from phase3.run_phase3 import status

RESULTS = Path(__file__).resolve().parent / "results"
GRID = {"6": p3.GRIDS["3A"]}
COMMIT = "5e62c09a66e5bf1741947619dbe21fcc525f3454"


class CenterRun(p3.Run):
    @property
    def fixed_start(self):
        return self.n // 2

    @property
    def key(self):
        return f"center{self.fixed_start}_{super().key}"

    def record(self):
        return {**super().record(), "fixed_start": self.fixed_start}


def manifest(mode, additions=()):
    levels = [10 * p for p in (GRID["6"] if mode == "formal" else (0, 50, 100))]
    for row in additions:
        t = row["mixture_tenths"]
        if (mode != "formal" or row["experiment"] != "6" or type(t) != int or not 0 < t < 1000
                or t in levels or t / 10 != row["percentage"] or not row["reasons"]):
            raise ValueError(f"Invalid refinement {row}")
        levels.append(t)
    return [CenterRun("6", t, None, seed, mode) for t in levels
            for seed in (SEEDS if mode == "formal" else SEEDS[:1])]


def record(mode, runs, additions):
    result = p3.manifest_record(mode, runs, additions)
    base = manifest(mode)
    result.update(base_configurations=len({r.percentage for r in base}), base_runs=len(base),
                  fixed_start=base[0].fixed_start, source_commit=COMMIT,
                  deduplication={"imported_checkpoints": 0})
    return result


def current_status(root, runs):
    result = status(root, runs)
    base = manifest(runs[0].mode)
    for field in ("trained", "complete"):
        result["base_configurations_" + field] = sum(
            all(result["runs"][r.key]["trained"] and (field == "trained" or
                (result["runs"][r.key]["conditional"] and
                 result["runs"][r.key]["starts"] == list(range(r.n + 1))))
                for r in base if r.percentage == p) for p in {r.percentage for r in base})
    result["refinement_configurations"] = result["planned_configurations"] - len({r.percentage for r in base})
    result["trajectories_completed"] = result["rollouts_completed"] * p3.BUDGETS[runs[0].mode].rollouts
    return result


def plan(root):
    base = manifest("formal")
    analysis = threshold_analysis(seed_summaries(root, base), GRID, SEEDS, 1000)
    if not analysis["6"]["coarse_complete"]:
        raise ValueError("Incomplete base grid")
    additions = propose_refinements(analysis, {("6", r.mixture_tenths) for r in base})
    return {"state": "planned from complete coarse sweeps", "coarse_analysis": analysis,
            "additions": additions}


def save_design(root, mode):
    path = root / "refinement_manifest.json"
    if not path.exists():
        write_json(path, {"state": "pending" if mode == "formal" else "not applicable", "additions": []})
    additions = p3.refinements(root)
    runs = manifest(mode, additions)
    target = root / "experiment_manifest.json"
    design = record(mode, runs, additions)
    if target.exists() and read_json(target) not in (design, record(mode, manifest(mode), [])):
        raise ValueError("Incompatible run or budget in output directory")
    write_json(target, design)
    return runs
