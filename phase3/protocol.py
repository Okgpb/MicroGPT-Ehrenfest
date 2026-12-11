"""Canonical model identities, formal budgets, and resumable manifests."""

from dataclasses import asdict, dataclass
from pathlib import Path

from phase2.protocol import Budget, SEEDS, read_json


RESULTS = Path(__file__).with_name("results")
VERSION = 1
GRIDS = {
    "3A": (0, 1, 2, 5, 10, 20, 30, 40, 50, 60, 75, 90, 100),
    "3B": (0, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98, 99, 100),
}
ALPHAS = tuple(range(5, 96, 5))
BUDGETS = {
    "formal": Budget(1000, 128, 256, 32, 100, 1000, (100, 1000)),
    "pilot": Budget(24, 12, 16, 2, 100, 64, (100, 1000)),
    "smoke": Budget(4, 3, 4, 2, 12, 8, (5, 12)),
}


@dataclass(frozen=True)
class Run:
    experiment: str
    mixture_tenths: int
    alpha_percent: int | None
    seed: int
    mode: str

    @property
    def n(self):
        return 6 if self.mode == "smoke" else 50

    @property
    def length(self):
        return 12 if self.mode == "smoke" else 1000

    @property
    def context(self):
        return self.length

    @property
    def percentage(self):
        return self.mixture_tenths / 10

    @property
    def component(self):
        if not self.mixture_tenths:
            return "fixed"
        return "odd" if self.experiment == "3B" else "uniform"

    @property
    def study_groups(self):
        if self.experiment == "3A" and self.component == "fixed":
            return ("3A", "3B")
        return (self.experiment,)

    @property
    def chain(self):
        return "ehrenfest" if self.alpha_percent is None else f"reflected_a{self.alpha_percent:02d}"

    @property
    def key(self):
        return (f"{self.chain}_{self.component}{self.mixture_tenths:04d}"
                f"_N{self.n}_L{self.length}_C{self.context}_seed{self.seed}")

    @property
    def seeds(self):
        streams = ("initialization", "train", "validation", "test", "shuffle", "sampling")
        return {name: self.seed + 100_000 * index for index, name in enumerate(streams)}

    def record(self):
        return {**asdict(self), "phase3_protocol": VERSION, "n": self.n, "length": self.length,
                "context": self.context, "vocabulary": self.n + 1, "chain": self.chain,
                "percentage": self.percentage, "component": self.component,
                "study_groups": list(self.study_groups), "run_id": self.key}


def run_dir(root, run):
    return root / f"experiment{run.experiment.lower()}" / run.key


def refinements(root):
    path = root / "refinement_manifest.json"
    return read_json(path)["additions"] if path.exists() else []


def manifest(mode, additions=()):
    seeds = SEEDS if mode == "formal" else SEEDS[:1]
    percentages = GRIDS if mode == "formal" else {key: (0, 50, 100) for key in GRIDS}
    alphas = ALPHAS if mode == "formal" else (5, 50, 95)
    if mode == "smoke":
        alphas = (50,)
    designs = [(experiment, percent * 10, None)
               for experiment, levels in percentages.items() for percent in levels
               if experiment == "3A" or percent != 0]
    designs.extend(("4", tenths, alpha) for alpha in alphas for tenths in (0, 1000))
    for row in additions:
        experiment, tenths = row["experiment"], row["mixture_tenths"]
        if (mode != "formal" or experiment not in GRIDS or type(tenths) is not int
                or not 0 < tenths < 1000 or (experiment, tenths, None) in designs
                or not row.get("reasons")):
            raise ValueError(f"Invalid refinement manifest row {row}")
        designs.append((experiment, tenths, None))
    return [Run(experiment, tenths, alpha, seed, mode)
            for experiment, tenths, alpha in designs for seed in seeds]


def manifest_record(mode, runs, additions):
    base = manifest(mode)
    budget = BUDGETS[mode]
    from phase2.training import ARCHITECTURE, OPTIMIZER

    return {"protocol_version": VERSION, "mode": mode, "precision": "float64", "temperature": 1,
            "budget": {**asdict(budget), "horizons": list(budget.horizons)},
            "architecture": ARCHITECTURE, "optimizer": OPTIMIZER,
            "base_configurations": len({(r.experiment, r.mixture_tenths, r.alpha_percent) for r in base}),
            "base_runs": len(base), "planned_runs": len(runs),
            "planned_study_memberships": sum(len(r.study_groups) for r in runs),
            "planned_rollouts": sum(r.n + 1 for r in runs),
            "planned_trajectories": sum(r.n + 1 for r in runs) * budget.rollouts,
            "planned_transitions": sum(r.n + 1 for r in runs) * budget.rollouts * max(budget.horizons),
            "refinement_configurations": len(additions),
            "deduplication": {"shared": "3A and 3B 0% use the same canonical run per seed",
                              "phase2_checkpoint_imports": 0},
            "runs": [run.record() for run in runs]}
