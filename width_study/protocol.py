"""Single-factor design. The two data arms are the Phase 3A endpoints."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from core.common import SEEDS, read_json, write_json
from core.training import OPTIMIZER, architecture_for
from phase3 import protocol as p3
from phase3.run_phase3 import rollout_order

ROOT = Path(__file__).resolve().parent / "results"
BASE_COMMIT = "5e62c09a66e5bf1741947619dbe21fcc525f3454"
WIDTHS = (12, 16, 20, 24)
ARMS = ("fixed", "uniform")
BUDGETS = {**p3.BUDGETS, "pilot": replace(p3.BUDGETS["formal"], train=24)}
PRIMARY = ("common_tv", "illegal_transition_rate", "terminal_tv")
run_dir = p3.run_dir


@dataclass(frozen=True)
class Run(p3.Run):
    width: int

    def __post_init__(self):
        if (self.width not in WIDTHS or self.mixture_tenths not in (0, 1000)
                or self.experiment != "width" or self.alpha_percent is not None):
            raise ValueError("Invalid width study design")

    @property
    def key(self):
        return f"d{self.width}_{self.component}_N{self.n}_L{self.length}_C{self.context}_seed{self.seed}"

    @property
    def parameters(self):
        return (2*(self.n + 1) + self.context)*self.width + 12*self.width**2

    def record(self):
        return {**super().record(), "architecture": architecture_for(self),
                "parameter_count": self.parameters, "streams": self.seeds}


def runs(mode):
    # Rotate the execution order across paired blocks to limit timing drift.
    models = []
    for i, seed in enumerate(SEEDS if mode == "formal" else SEEDS[:1]):
        for arm in (0, 1000):
            order = WIDTHS if not arm else WIDTHS[::-1]
            for d in order[i:] + order[:i]:
                models.append(Run("width", arm, None, seed, mode, d))
    return models


def starts(r):
    return (0, r.n//2, r.n) if r.mode == "pilot" else rollout_order(r)


def key_starts(r):
    return starts(r)[:5]


def manifest(mode):
    models, b = runs(mode), BUDGETS[mode]
    batches = sum(len(starts(r)) for r in models)
    return dict(mode=mode, base_commit=BASE_COMMIT, protocol=1, widths=list(WIDTHS), baseline=16,
                training_starts=list(ARMS), primary_metrics=list(PRIMARY), primary_horizon=max(b.horizons),
                precision="float64", temperature=1., optimizer=OPTIMIZER, imported_checkpoints=0,
                budget={**asdict(b), "horizons": list(b.horizons)}, tokens_per_model=b.train*models[0].length,
                testing_starts=list(starts(models[0])), key_starts=list(key_starts(models[0])),
                planned_models=len(models), planned_batches=batches, planned_paths=batches*b.rollouts,
                planned_transitions=batches*b.rollouts*max(b.horizons), runs=[r.record() for r in models])


def fixed_record(path, expected):
    if path.exists():
        if read_json(path) != expected:
            raise ValueError(f"Incompatible protocol at {path}")
    else:
        write_json(path, expected)


def status(root, mode):
    result = {}
    for r in runs(mode):
        folder = run_dir(root, r)
        saved = sorted(int(p.parent.name[5:]) for p in folder.glob("rollouts/start*/metrics.json"))
        result[r.key] = dict(trained=(folder/"training.json").exists(),
                             conditional=(folder/"conditional.json").exists(), starts=saved,
                             complete=saved == sorted(starts(r)))
    batches = sum(len(row["starts"]) for row in result.values())
    return dict(mode=mode, planned_models=len(result), planned_batches=manifest(mode)["planned_batches"],
                trained=sum(row["trained"] for row in result.values()),
                conditional=sum(row["conditional"] for row in result.values()),
                completed_models=sum(row["complete"] for row in result.values()),
                batches=batches, paths=batches*BUDGETS[mode].rollouts, runs=result)
