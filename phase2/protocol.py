"""Experiment matrix, reproducible datasets, and durable artifact I/O."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile
from time import sleep

import numpy as np


SEEDS = (11, 17, 29)
STRATEGIES = ("variable_context", "fixed_context")
PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class Run:
    experiment: int
    n: int
    length: int
    start: int | str
    strategy: str
    seed: int
    mode: str = "formal"

    @property
    def context(self):
        return self.length if self.strategy == "variable_context" else 16

    @property
    def key(self):
        return (f"N{self.n}_L{self.length}_start{self.start}_context-"
                f"{self.strategy.split('_')[0]}_C{self.context}_seed{self.seed}")

    @property
    def data_key(self):
        return f"N{self.n}_L{self.length}_start{self.start}_seed{self.seed}"

    @property
    def seeds(self):
        streams = ("initialization", "train", "validation", "test", "shuffle", "sampling")
        return {name: self.seed + 100_000 * index for index, name in enumerate(streams)}

    def record(self):
        return {**asdict(self), "context": self.context, "run_id": self.key}


@dataclass(frozen=True)
class Budget:
    train: int
    validation: int
    test: int
    histories_per_start: int
    history_length: int
    rollouts: int
    horizons: tuple


BUDGETS = {
    "formal": Budget(1000, 128, 256, 32, 100, 1000, (100, 1000)),
    "pilot": Budget(24, 12, 16, 2, 35, 64, (100, 1000)),
    "smoke": Budget(4, 3, 4, 2, 19, 8, (5, 21)),
}


def manifest(mode):
    if mode == "smoke":
        designs = [(0, 6, (10, 19), (6, "uniform"), (11,))]
    elif mode == "pilot":
        designs = [(1, 50, (10, 1000), (50,), (11,)),
                   (2, 100, (200,), (100,), (11,))]
    else:
        designs = [(1, 50, (10, 100, 1000), (50, 40, 30, "uniform", 20), SEEDS),
                   (2, 100, (200,), (100, 80, 60, "uniform", 40), SEEDS)]
    return [Run(e, n, length, start, strategy, seed, mode)
            for e, n, lengths, starts, seeds in designs
            for length in lengths for start in starts
            for strategy in STRATEGIES for seed in seeds]


def run_dir(root, run):
    return root / f"experiment{run.experiment}" / run.key


def sample_paths(n, starts, steps, rng):
    """Vectorize the same aggregate transition used by EhrenfestModel.sample_many."""
    starts = np.asarray(starts)
    if n < 1 or steps < 1 or starts.ndim != 1 or not len(starts):
        raise ValueError("invalid trajectory dimensions")
    if not np.issubdtype(starts.dtype, np.integer) or np.any((starts < 0) | (starts > n)):
        raise ValueError("starting states must be integers in [0, N]")
    paths = np.empty((len(starts), steps + 1), dtype=np.min_scalar_type(n))
    now = starts.astype(np.int64)
    paths[:, 0] = now
    for t in range(1, steps + 1):
        now += np.where(rng.random(len(now)) < (n - now) / n, 1, -1)
        paths[:, t] = now
    return paths


def array_hash(array):
    contiguous = np.ascontiguousarray(array)
    digest = sha256(f"{contiguous.dtype.str}:{contiguous.shape}:".encode())
    digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def build_data(run, budget):
    max_length = 1000 if run.experiment == 1 else run.length
    result = {}
    for split in ("train", "validation", "test"):
        rng = np.random.default_rng(run.seeds[split])
        count = getattr(budget, split)
        starts = (rng.integers(run.n + 1, size=count) if run.start == "uniform"
                  else np.full(count, run.start))
        result[split] = sample_paths(run.n, starts, max_length, rng)[:, :run.length + 1].copy()
    return result


def datasets(root, run, budget):
    directory = root / "datasets" / run.data_key
    data = build_data(run, budget)
    hashes = {name: array_hash(array) for name, array in data.items()}
    metadata = {"seed": run.seed, "seeds": run.seeds, "length": run.length,
                "states_per_trajectory": run.length + 1, "hashes": hashes,
                "counts": {name: len(array) for name, array in data.items()},
                "generator": "PCG64, vectorized time-major draws, independent splits"}
    if not (directory / "metadata.json").exists():
        save_npz(directory / "data.npz", **data)
        write_json(directory / "metadata.json", metadata)
    else:
        with np.load(directory / "data.npz") as saved:
            if any(array_hash(saved[name]) != value for name, value in hashes.items()):
                raise ValueError(f"Dataset verification failed in {directory}")
        if read_json(directory / "metadata.json") != metadata:
            raise ValueError(f"Dataset metadata mismatch in {directory}")
    return data, metadata


def common_histories(root, n, budget):
    path = root / "reference" / f"N{n}" / "common_history.npz"
    starts = np.repeat(np.arange(n + 1), budget.histories_per_start)
    seed = 710_003 + n
    if not path.exists():
        paths = sample_paths(n, starts, budget.history_length, np.random.default_rng(seed))
        save_npz(path, paths=paths)
    with np.load(path) as saved:
        paths = saved["paths"]
    return paths, {"hash": array_hash(paths), "seed": seed, "length": budget.history_length,
                   "paths_per_start": budget.histories_per_start}


@contextmanager
def atomic_file(path, mode="wb", **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False, **kwargs)
    pending = Path(handle.name)
    try:
        with handle:
            yield handle
        # Windows readers can hold a file briefly without sharing delete access.
        for attempt in range(8):
            try:
                os.replace(pending, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 7:
                    raise
                sleep(0.015 * 2 ** attempt)
    finally:
        pending.unlink(missing_ok=True)


def save_npz(path, **arrays):
    with atomic_file(path) as handle:
        np.savez_compressed(handle, **arrays)


def write_json(path, data):
    with atomic_file(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def writer_lock(root):
    """An OS lock releases automatically when a process exits or crashes."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".writer.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
