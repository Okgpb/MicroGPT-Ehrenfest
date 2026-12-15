"""Shared budget, deterministic artifact I/O, and file locking."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from time import sleep

import numpy as np


SEEDS = (11, 17, 29)
PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class Budget:
    train: int
    validation: int
    test: int
    histories_per_start: int
    history_length: int
    rollouts: int
    horizons: tuple


def array_hash(array):
    contiguous = np.ascontiguousarray(array)
    digest = sha256(f"{contiguous.dtype.str}:{contiguous.shape}:".encode())
    digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


@contextmanager
def atomic_file(path, mode="wb", **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False, **kwargs)
    pending = Path(handle.name)
    try:
        with handle:
            yield handle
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
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def writer_lock(root):
    root = Path(root)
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
