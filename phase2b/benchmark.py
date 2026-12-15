"""Hardware inventory and bounded benchmarks with Phase 1 numerical checks."""

import ctypes
import os
import platform
import shutil
import subprocess
from time import perf_counter

import matplotlib
import numpy as np
import torch

from phase2b.model import PositionTokenLookup, initialize
from phase2b.protocol import Run, STRATEGIES, write_json
from phase2b.rollout import cuda_sampler, generate, sample_next
from phase2b.training import synchronize, window_loss
from tests.reference_microgpt import MicroGPT


def system_ram():
    if os.name == "nt":
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        *((key, ctypes.c_ulonglong) for key in
                          ("total", "available", "page", "page_free", "virtual", "virtual_free", "extra"))]
        status = Memory()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {"total_bytes": status.total, "available_bytes": status.available}
    elif hasattr(os, "sysconf"):
        page = os.sysconf("SC_PAGE_SIZE")
        return {"total_bytes": os.sysconf("SC_PHYS_PAGES") * page,
                "available_bytes": os.sysconf("SC_AVPHYS_PAGES") * page}
    return {}


def inventory(root, device, dtype):
    gpu = None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(device if device.type == "cuda" else None)
        gpu = {"name": torch.cuda.get_device_name(), "free_bytes": free, "total_bytes": total,
               "capability": list(torch.cuda.get_device_capability())}
    driver = None
    if shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10)
        driver = result.stdout.strip() or None
    processor = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {"platform": platform.platform(), "cpu": processor, "logical_cpus": os.cpu_count(),
            "ram": system_ram(), "disk_free_bytes": shutil.disk_usage(root).free,
            "python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
            "gpu": gpu, "driver": driver, "device": str(device), "precision": str(dtype)}


def peak(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def timed(action, device, repeats):
    action()
    synchronize(device)
    started = perf_counter()
    for _ in range(repeats):
        action()
    synchronize(device)
    return (perf_counter() - started) / repeats


def benchmark(root, device, dtype, environment):
    rng = torch.Generator().manual_seed(42)
    evidence = []
    for n, length in ((50, 10), (50, 100), (50, 1000), (100, 200)):
        for strategy in STRATEGIES:
            run = Run(1 if n == 50 else 2, n, length, n, strategy, 11)
            model = initialize(run, device, dtype)
            ref = MicroGPT(n, context=model.context).to(device=device, dtype=dtype)
            ref.load_state_dict(model.state_dict())
            data = torch.randint(n + 1, (1, length + 1), generator=rng).to(device)
            with torch.inference_mode():
                ids = data[:, :min(model.context, length)]
                reference = ref(ids)
                causal_error = float((model(ids) - reference).abs().max())
                lookup = PositionTokenLookup(model)
                probes = data[:, :model.context + 1].unfold(1, ids.shape[1], 1).squeeze(0)
                rolling_error = float((lookup(probes) - ref(probes, last_only=True)[:, 0]).abs().max())
                tolerance = 1e-10 if dtype == torch.float64 else 3e-5
                if max(causal_error, rolling_error) > tolerance:
                    raise ValueError(f"Inference equivalence failed for {run.key}")
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01, betas=(0.85, 0.99), eps=1e-8)

            def update():
                optimizer.zero_grad(set_to_none=True)
                window_loss(model, data, backward=True)
                optimizer.step()

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train_seconds = timed(update, device, 8)
            train_peak = peak(device)
            lookup = PositionTokenLookup(model)
            generator = torch.Generator(device=device).manual_seed(47)
            batch = 1000 if device.type == "cuda" else 128
            samples = []
            # Approximate the context growth across all 1000 formal transitions.
            ranges = [(1, model.context)] if model.context == 1000 else [
                (1, model.context), (model.context + 1, 1000)]
            for lo, hi in ranges:
                boundaries = np.linspace(lo, hi + 1, num=5 if model.context >= 100 else 2, dtype=int)
                for left, right in zip(boundaries[:-1], boundaries[1:]):
                    if right <= left:
                        continue
                    probe_length = int(min(model.context, (left + right - 1) // 2))
                    batch_ids = torch.randint(n + 1, (batch, probe_length), generator=rng).to(device)
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    seconds = timed(lambda: sample_next(lookup, batch_ids, generator), device, 10)
                    samples.append({"context_tokens": probe_length, "weighted_steps": int(right - left),
                                    "batch": batch, "seconds_per_step": seconds, "peak_cuda_bytes": peak(device)})
            estimate = sum(s["weighted_steps"] * s["seconds_per_step"] * 1000 / batch for s in samples)
            evidence.append({**run.record(), "seconds_per_update": train_seconds,
                             "estimated_seconds_per_full_start": estimate,
                             "train_peak_cuda_bytes": train_peak, "causal_logit_max_abs_error": causal_error,
                             "rolling_logit_max_abs_error": rolling_error, "tolerance": tolerance,
                             "rollout_samples": samples})
            print(f"Benchmark {run.key}: {train_seconds:.4f} s/update; "
                  f"{estimate:.2f} s/full start", flush=True)
    total_seconds = sum(row["estimated_seconds_per_full_start"] * (row["n"] + 1) * 15
                        for row in evidence)
    result = {"environment": environment, "benchmarks": evidence,
              "serial_formal_rollout_estimated_seconds": total_seconds,
              "serial_formal_training_estimated_seconds": sum(row["seconds_per_update"] * 15_000
                                                               for row in evidence),
              "estimator": "Timed categorical step at 1000 rows on GPU or 128 on CPU. "
                           "Excludes held-out scoring, state writes, compression, and figure generation."}
    write_json(root / "benchmark_results.json", result)
    return result


def benchmark_rollout(root, device, dtype, environment):
    """Compare whole-start wall times and require bitwise matching archive contents."""
    results = []
    for n, length in ((50, 10), (50, 100), (50, 1000), (100, 200)):
        for strategy in STRATEGIES:
            run = Run(1 if n == 50 else 2, n, length, n, strategy, 11)
            lookup = PositionTokenLookup(initialize(run, device, dtype))
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            setup_started = perf_counter()
            sampler = cuda_sampler(lookup, 1000, 1000)
            synchronize(device)
            setup_seconds = perf_counter() - setup_started if sampler is not None else None

            def timed_sample(action):
                synchronize(device)
                before = perf_counter()
                paths = action()
                synchronize(device)
                return paths, perf_counter() - before

            generate(lookup, 0, 1000, 10, 419)
            eager, eager_seconds = timed_sample(lambda: generate(lookup, 0, 1000, 1000, 419))
            if sampler:
                graph, graph_seconds = timed_sample(lambda: sampler.generate(0, 1000, 419))
                identical = bool(np.array_equal(eager, graph))
                if not identical:
                    raise ValueError(f"Graph and eager sampling differed at {run.key}")
            else:
                graph_seconds, identical = None, None
            results.append({**run.record(), "eager_seconds": eager_seconds,
                            "graph_seconds": graph_seconds, "graph_setup_seconds": setup_seconds,
                            "bitwise_equal": identical, "peak_cuda_bytes": peak(device)})
            print(f"{run.key}: eager {eager_seconds:.3f}s, graph "
                  f"{f'{graph_seconds:.3f}s' if graph_seconds is not None else 'unavailable'}", flush=True)
    projection = sum(15 * (row["n"] + 1) * (row["graph_seconds"] or row["eager_seconds"])
                     for row in results)
    write_json(root / "rollout_benchmark.json", {
        "environment": environment, "benchmarks": results,
        "serial_generation_estimated_seconds": projection,
        "scope": "Full 1000×1000 generated states per case, including device transfer. "
                 "Excludes training, evaluation, reference simulation, metrics and archive writes.",
    })
