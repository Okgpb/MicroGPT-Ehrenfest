"""Lossless autoregressive trajectories, exact references, and per-start metrics."""

from time import perf_counter

import numpy as np
import torch

from ehrenfest import EhrenfestModel
from phase2.model import PositionTokenLookup
from phase2.protocol import array_hash, read_json, save_npz, write_json
from phase2.training import synchronize


@torch.inference_mode()
def sample_next(lookup, ids, rng):
    probability = lookup(ids).softmax(-1)
    uniform = torch.rand((len(ids), 1), device=ids.device, dtype=probability.dtype, generator=rng)
    cdf = probability.cumsum(dim=-1)
    return (uniform >= cdf).sum(1).clamp_max(probability.shape[1] - 1)


@torch.inference_mode()
def generate(lookup, start, count, steps, seed, *, batch_size=1000):
    model = lookup.model
    device = model.wte.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    dtype = np.min_scalar_type(model.n)
    result = np.empty((count, steps + 1), dtype=dtype)
    for first in range(0, count, batch_size):
        batch = min(count - first, batch_size)
        paths = torch.empty((batch, steps + 1), device=device, dtype=torch.long)
        paths[:, 0] = start
        for t in range(1, steps + 1):
            ids = paths[:, max(0, t - model.context):t]
            paths[:, t] = sample_next(lookup, ids, rng)
        result[first:first + batch] = paths.cpu().numpy()
    return result


class RollingCudaGraph:
    """Replay the exact categorical sampler in blocks after the context is full."""

    block = 25

    @torch.inference_mode()
    def __init__(self, lookup, batch):
        self.lookup = lookup
        model = lookup.model
        self.device = model.wte.weight.device
        self.generator = torch.Generator(device=self.device)
        self.window = torch.zeros((batch, model.context), device=self.device, dtype=torch.long)
        self.output = torch.empty((batch, self.block), device=self.device, dtype=torch.long)
        self.graph = torch.cuda.CUDAGraph()
        self.graph.register_generator_state(self.generator)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            sample_next(lookup, self.window, self.generator)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            for column in range(self.block):
                token = sample_next(lookup, self.window, self.generator)
                self.window.copy_(torch.cat((self.window[:, 1:], token[:, None]), dim=1))
                self.output[:, column] = token

    @torch.inference_mode()
    def generate(self, start, steps, seed):
        model = self.lookup.model
        context = model.context
        self.generator.manual_seed(seed)
        paths = torch.empty((len(self.window), steps + 1), device=self.device, dtype=torch.long)
        paths[:, 0] = start
        for t in range(1, context):
            paths[:, t] = sample_next(self.lookup, paths[:, :t], self.generator)
        self.window.copy_(paths[:, :context])
        end_of_blocks = context + ((steps - context + 1) // self.block) * self.block
        for t in range(context, end_of_blocks, self.block):
            self.graph.replay()
            paths[:, t:t + self.block] = self.output
        for t in range(end_of_blocks, steps + 1):
            paths[:, t] = sample_next(self.lookup, paths[:, t - context:t], self.generator)
        return paths.cpu().numpy().astype(np.min_scalar_type(model.n))


def cuda_sampler(lookup, count, steps):
    device = lookup.model.wte.weight.device
    if (device.type != "cuda" or not 1 <= count <= 1000
            or steps < lookup.model.context + RollingCudaGraph.block - 1
            or not hasattr(torch.cuda.CUDAGraph, "register_generator_state")):
        return None
    try:
        return RollingCudaGraph(lookup, count)
    except RuntimeError as problem:
        print(f"CUDA graph capture unavailable; using eager lookup: {problem}", flush=True)
        return None


def trajectory_metrics(paths, theory, mean, stationary, horizon):
    paths = paths[:, :horizon + 1]
    n = len(stationary) - 1
    size = n + 1
    jumps = np.diff(paths.astype(np.int16), axis=1)
    illegal = np.abs(jumps) != 1
    failed = illegal.any(1)
    first_illegal = np.where(failed, illegal.argmax(1) + 1, 0)
    event_counts = np.bincount(first_illegal[failed], minlength=horizon + 1)
    survival = 1 - np.cumsum(event_counts) / len(paths)
    offsets = np.arange(horizon + 1, dtype=np.int64) * size
    counts = np.bincount((paths + offsets).ravel(), minlength=(horizon + 1) * size)
    frequency = counts.reshape(-1, size) / len(paths)
    tv = 0.5 * np.abs(frequency - theory[:horizon + 1]).sum(1)
    # Average the latter half of each finite trajectory, excluding its initial token.
    occupation = frequency[horizon // 2 + 1:].mean(0)
    expected_occupation = theory[horizon // 2 + 1:horizon + 1].mean(0)
    parity_errors = paths[:, -1] % 2 != (paths[:, 0] % 2 + horizon % 2) % 2
    jump_counts = np.bincount(np.abs(jumps[illegal]), minlength=size)
    signed_counts = np.bincount(jumps[illegal] + n, minlength=2 * n + 1)
    mean_path = paths.mean(0)
    metrics = {
        "illegal_transition_rate": float(illegal.mean()),
        "fraction_with_illegal": float(failed.mean()),
        "terminal_tv": float(tv[-1]),
        "mean_trajectory_rmse": float(np.sqrt(np.mean((mean_path - mean[:horizon + 1]) ** 2))),
        "wrong_terminal_parity_rate": float(parity_errors.mean()),
        "time_dependent_tv_mean": float(tv[1:].mean()),
        "occupation_tv_stationary": float(0.5 * np.abs(occupation - stationary).sum()),
        "occupation_tv_finite_exact": float(0.5 * np.abs(occupation - expected_occupation).sum()),
        "first_illegal_censored_count": int((~failed).sum()),
        "restricted_mean_legal_steps": float(survival[1:].sum()),
    }
    arrays = {"legality_survival": survival, "first_illegal": first_illegal,
              "first_illegal_events": event_counts, "illegal_absolute_jump_counts": jump_counts,
              "illegal_signed_jump_counts": signed_counts, "time_tv": tv, "mean_trajectory": mean_path,
              "time_distributions": frequency, "occupation": occupation}
    return metrics, arrays


def reference(root, n, start, budget):
    directory = root / "reference" / f"N{n}" / f"start{start:03d}"
    urn = EhrenfestModel(n)
    steps = max(budget.horizons)
    seed = 610_009 + n * 1009 + start
    theory, mean, stationary = (urn.exact_distributions(start, steps),
                                 urn.expected_occupancy(start, steps), urn.stationary_distribution())
    marker = directory / "metrics.json"
    if not marker.exists():
        paths = urn.sample_many(steps, start, budget.rollouts, np.random.default_rng(seed)).astype(
            np.min_scalar_type(n))
        summary, detail = {}, {}
        for horizon in budget.horizons:
            metrics, arrays = trajectory_metrics(paths, theory, mean, stationary, horizon)
            summary[str(horizon)] = metrics
            detail.update({f"T{horizon}_{key}": value for key, value in arrays.items()})
        save_npz(directory / "trajectories.npz", paths=paths)
        save_npz(directory / "diagnostics.npz", theory=theory, mean=mean, stationary=stationary, **detail)
        write_json(marker, {"seed": seed, "paths_sha256": array_hash(paths), "horizons": summary})
    return theory, mean, stationary, read_json(marker)


def rollout_dir(directory, start):
    return directory / "rollouts" / f"start{start:03d}"


def sample_start(run, budget, start, lookup, sampler):
    """Finish GPU sampling and device transfer before yielding the archive to the writer."""
    seed = run.seeds["sampling"] + 1009 * start
    device = lookup.model.wte.weight.device
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    began = perf_counter()
    steps = max(budget.horizons)
    if sampler is None:
        paths = generate(lookup, start, budget.rollouts, steps, seed)
    else:
        paths = sampler.generate(start, steps, seed)
    synchronize(device)
    seconds = perf_counter() - began
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return paths, seed, seconds, peak


def save_evaluation(root, directory, run, budget, start, sample, conditional, training, engine):
    destination = rollout_dir(directory, start)
    marker = destination / "metrics.json"
    if marker.exists():
        saved = read_json(marker)
        if saved["checkpoint_sha256"] != training["checkpoint_sha256"]:
            raise ValueError(f"Rollout checkpoint mismatch in {destination}")
        return saved
    paths, seed, seconds, peak = sample
    theory, mean, stationary, ref = reference(root, run.n, start, budget)
    fields, detail = {}, {}
    for horizon in budget.horizons:
        metrics, arrays = trajectory_metrics(paths, theory, mean, stationary, horizon)
        fields[str(horizon)] = {**metrics, "first_step_tv": conditional["probes"]["single"]["states"][start]["tv"],
                                **{f"reference_{key}": value
                                   for key, value in ref["horizons"][str(horizon)].items()}}
        detail.update({f"T{horizon}_{key}": value for key, value in arrays.items()})
    result = {"checkpoint_sha256": training["checkpoint_sha256"], "seed": seed, "start": start,
              "paths_sha256": array_hash(paths), "count": budget.rollouts,
              "temperature": 1.0, "seconds": seconds, "peak_cuda_bytes": peak,
              "inference_engine": engine,
              "transitions_per_second": budget.rollouts * max(budget.horizons) / seconds,
              "horizons": fields}
    save_npz(destination / "trajectories.npz", paths=paths)
    save_npz(destination / "diagnostics.npz", **detail)
    write_json(marker, result)
    return result
