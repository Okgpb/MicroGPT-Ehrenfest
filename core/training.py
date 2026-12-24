"""One Adam update per original trajectory with token-normalized window loss."""

from dataclasses import asdict
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from core.model import Phase2GPT, initialize
from core.common import PROTOCOL_VERSION, atomic_file, read_json, write_json


ARCHITECTURE = {
    "layers": 1, "heads": 4, "width": 16, "mlp_width": 64, "activation": "ReLU",
    "normalization": "RMSNorm (epsilon 1e-5)", "initial_std": 0.08,
    "embeddings": "learned token and absolute position", "output": "untied, full vocabulary",
}
OPTIMIZER = {"name": "Adam", "lr": 0.01, "betas": [0.85, 0.99], "eps": 1e-8,
             "lr_schedule": "0.01 * (1 - zero_based_update / train_trajectories)"}


def architecture_for(run):
    """Legacy protocols retain their original checkpoint dictionary."""
    if not hasattr(run, "width"):
        return ARCHITECTURE.copy()
    return {**ARCHITECTURE, "width": run.width, "head_dim": run.width // 4,
            "mlp_width": 4 * run.width}


def windows(paths, context):
    """Full windows batched together, then an optional shorter tail."""
    length = paths.shape[-1] - 1
    whole, remainder = divmod(length, context)
    if whole:
        blocks = paths.unfold(-1, context + 1, context)[..., :whole, :]
        blocks = blocks.reshape(-1, context + 1)
        yield blocks[:, :-1], blocks[:, 1:]
    if remainder:
        tail = paths[..., whole * context:]
        yield tail[:, :-1], tail[:, 1:]


def window_loss(net, paths, *, backward=False):
    total = (paths.shape[-1] - 1) * len(paths)
    accumulated = torch.zeros((), device=paths.device, dtype=net.wte.weight.dtype)
    for x, y in windows(paths, net.context):
        logits = net(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum") / total
        if backward:
            loss.backward()
        accumulated += loss.detach()
    return accumulated


@torch.inference_mode()
def window_score(net, paths):
    return float(sum(window_loss(net, group) * len(group)
                     for group in paths.split(max(1, 1024 // (paths.shape[-1] - 1))))
                 / len(paths))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_checkpoint(path, payload):
    with atomic_file(path) as stream:
        torch.save(payload, stream)


def file_hash(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def load_final(directory, run, metadata, device, dtype):
    record = read_json(directory / "training.json")
    path = directory / "final.pt"
    if file_hash(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch in {directory}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["config"] != run.record() or saved["data_hashes"] != metadata["hashes"]
            or saved["architecture"] != architecture_for(run)
            or record["architecture"] != architecture_for(run) or record["config"] != run.record()
            or saved["precision"] != str(dtype) or saved["version"] != PROTOCOL_VERSION
            or saved["step"] != metadata["counts"]["train"]):
        raise ValueError(f"Checkpoint metadata mismatch in {directory}")
    model = Phase2GPT(run.n, width=getattr(run, "width", 16), context=run.context).to(device=device, dtype=dtype)
    model.load_state_dict(saved["model"])
    return model.eval()


def train(directory, run, budget, data, metadata, device, dtype, environment, *, max_updates=None):
    if (directory / "training.json").exists():
        previous = read_json(directory / "training.json")
        if (previous["config"] != run.record() or previous["architecture"] != architecture_for(run)
                or previous["data_hashes"] != metadata["hashes"] or previous["precision"] != str(dtype)):
            raise ValueError(f"Incompatible completed training in {directory}")
        return previous
    signature = {"version": PROTOCOL_VERSION, "config": run.record(),
                 "data_hashes": metadata["hashes"], "precision": str(dtype),
                 "budget": asdict(budget), "device_type": device.type,
                 "architecture": architecture_for(run), "optimizer_config": OPTIMIZER}
    net = initialize(run, device, dtype)
    params = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    adam = torch.optim.Adam(net.parameters(), lr=0.01, betas=(0.85, 0.99), eps=1e-8)
    shuffle = np.random.default_rng(run.seeds["shuffle"]).permutation(budget.train)
    train_paths = torch.as_tensor(data["train"][shuffle], device=device, dtype=torch.long)
    validation = torch.as_tensor(data["validation"], device=device, dtype=torch.long)
    update, loss_history, milestones, elapsed, fit_seconds, peak = 0, [], [], 0.0, 0.0, 0
    state_path = directory / "resume.pt"
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if any(saved[key] != value for key, value in signature.items()):
            raise ValueError(f"Resume settings mismatch in {directory}")
        net.load_state_dict(saved["model"])
        adam.load_state_dict(saved["optimizer"])
        update, loss_history, milestones = saved["step"], saved["losses"], saved["milestones"]
        elapsed, fit_seconds, peak = saved["elapsed"], saved["fit_seconds"], saved["peak_cuda_bytes"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    reported = {0, 100, 200, 500, budget.train}
    stop = min(budget.train, max_updates) if max_updates is not None else budget.train
    wall_started = perf_counter()

    def persist(step, named):
        memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        payload = {**signature, "step": step, "model": net.state_dict(),
                   "optimizer": adam.state_dict(), "losses": loss_history, "milestones": milestones,
                   "elapsed": elapsed + perf_counter() - wall_started,
                   "fit_seconds": fit_seconds, "peak_cuda_bytes": max(peak, memory)}
        if named:
            save_checkpoint(directory / f"step_{step}.pt", payload)
        save_checkpoint(state_path, payload)
        return payload

    if update == 0 and not state_path.exists():
        milestones.append({"step": 0, "validation_window_nll": window_score(net, validation)})
        persist(0, True)
    for step in range(update, stop):
        started = perf_counter()
        adam.zero_grad(set_to_none=True)
        loss = window_loss(net, train_paths[step:step + 1], backward=True)
        rate = 0.01 * (1 - step / budget.train)
        adam.param_groups[0]["lr"] = rate
        adam.step()
        loss_history.append({"step": step + 1, "nll": float(loss), "lr": rate})
        synchronize(device)
        fit_seconds += perf_counter() - started
        completed = step + 1
        if completed in reported:
            milestones.append({"step": completed, "validation_window_nll": window_score(net, validation)})
        if completed in reported or completed % 50 == 0 or completed == stop:
            persist(completed, completed in reported)

    if stop < budget.train:
        return None
    final = persist(budget.train, False)
    path = directory / "final.pt"
    save_checkpoint(path, final)
    result = {**signature, "seeds": run.seeds, "dataset": metadata,
              "environment": environment, "parameter_count": params, "trainable_parameters": trainable,
              "updates": budget.train, "supervised_tokens": budget.train * run.length,
              "unused_position_rows": max(0, run.context - run.length),
              "fit_seconds": fit_seconds, "wall_seconds": final["elapsed"],
              "peak_cuda_bytes": final["peak_cuda_bytes"] or None,
              "training_online_nll": float(np.mean([entry["nll"] for entry in loss_history])),
              "training_window_nll": window_score(net, train_paths),
              "history": loss_history, "milestones": milestones,
              "checkpoint_sha256": file_hash(path)}
    write_json(directory / "training.json", result)
    return result
