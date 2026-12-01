"""Controlled MicroGPT/Ehrenfest baseline. Run `python research.py --help`."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ehrenfest import EhrenfestModel


class MicroGPT(nn.Module):
    """One block, four heads, RMSNorm, ReLU and untied output matrix."""

    def __init__(self, n, width=16, context=16):
        super().__init__()
        if width % 4:
            raise ValueError("width must be divisible by four")
        self.n, self.width, self.context = n, width, context
        self.wte = nn.Embedding(n + 1, width)
        self.wpe = nn.Embedding(context, width)
        for name, a, b in (
            ("wq", width, width), ("wk", width, width),
            ("wv", width, width), ("wo", width, width),
            ("fc1", width, 4 * width), ("fc2", 4 * width, width),
            ("out", width, n + 1),
        ):
            setattr(self, name, nn.Linear(a, b, bias=False))
        for parameter in self.parameters():
            nn.init.normal_(parameter, mean=0.0, std=0.08)

    @staticmethod
    def norm(x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)

    def forward(self, ids, *, last_only=False):
        batch, length = ids.shape
        if length > self.context:
            raise ValueError("input exceeds context")
        x = self.norm(self.wte(ids) + self.wpe(torch.arange(length, device=ids.device)))
        residual = x[:, -1:] if last_only else x
        y = self.norm(x)
        head_width = self.width // 4
        query_length = residual.shape[1]
        query_input = y[:, -1:] if last_only else y
        q = self.wq(query_input).reshape(batch, query_length, 4, head_width).transpose(1, 2)
        k, v = [layer(y).reshape(batch, length, 4, head_width).transpose(1, 2)
                for layer in (self.wk, self.wv)]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(head_width)
        if not last_only:
            scores = scores.masked_fill(torch.ones(length, length, dtype=torch.bool,
                                                   device=ids.device).triu(1), float("-inf"))
        attention = (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, query_length, self.width)
        x = residual + self.wo(attention)
        x = x + self.fc2(F.relu(self.fc1(self.norm(x))))
        return self.out(x)


def sample_paths(model, count, steps, rng, start_mode):
    if start_mode == "fixed":
        starts = np.full(count, model.n)
    elif start_mode == "uniform":
        starts = rng.integers(model.n + 1, size=count)
    else:
        raise ValueError(start_mode)
    return np.stack([model.sample_trajectory(steps, int(x), rng).states
                     for x in starts]).astype(np.int64)


@torch.no_grad()
def score(net, paths, true):
    nll, tv, illegal, count = 0.0, 0.0, 0.0, 0
    for batch in np.array_split(paths, max(1, math.ceil(len(paths) / 64))):
        x = torch.from_numpy(batch[:, :-1])
        y = torch.from_numpy(batch[:, 1:])
        p = net(x).softmax(-1)
        q = torch.from_numpy(true[batch[:, :-1]]).to(p.dtype)
        illegal_mask = (torch.arange(net.n + 1)[None, None, :] - x[:, :, None]).abs() != 1
        nll += float(-p.gather(-1, y[:, :, None]).clamp_min(1e-30).log().sum())
        tv += float((p - q).abs().sum() / 2)
        illegal += float(p.masked_select(illegal_mask).sum())
        count += y.numel()
    return {"nll": nll / count, "conditional_tv": tv / count,
            "illegal_mass": illegal / count}


def train(args):
    if args.steps < 1 or args.batch < 1 or args.trajectory_steps < 1:
        raise ValueError("steps, batch and trajectory-steps must be positive")
    if args.steps > args.total_steps:
        raise ValueError("steps must not exceed total-steps")
    if args.eval_at is not None and any(not 1 <= step <= args.steps for step in args.eval_at):
        raise ValueError("eval-at updates must be between 1 and steps")
    if args.trajectory_steps > args.context:
        raise ValueError("This baseline trains whole trajectories: trajectory-steps <= context")
    if args.train_paths < args.batch:
        raise ValueError("train-paths must be at least batch")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    urn = EhrenfestModel(args.n)
    if args.data is None:
        train_paths = sample_paths(urn, args.train_paths, args.trajectory_steps, rng, args.start)
        train_paths = train_paths[rng.permutation(len(train_paths))]
        val_paths = sample_paths(urn, args.val_paths, args.trajectory_steps, rng, args.start)
        test_paths = sample_paths(urn, args.test_paths, args.trajectory_steps,
                                  np.random.default_rng(args.test_seed), args.start)
    else:
        with np.load(args.data) as saved:
            train_paths, val_paths, test_paths = (saved[k].copy() for k in ("train", "val", "test"))
        for paths in (train_paths, val_paths, test_paths):
            if paths.ndim != 2 or paths.shape[1] != args.trajectory_steps + 1:
                raise ValueError("saved path length differs from trajectory-steps")
            if np.any((paths < 0) | (paths > args.n)) or np.any(np.abs(np.diff(paths, axis=1)) != 1):
                raise ValueError("invalid saved Ehrenfest paths")
    np.savez_compressed(args.out / "data.npz", train=train_paths, val=val_paths, test=test_paths)
    # Python's float in the original Value engine is double precision.
    net = MicroGPT(args.n, args.width, args.context).double()
    if args.init_weights is not None:
        with np.load(args.init_weights) as weights:
            for name, parameter in net.named_parameters():
                key = name.removesuffix(".weight")
                parameter.data.copy_(torch.from_numpy(weights[key]).to(parameter.dtype))
    np.savez_compressed(args.out / "initial_weights.npz",
                        **{name.removesuffix(".weight"): p.detach().numpy()
                           for name, p in net.named_parameters()})
    opt = torch.optim.Adam(net.parameters(), lr=0.01, betas=(0.85, 0.99), eps=1e-8)
    true = urn.transition_matrix()
    history = []
    best_nll, best_step = float("inf"), None
    evaluation_steps = set(args.eval_at or range(args.eval_every, args.steps + 1, args.eval_every))
    evaluation_steps.add(args.steps)
    for step in range(args.steps):
        chosen = (step * args.batch + np.arange(args.batch)) % len(train_paths)
        path = torch.from_numpy(train_paths[chosen])
        logits = net(path[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, args.n + 1), path[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.param_groups[0]["lr"] = 0.01 * (1 - step / args.total_steps)
        opt.step()
        if step + 1 in evaluation_steps:
            val = score(net, val_paths, true)
            history.append({"step": step + 1, "train_nll": float(loss.detach()),
                            "val": val})
            if val["nll"] < best_nll:
                best_nll, best_step = val["nll"], step + 1
                torch.save(net.state_dict(), args.out / "best_val.pt")
            if args.save_checkpoints:
                torch.save(net.state_dict(), args.out / f"step_{step + 1}.pt")
    torch.save(net.state_dict(), args.out / "final.pt")
    if args.selection == "best_val":
        net.load_state_dict(torch.load(args.out / "best_val.pt", map_location="cpu", weights_only=True))
    result = {"config": {key: str(value) if isinstance(value, Path) else value
                         for key, value in vars(args).items()},
              "selected_step": best_step if args.selection == "best_val" else args.steps,
              "best_val_step": best_step, "history": history,
              "selected_validation": score(net, val_paths, true),
              "selected_test": score(net, test_paths, true)}
    (args.out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("selected_step", "selected_validation", "selected_test")}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("research_results"))
    p.add_argument("--data", type=Path, help="reuse exactly the same saved train/val/test paths")
    p.add_argument("--init-weights", type=Path, help="npz matrices from Value initial weights")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--context", type=int, default=16)
    p.add_argument("--trajectory-steps", type=int, default=16)
    p.add_argument("--train-paths", type=int, default=1500)
    p.add_argument("--val-paths", type=int, default=300)
    p.add_argument("--test-paths", type=int, default=500)
    p.add_argument("--start", choices=("fixed", "uniform"), default="uniform")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--total-steps", type=int, default=1000,
                   help="learning-rate decay horizon; 1000 matches original")
    p.add_argument("--batch", type=int, default=1, help="1 is closest to the original update rule")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-at", type=int, nargs="+",
                   help="evaluate at these updates and at the final update instead of every eval-every updates")
    p.add_argument("--selection", choices=("final", "best_val"), default="final")
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--test-seed", type=int, default=9011)
    train(p.parse_args())


if __name__ == "__main__":
    main()

