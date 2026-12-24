"""The single model implementation used by both experiment families.

The model returns unnormalized logits for states 0 through N. Experiments own
their data, hyperparameter choices, and analyses; none alter this forward pass.
"""

import torch
from torch import nn
from torch.nn import functional as F


class MicroGPT(nn.Module):
    """One causal block, four heads, RMSNorm, ReLU, and an untied output."""

    def __init__(self, n, width=16, context=16):
        super().__init__()
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if not isinstance(context, int) or context < 1:
            raise ValueError("context must be a positive integer")
        if not isinstance(width, int) or width <= 0 or width % 4:
            raise ValueError("width must be divisible by four")
        self.n, self.width, self.context = n, width, context
        self.wte = nn.Embedding(n + 1, width)
        self.wpe = nn.Embedding(context, width)
        for name, input_width, output_width in (
            ("wq", width, width), ("wk", width, width),
            ("wv", width, width), ("wo", width, width),
            ("fc1", width, 4 * width), ("fc2", 4 * width, width),
            ("out", width, n + 1),
        ):
            setattr(self, name, nn.Linear(input_width, output_width, bias=False))
        for parameter in self.parameters():
            nn.init.normal_(parameter, mean=0.0, std=0.08)

    @staticmethod
    def norm(x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)

    def forward(self, ids, *, last_only=False):
        batch, length = ids.shape
        if not 1 <= length <= self.context:
            raise ValueError("invalid input context length")
        x = self.norm(self.wte(ids) + self.wpe.weight[:length])
        y = self.norm(x)
        residual = x[:, -1:] if last_only else x
        query = y[:, -1:] if last_only else y
        q, k, v = (
            layer(source).reshape(batch, source.shape[1], 4, self.width // 4).transpose(1, 2)
            for layer, source in ((self.wq, query), (self.wk, y), (self.wv, y))
        )
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=not last_only)
        return self.output_logits(residual, attended.transpose(1, 2).reshape_as(residual))

    def output_logits(self, residual, attention):
        x = residual + self.wo(attention)
        return self.out(x + self.fc2(F.relu(self.fc1(self.norm(x)))))


# Keep the name used by the existing training and evaluation code.
Phase2GPT = MicroGPT


def initialize(run, device, dtype):
    """Preserve the established seeded initialization and parameter names."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(run.seeds["initialization"])
        width = getattr(run, "width", 16)
        canonical = MicroGPT(run.n, width=width, context=max(16, run.length))
        if run.context != canonical.context:
            net = MicroGPT(run.n, width=width, context=run.context)
            state = canonical.state_dict()
            state["wpe.weight"] = state["wpe.weight"][:run.context]
            net.load_state_dict(state)
        else:
            net = canonical
    return net.to(device=device, dtype=dtype)


class PositionTokenLookup:
    """Cache first-block projections by absolute position and state token."""

    @torch.no_grad()
    def __init__(self, model):
        self.model = model
        x = model.norm(model.wpe.weight[:, None] + model.wte.weight[None, :])
        y = model.norm(x)
        self.residual = x
        self.q, self.k, self.v = [
            layer(y).reshape(model.context, model.n + 1, 4, model.width // 4)
            for layer in (model.wq, model.wk, model.wv)
        ]
        self.positions = torch.arange(model.context, device=x.device)

    def __call__(self, ids):
        length = ids.shape[1]
        current = ids[:, -1]
        indices = self.positions[:length]
        q = self.q[length - 1, current].unsqueeze(2)
        k, v = (table[indices, ids].transpose(1, 2) for table in (self.k, self.v))
        result = F.scaled_dot_product_attention(q, k, v).reshape(len(ids), self.model.width)
        return self.model.output_logits(self.residual[length - 1, current], result)
