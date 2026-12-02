"""The Phase 1 MicroGPT block with fused causal attention and exact lookup inference."""

import torch
from torch.nn import functional as F

from research import MicroGPT


class Phase2GPT(MicroGPT):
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


def initialize(run, device, dtype):
    # Phase 1 draws float32 normal weights before casting to the runtime precision.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(run.seeds["initialization"])
        canonical = Phase2GPT(run.n, context=max(16, run.length))
        if run.context != canonical.context:
            net = Phase2GPT(run.n, context=run.context)
            state = canonical.state_dict()
            state["wpe.weight"] = state["wpe.weight"][:run.context]
            net.load_state_dict(state)
        else:
            net = canonical
    return net.to(device=device, dtype=dtype)


class PositionTokenLookup:
    """Precompute first-block projections for each (absolute position, token).

    There is only one attention block. Its keys and values depend on the
    input token and its assigned position, so a rolling window can re-index
    the entire lookup without reusing stale keys or evaluating projections.
    """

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
        # The last query can attend to every key already present in its window.
        q = self.q[length - 1, current].unsqueeze(2)
        k, v = (table[indices, ids].transpose(1, 2) for table in (self.k, self.v))
        result = F.scaled_dot_product_attention(q, k, v).reshape(len(ids), self.model.width)
        return self.model.output_logits(self.residual[length - 1, current], result)
