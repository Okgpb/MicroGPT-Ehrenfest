"""Controlled MicroGPT/Ehrenfest baseline. Run `python research.py --help`."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core.random_walk import EhrenfestModel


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



