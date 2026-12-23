"""Causal Transformer that denoises tomorrow's state given the last 21 days.

Each day is one token. The past is encoded once. Any number N of noisy candidates for
tomorrow then attend to that encoded past and to themselves, never to each other. This
equals running the paper's causal Transformer on (past, candidate) N times, but the past
is not recomputed at each of the 200 denoising steps.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v = (nn.Linear(dim, dim) for _ in range(3))
        self.out = nn.Linear(dim, dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_mult * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_mult * dim, dim)
        )

    def _split(self, x):
        b, n, d = x.shape
        return x.view(b, n, self.heads, d // self.heads).transpose(1, 2)

    def _finish(self, x, h):
        x = x + self.out(h.transpose(1, 2).flatten(2))
        return x + self.ff(self.norm2(x))

    def encode(self, x):
        """Causal self-attention on the past. Also returns its keys and values."""
        h = self.norm1(x)
        q, k, v = self._split(self.q(h)), self._split(self.k(h)), self._split(self.v(h))
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self._finish(x, h), (k, v)

    def denoise(self, x, past):
        """Each candidate attends to the past tokens and to itself."""
        h = self.norm1(x)
        q, k, v = self._split(self.q(h)), self._split(self.k(h)), self._split(self.v(h))
        k_past, v_past = past
        scale = 1 / math.sqrt(q.shape[-1])
        score = torch.cat([q @ k_past.transpose(-1, -2), (q * k).sum(-1, keepdim=True)], -1) * scale
        w = score.softmax(-1)
        h = w[..., :-1] @ v_past + w[..., -1:] * v
        return self._finish(x, h)


def time_embedding(t, dim: int):
    half = dim // 2
    f = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / (half - 1))
    a = t[..., None].float() * f
    return torch.cat([a.sin(), a.cos()], -1)


class Denoiser(nn.Module):
    def __init__(self, state_dim: int, history: int, dim=256, depth=8, heads=4, ff_mult=2, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.embed_past = nn.Linear(state_dim, dim)
        self.embed_noisy = nn.Linear(state_dim, dim)
        self.pos = nn.Parameter(0.02 * torch.randn(history + 1, dim))
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(Block(dim, heads, ff_mult, dropout) for _ in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, state_dim))

    def encode(self, past):
        """past: (B, 21, d) -> keys and values of every layer."""
        h, cache = self.embed_past(past) + self.pos[:-1], []
        for block in self.blocks:
            h, kv = block.encode(h)
            cache.append(kv)
        return cache

    def denoise(self, x_t, t, cache):
        """x_t: (B, N, d), t: (B, N) -> network output (B, N, d)."""
        h = self.embed_noisy(x_t) + self.pos[-1] + self.time(time_embedding(t, self.dim))
        for block, kv in zip(self.blocks, cache):
            h = block.denoise(h, kv)
        return self.head(h)
