"""Discrete Ornstein-Uhlenbeck (DDPM) diffusion: schedule, training loss, sampler.

Forward:  x_k = sqrt(abar_k) x_0 + sqrt(1 - abar_k) eps,   k = 0, ..., K-1.
The network output is read as x_0 or as v = sqrt(abar) eps - sqrt(1 - abar) x_0. In both
cases the loss is the noise-prediction error, i.e. SNR * |x0 - x0_hat|^2, which is what the
paper's code minimises.
"""

from __future__ import annotations

import copy
import math
import os

import numpy as np
import torch
from torch import nn


def cosine_abar(steps: int, s: float) -> torch.Tensor:
    """abar_1..abar_K of the cosine schedule with offset s.

    Nichol and Dhariwal use s = 0.008. The paper's code uses s = 10, for which
    abar(u) is close to (1 - u)^2: the smallest noise level is then about 0.1, not 0.016.
    """
    u = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
    f = torch.cos((u + s) / (1 + s) * math.pi / 2) ** 2
    beta = (1 - f[1:] / f[:-1]).clamp(0, 0.999)
    return torch.cumprod(1 - beta, 0)


class Diffusion(nn.Module):
    def __init__(self, net: nn.Module, steps: int = 200, s: float = 0.008, param: str = "v"):
        super().__init__()
        assert param in ("x0", "v")
        self.net, self.steps, self.param = net, steps, param
        abar = cosine_abar(steps, s)
        prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        beta = 1 - abar / prev
        reg = lambda n, x: self.register_buffer(n, x.float())
        reg("abar", abar)
        reg("sqrt_abar", abar.sqrt())
        reg("sigma", (1 - abar).sqrt())
        reg("snr", abar / (1 - abar))
        # Posterior q(x_{k-1} | x_k, x_0) = N(c0 x_0 + ck x_k, var)
        reg("c0", beta * prev.sqrt() / (1 - abar))
        reg("ck", (1 - prev) * (1 - beta).sqrt() / (1 - abar))
        reg("post_std", (beta * (1 - prev) / (1 - abar)).sqrt())

    def x0_from_output(self, out, x_t, k):
        if self.param == "x0":
            return out
        return self.sqrt_abar[k][..., None] * x_t - self.sigma[k][..., None] * out

    def predict_x0(self, x_t, k, cache):
        return self.x0_from_output(self.net.denoise(x_t, k, cache), x_t, k)

    def loss(self, past, x0, copies: int = 4):
        """Noise-prediction loss with several noise draws per window (stratified in k)."""
        b = x0.shape[0]
        u = (torch.arange(copies, device=x0.device) + torch.rand(b, copies, device=x0.device)) / copies
        k = (u * self.steps).long().clamp(max=self.steps - 1)
        x0 = x0[:, None].expand(-1, copies, -1)
        x_t = self.sqrt_abar[k][..., None] * x0 + self.sigma[k][..., None] * torch.randn_like(x0)
        out = self.net.denoise(x_t, k, self.net.encode(past))
        if self.param == "x0":
            return (self.snr[k][..., None] * (out - x0) ** 2).mean()
        eps = (x_t - self.sqrt_abar[k][..., None] * x0) / self.sigma[k][..., None]
        target = self.sqrt_abar[k][..., None] * eps - self.sigma[k][..., None] * x0
        return (self.abar[k][..., None] * (out - target) ** 2).mean()

    @torch.no_grad()
    def sample(self, past, n: int):
        """Draw n scenarios per history with the reverse chain. The last step returns E[x_0 | x_1]."""
        cache, b, d = self.net.encode(past), past.shape[0], past.shape[2]
        x = torch.randn(b, n, d, device=past.device)
        for j in reversed(range(self.steps)):
            x0 = self.predict_x0(x, torch.full((b, n), j, device=past.device), cache)
            x = self.c0[j] * x0 + self.ck[j] * x + self.post_std[j] * torch.randn_like(x) if j > 0 else x0
        return x


def device() -> torch.device:
    """GPU if there is one. The environment variable VOLDIFF_DEVICE overrides the choice."""
    if name := os.environ.get("VOLDIFF_DEVICE"):
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def lr_at(step: int, total: int, lr: float, warmup: float = 0.05, floor: float = 0.01) -> float:
    """Linear warm-up, then one cosine decay to floor * lr."""
    w = max(1, int(warmup * total))
    if step < w:
        return lr * (step + 1) / w
    return lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w))))


def train(diff: Diffusion, past, target, val, cfg: dict, log=print) -> list:
    """AdamW with averaged weights. Returns the history: (step, training loss, validation loss).

    diff ends with the averaged weights of the lowest validation loss, or with the last ones if cfg says keep: last.
    With patience, training stops when the validation loss has not improved during that many steps.
    """
    dev = next(diff.parameters()).device
    past, target, v_past, v_target = (torch.as_tensor(a).to(dev) for a in (past, target, *val))
    opt = torch.optim.AdamW(diff.parameters(), lr=cfg["lr"], weight_decay=0.01)
    ema = copy.deepcopy(diff).eval()
    history, running, best, best_step = [], 0.0, math.inf, 0
    # The generator is seeded again after each evaluation, which uses a noise of its own, always the same.
    reseed = lambda step: torch.manual_seed(1_000_003 * (cfg["seed"] + 1) + step)
    reseed(0)
    diff.train()
    for step in range(1, cfg["steps"] + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1, cfg["steps"], cfg["lr"], cfg.get("warmup", 0.05), cfg.get("lr_floor", 0.01))
        i = torch.randint(0, len(target), (cfg["batch"],), device=dev)
        loss = diff.loss(past[i], target[i], cfg["copies"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(diff.parameters(), 1.0)
        opt.step()
        running += loss.detach()
        with torch.no_grad():
            for a, b in zip(ema.parameters(), diff.parameters()):
                a.lerp_(b, 1 - min(cfg["ema"], (1 + step) / (10 + step)))
        if step % cfg["eval_every"] and step < cfg["steps"]:
            continue
        torch.manual_seed(12345)
        with torch.no_grad():
            v = float(np.mean([ema.loss(v_past, v_target, 8).item() for _ in range(4)]))
        reseed(step)
        history.append((step, float(running) / cfg["eval_every"], v))
        running = 0.0
        log(f"step {step:6d}  train {history[-1][1]:.4f}  val {v:.4f}")
        if v < best or cfg.get("keep") == "last":
            best, best_step = min(v, best), step
            weights = copy.deepcopy(ema.state_dict())
        if step - best_step >= cfg.get("patience", math.inf):
            break
    diff.load_state_dict(weights)
    return history
