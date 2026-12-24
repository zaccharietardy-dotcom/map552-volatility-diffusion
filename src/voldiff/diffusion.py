"""Discrete Ornstein-Uhlenbeck (DDPM) diffusion: schedule, training loss, samplers.

Forward:  x_k = sqrt(abar_k) x_0 + sqrt(1 - abar_k) eps,   k = 0, ..., K-1.
The network output is read as x_0 or as v = sqrt(abar) eps - sqrt(1 - abar) x_0. In both
cases the loss is the noise-prediction error, i.e. SNR * |x0 - x0_hat|^2, which is what the
paper's code minimises.
"""

from __future__ import annotations

import copy
import math
import os
import time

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
    def sample(self, past, n: int, steps: int | None = None, final_noise: bool = False):
        """Draw n scenarios per history. steps < K uses the deterministic DDIM sampler.

        final_noise adds back the smallest noise level after the last step. The standard
        sampler returns E[x_0 | x_1], which removes any detail below that level.
        """
        cache, b, d = self.net.encode(past), past.shape[0], past.shape[2]
        x = torch.randn(b, n, d, device=past.device)
        grid = range(self.steps) if steps is None or steps >= self.steps else (
            sorted({round(i) for i in np.linspace(0, self.steps - 1, steps)}))
        ks = list(reversed(list(grid)))
        for i, j in enumerate(ks):
            k = torch.full((b, n), j, device=past.device)
            x0 = self.predict_x0(x, k, cache)
            if i == len(ks) - 1:
                x = x0
            elif len(ks) == self.steps:
                x = self.c0[j] * x0 + self.ck[j] * x + self.post_std[j] * torch.randn_like(x)
            else:
                eps = (x - self.sqrt_abar[j] * x0) / self.sigma[j]
                x = self.sqrt_abar[ks[i + 1]] * x0 + self.sigma[ks[i + 1]] * eps
        return x + self.sigma[0] * torch.randn_like(x) if final_noise else x


def device() -> torch.device:
    """GPU if there is one. The environment variable VOLDIFF_DEVICE overrides the choice."""
    if name := os.environ.get("VOLDIFF_DEVICE"):
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def atomic_save(obj, path) -> None:
    """Write next to path, then rename. An interrupted run never leaves a broken file."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_at(step: int, total: int, lr: float, warmup: float = 0.05, floor: float = 0.01) -> float:
    """Linear warm-up, then one cosine decay to floor * lr."""
    w = max(1, int(warmup * total))
    if step < w:
        return lr * (step + 1) / w
    return lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w))))


def check_same(saved: dict, now: dict, path) -> None:
    """Refuse to continue or reuse a file made with other settings."""
    if saved != now:
        raise ValueError(f"{path} was made with other settings. Move it away first.\n saved: {saved}\n now:   {now}")


def stalled(history, patience) -> bool:
    """True if the validation loss has not improved during the last patience steps."""
    if not patience or not history:
        return False
    return history[-1][0] - min(history, key=lambda h: h[2])[0] >= patience


def train(diff: Diffusion, past, target, val, cfg: dict, path, log=print, max_seconds: float = math.inf):
    """AdamW with weight averaging and validation-based model selection (or the last weights, with keep: last).

    Checkpoints every eval_every steps and resumes from path, so a long run can be split
    into short slots on a shared machine. Returns True once training is complete.
    """
    dev = next(diff.parameters()).device
    past, target = torch.as_tensor(past).to(dev), torch.as_tensor(target).to(dev)
    v_past, v_target = (torch.as_tensor(a).to(dev) for a in val)
    opt = torch.optim.AdamW(diff.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01))
    ema = copy.deepcopy(diff).eval()
    state = {"step": 0, "best": math.inf, "history": []}
    if path.exists():
        ck = torch.load(path, map_location=dev, weights_only=False)
        check_same(ck["cfg"], cfg, path)
        state = ck["state"]
        if state["step"] >= cfg["steps"] or stalled(state["history"], cfg.get("patience")):
            diff.load_state_dict(ck["best_model"])
            return True
        diff.load_state_dict(ck["model"]), ema.load_state_dict(ck["ema"]), opt.load_state_dict(ck["opt"])
        best_model = ck["best_model"]
    else:
        best_model = {k: v.clone() for k, v in diff.state_dict().items()}
    # One seed per evaluation interval. torch.get_rng_state only covers the CPU, so saving and restoring the
    # state would replay the same GPU draws after each evaluation. This also makes a resumed run
    # identical to an uninterrupted one.
    reseed = lambda: torch.manual_seed(1_000_003 * (cfg["seed"] + 1) + state["step"])
    reseed()
    t0, running = time.time(), 0.0
    while state["step"] < cfg["steps"]:
        diff.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(state["step"], cfg["steps"], cfg["lr"], cfg.get("warmup", 0.05), cfg.get("lr_floor", 0.01))
        i = torch.randint(0, len(target), (cfg["batch"],), device=dev)
        loss = diff.loss(past[i], target[i], cfg.get("copies", 4))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(diff.parameters(), 1.0)
        opt.step()
        state["step"] += 1
        decay = min(cfg.get("ema", 0.999), (1 + state["step"]) / (10 + state["step"]))
        with torch.no_grad():
            for a, b in zip(ema.parameters(), diff.parameters()):
                a.lerp_(b, 1 - decay)
        running += loss.detach()
        if state["step"] % cfg["eval_every"] == 0 or state["step"] == cfg["steps"]:
            torch.manual_seed(12345)  # same noise at each evaluation
            with torch.no_grad():
                vl = float(np.mean([ema.loss(v_past, v_target, 8).item() for _ in range(4)]))
            reseed()
            state["history"].append((state["step"], float(running) / cfg["eval_every"], vl))
            running = 0.0
            if vl < state["best"] or cfg.get("keep") == "last":
                state["best"] = min(vl, state["best"])
                best_model = {k: v.clone() for k, v in ema.state_dict().items()}
            atomic_save({"state": state, "model": diff.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                         "best_model": best_model, "cfg": cfg}, path)
            s, tr, vl = state["history"][-1]
            log(f"step {s:6d}  train {tr:.4f}  val {vl:.4f}  best {state['best']:.4f}  {time.time() - t0:.0f}s")
            if stalled(state["history"], cfg.get("patience")):
                break
            if time.time() - t0 > max_seconds and state["step"] < cfg["steps"]:
                return False
    diff.load_state_dict(best_model)
    return True
