"""Arbitrage-aware fine-tuning (AD-Seq-Vol-FT): LoRA, reward -L, KL to the pretrained model."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .arbitrage import penalty_torch
from .surface import N_GRID


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable update of rank r: W + (alpha / r) B A."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        for q in base.parameters():
            q.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.a), self.b)


def add_lora(module: nn.Module, rank: int = 8) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank))
        else:
            add_lora(child, rank)


def finetune(diff, past, last, mean, std, cfg: dict, log=print):
    """Fine-tune a copy of diff. Returns (model, history), with history = (step, penalty, KL).

    Each step samples tomorrow's surface through the full reverse chain, differentiates the
    penalty L through it, and adds the exact path KL to the frozen model,
        sum_k |mu_k - mu_k^ref|^2 / (2 post_std_k^2),   averaged over coordinates.
    The generated log-volatilities are last + mean + std * z, where last (one row per history) is
    today's surface for a model of moves and zero for a model of levels.
    reward_space = "physical" evaluates L on real volatilities. "standardised" evaluates it
    on z-scores read as log-volatilities, which is what the released code appears to do.
    """
    dev = next(diff.parameters()).device
    model, ref = (copy.deepcopy(diff).eval().requires_grad_(False) for _ in range(2))
    torch.manual_seed(cfg["seed"])
    add_lora(model.net, cfg["rank"])
    model.to(dev)
    tuned = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(tuned, lr=cfg["lr"])
    past = torch.as_tensor(past).to(dev)
    last, mean, std = (torch.as_tensor(a[..., :N_GRID], dtype=torch.float32, device=dev) for a in (last, mean, std))
    history = []
    for step in range(cfg["steps"]):
        torch.manual_seed(1_000_003 * (cfg["seed"] + 1) + step)
        i = torch.randint(0, len(past), (cfg["batch"],), device=dev)
        cache = model.net.encode(past[i])
        with torch.no_grad():
            cache_ref = ref.net.encode(past[i])
        x, kl = torch.randn(cfg["batch"], cfg["copies"], past.shape[2], device=dev), 0.0
        for j in reversed(range(model.steps)):
            k = torch.full(x.shape[:2], j, device=dev)
            x0 = checkpoint(model.predict_x0, x, k, cache, use_reentrant=False)  # saves memory: recomputed backwards
            if j == 0:
                break
            with torch.no_grad():
                x0_ref = ref.predict_x0(x, k, cache_ref)
            kl = kl + 0.5 * (model.c0[j] / model.post_std[j]) ** 2 * ((x0 - x0_ref) ** 2).mean()
            x = model.c0[j] * x0 + model.ck[j] * x + model.post_std[j] * torch.randn_like(x)
        z = x0[..., :N_GRID]
        surface = z * std + mean + last[i][:, None]
        penalty = penalty_torch(surface).mean()
        reward = penalty if cfg["reward_space"] == "physical" else penalty_torch(z).mean()
        opt.zero_grad(set_to_none=True)
        (reward + cfg["kl_weight"] * kl).backward()
        nn.utils.clip_grad_norm_(tuned, 1.0)
        opt.step()
        history.append((step, penalty.item(), kl.item()))
        if step % 20 == 0:
            log(f"step {step:4d}  penalty {history[-1][1]:.5f}  kl {history[-1][2]:.5f}")
    return model, history


def merge_lora(module: nn.Module) -> nn.Module:
    """Fold every LoRA update into its base layer, giving back a plain network."""
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            with torch.no_grad():
                child.base.weight += child.scale * child.b @ child.a
            setattr(module, name, child.base)
        else:
            merge_lora(child)
    return module
