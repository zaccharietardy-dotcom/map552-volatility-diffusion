"""E1. Check the loss and the samplers on a conditional law with a known score.

The past is an AR(1) path c. Tomorrow is a two-point Gaussian mixture whose centre moves
with the last value of the path: x | c ~ 1/2 N(c/2 - 1, 0.3^2) + 1/2 N(c/2 + 1, 0.3^2).
Usage: python scripts/toy.py [VARIANT ...]   (default: all four)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from voldiff.diffusion import Diffusion, lr_at
from voldiff.metrics import w1
from voldiff.model import Denoiser

SD, OUT = 0.3, Path("results/toy")
VARIANTS = {"v, s=0.008": ("v", 0.008), "x0, s=0.008": ("x0", 0.008), "v, s=10": ("v", 10.0), "x0, s=10": ("x0", 10.0)}


def past_paths(n, rng, h=21):
    c = np.zeros((n, h))
    c[:, 0] = rng.standard_normal(n)
    for t in range(1, h):
        c[:, t] = 0.9 * c[:, t - 1] + np.sqrt(1 - 0.81) * rng.standard_normal(n)
    return torch.tensor(c[..., None], dtype=torch.float32)


def draw(last, n, rng):
    sign = rng.choice([-1.0, 1.0], (len(last), n))
    return last[:, None] / 2 + sign + SD * rng.standard_normal((len(last), n))


def true_score(x, abar, last):
    """Score of the noised mixture: each component stays Gaussian under the forward chain."""
    a, var = np.sqrt(abar), abar * SD**2 + 1 - abar
    mu = np.stack([a * (last / 2 - 1), a * (last / 2 + 1)])
    logw = -((x[None] - mu) ** 2) / (2 * var)
    w = np.exp(logw - logw.max(0))
    w /= w.sum(0)
    return (w * (mu - x[None])).sum(0) / var


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or VARIANTS:
        param, s = VARIANTS[name]
        rng = np.random.default_rng(0)
        torch.manual_seed(0)
        diff = Diffusion(Denoiser(1, 21, 48, 2, 4, 2, 0.0), 200, s, param)
        opt, steps = torch.optim.AdamW(diff.parameters(), lr=2e-3), 2500
        for i in range(steps):
            c = past_paths(256, rng)
            x = torch.tensor(draw(c[:, -1, 0].numpy(), 1, rng), dtype=torch.float32)
            opt.param_groups[0]["lr"] = lr_at(i, steps, 2e-3)
            loss = diff.loss(c, x, 8)
            opt.zero_grad()
            loss.backward()
            opt.step()
        diff.eval()
        rows, c = [], past_paths(400, rng)
        last = c[:, -1, 0].numpy()
        with torch.no_grad():
            cache = diff.net.encode(c)
            for k in (0, 2, 5, 10, 20, 40, 80, 120, 160, 190):
                abar = float(diff.abar[k])
                x0 = draw(last, 50, rng)
                xt = np.sqrt(abar) * x0 + np.sqrt(1 - abar) * rng.standard_normal(x0.shape)
                kk = torch.full(xt.shape, k)
                hat = diff.predict_x0(torch.tensor(xt[..., None], dtype=torch.float32), kk, cache)[..., 0].numpy()
                score = (np.sqrt(abar) * hat - xt) / (1 - abar)
                ref = true_score(xt, abar, np.broadcast_to(last[:, None], xt.shape))
                rel = np.sqrt(((score - ref) ** 2).mean() / (ref**2).mean())
                rows.append({"variant": name, "sigma": np.sqrt(1 - abar), "relative_score_error": rel})
            two = past_paths(2, rng)
            two = two - two[:, -1:] + torch.tensor([-1.5, 1.5]).view(2, 1, 1)
            gen = diff.sample(c, 1000)[..., 0].numpy()
            dens = diff.sample(two, 5000)[..., 0].numpy()
        truth, again = draw(last, 1000, rng), draw(last, 1000, rng)
        tag = name.replace(", s=", "_")
        pd.DataFrame(rows).to_csv(OUT / f"score_{tag}.csv", index=False)
        res = {"variant": name, "w1": w1(gen, truth).mean(), "w1_noise_floor": w1(again, truth).mean(),
               "std_within_mode": np.mean([np.std(g - m / 2 - np.sign(g - m / 2)) for g, m in zip(gen, last)])}
        pd.DataFrame([res]).to_csv(OUT / f"summary_{tag}.csv", index=False)
        np.save(OUT / f"density_{tag}.npy", dens.astype(np.float32))
        print({k: v if isinstance(v, str) else round(float(v), 4) for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    main()
