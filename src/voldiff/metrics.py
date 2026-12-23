"""Tracking-error statistics, episode-bootstrap intervals and distribution distances."""

from __future__ import annotations

import numpy as np

# Quantile levels read on the signed error (paper) and on the worst-side loss (main criterion).
ERROR_Q = {"var5": 0.05, "var2.5": 0.025, "var1": 0.01, "upper1": 0.99}
LOSS_Q = {"q95": 0.95, "q99": 0.99}


def error_stats(x) -> dict[str, float]:
    """Same statistics as the paper: VaR_p is minus the p-quantile. We add the upper tail."""
    x = np.asarray(x).ravel()
    q = {k: np.quantile(x, p) for k, p in ERROR_Q.items()}
    return {"mean": x.mean(), "median": np.median(x), "std": x.std()} | {
        k: -v if k.startswith("var") else v for k, v in q.items()}


def loss_stats(x) -> dict[str, float]:
    """Mean and upper quantiles of a non-negative loss."""
    x = np.asarray(x).ravel()
    return {"mean": x.mean()} | {k: np.quantile(x, p) for k, p in LOSS_Q.items()}


def episode_bootstrap(errors: dict, n_boot: int, rng, levels: dict, chunk: int = 100):
    """Bootstrap draws of quantiles, resampling whole episodes jointly for all methods.

    errors[name]: (episodes, ...) arrays. Errors within an episode, and across the six
    straddles that share its path, are dependent, so an episode is the resampling unit.
    Every value is sorted once. A draw only changes how many times each episode counts.
    Returns {name: {statistic: (n_boot,)}}, with the sign convention of error_stats.
    """
    n = len(next(iter(errors.values())))
    counts = rng.multinomial(n, np.full(n, 1 / n), n_boot).astype(np.int32)
    out = {}
    for name, x in errors.items():
        flat = np.asarray(x).reshape(n, -1)
        order = np.argsort(flat, axis=None)
        values, owner = flat.ravel()[order], np.repeat(np.arange(n), flat.shape[1])[order]
        draws = {k: [] for k in levels}
        for b in range(0, n_boot, chunk):
            rank = counts[b : b + chunk][:, owner].cumsum(1)
            for k, p in levels.items():
                draws[k].append(values[(rank < p * flat.size).sum(1)])
        out[name] = {k: np.concatenate(d) * (-1 if k.startswith("var") else 1) for k, d in draws.items()}
    return out


def w1(a, b) -> np.ndarray:
    """One-dimensional Wasserstein-1 distance along the last axis (equal sample sizes)."""
    return np.abs(np.sort(a, -1) - np.sort(b, -1)).mean(-1)


def crps(samples, y) -> np.ndarray:
    """Continuous ranked probability score of an ensemble (last axis) against y. Fair version."""
    s = np.sort(samples, -1)
    n = s.shape[-1]
    spread = (s * (2 * np.arange(1, n + 1) - n - 1)).sum(-1) / (n * (n - 1))
    return np.abs(samples - y[..., None]).mean(-1) - spread
