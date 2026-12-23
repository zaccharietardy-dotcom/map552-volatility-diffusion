"""Tracking-error statistics, block-bootstrap intervals and distribution distances."""

from __future__ import annotations

import numpy as np


def error_stats(x) -> dict[str, float]:
    """Same statistics as the paper: VaR_p is minus the p-quantile. We add the upper tail,
    and abs1, the level exceeded in absolute value by 1% of the errors (both tails at once)."""
    x = np.asarray(x).ravel()
    q = np.percentile(x, [5, 2.5, 1, 99])
    return {"mean": x.mean(), "median": np.median(x), "std": x.std(),
            "var5": -q[0], "var2.5": -q[1], "var1": -q[2], "upper1": q[3],
            "abs1": np.percentile(np.abs(x), 99)}


def episode_bootstrap(errors: dict, n_boot: int, rng, stat=error_stats):
    """Percentile intervals, resampling whole episodes jointly for all methods.

    errors[name]: (episodes, ...) arrays. Errors within an episode, and across the six
    straddles that share its path, are dependent, so an episode is the resampling unit.
    """
    n = len(next(iter(errors.values())))
    draws = {k: [] for k in errors}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        for k, x in errors.items():
            draws[k].append(stat(x[i]))
    return {k: {s: np.array([d[s] for d in v]) for s in v[0]} for k, v in draws.items()}


def w1(a, b) -> np.ndarray:
    """One-dimensional Wasserstein-1 distance along the last axis (equal sample sizes)."""
    return np.abs(np.sort(a, -1) - np.sort(b, -1)).mean(-1)


def crps(samples, y) -> np.ndarray:
    """Continuous ranked probability score of an ensemble (last axis) against y. Fair version."""
    s = np.sort(samples, -1)
    n = s.shape[-1]
    spread = (s * (2 * np.arange(1, n + 1) - n - 1)).sum(-1) / (n * (n - 1))
    return np.abs(samples - y[..., None]).mean(-1) - spread


def pit(samples, y) -> np.ndarray:
    """Rank of y in the ensemble, in [0, 1]. Uniform if the forecast law is right."""
    return (samples < y[..., None]).mean(-1)
