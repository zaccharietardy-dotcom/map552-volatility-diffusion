"""Synthetic datasets: simulated paths, clean and noisy surfaces, 22-day windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bates import BatesParams, simulate_path, simulate_step
from .surface import N_GRID, SurfaceMap

HISTORY = 21  # days of conditioning history, as in the paper
STATE_DIM = 2 * N_GRID  # log-IV channel and broadcast log-return channel


@dataclass
class Market:
    """One simulated path. Day 0 has a zero return by convention."""

    ret: np.ndarray  # (T,) daily log return
    v: np.ndarray  # (T,) latent variance, never shown to the models
    clean: np.ndarray  # (T, 99) exact log implied volatilities
    noisy: np.ndarray  # (T, 99) observed surfaces = clean + quote noise


def make_market(n_days: int, seed: int, noise: float, p: BatesParams, smap: SurfaceMap) -> Market:
    """noise is the standard deviation of the quote error on log-IV: 0.02 is 2% of the vol."""
    rng = np.random.default_rng(seed)
    ret, v = simulate_path(n_days, rng, p)
    clean = smap(v)
    noisy = clean + noise * rng.standard_normal(clean.shape)
    return Market(ret, v, clean, noisy)


def true_scenarios(v_t, n: int, rng, noise: float, p: BatesParams, smap: SurfaceMap):
    """Draws from the true next-day law given v_t. Returns log returns, log-IV and variance.

    With noise > 0 this is the law of the observed (noisy) surface, i.e. what a perfect
    generator trained on noisy data should produce.
    """
    v0 = np.repeat(np.atleast_1d(v_t)[:, None], n, axis=1)
    r, v1 = simulate_step(v0, rng, p)
    x = smap(v1)
    if noise > 0:
        x = x + noise * rng.standard_normal(x.shape)
    return r, x, v1


def to_state(ret, log_iv) -> np.ndarray:
    """Stack log-IV and the return broadcast on the grid, as the paper does."""
    r = np.broadcast_to(np.asarray(ret)[..., None], log_iv.shape)
    return np.concatenate([log_iv, r], axis=-1).astype(np.float32)


def from_state(x):
    """Inverse of to_state: the generated return is the average of its 99 copies."""
    x = np.asarray(x, dtype=float)
    return x[..., N_GRID:].mean(-1), x[..., :N_GRID]


@dataclass
class Scaler:
    """Per-feature standardisation, fitted on the training path only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x):
        return cls(x.mean(0), x.std(0))

    def transform(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse(self, z):
        return np.asarray(z, dtype=float) * self.std + self.mean


@dataclass
class Target:
    """What the network generates: tomorrow's state (levels) or its change since today (moves).

    Both describe the same conditional law, since today's surface is part of the history. With
    moves the network does not have to reproduce today's level, which it reads through noise.
    The return is generated as it is in both cases.
    """

    moves: bool
    scaler: Scaler

    @classmethod
    def fit(cls, x, moves: bool):
        """x: consecutive states (T, 198) of the training path."""
        return cls(moves, Scaler.fit(x[1:] - cls._anchor(x[:-1], moves)))

    @staticmethod
    def _anchor(today, moves: bool):
        out = np.zeros_like(today)
        if moves:
            out[..., :N_GRID] = today[..., :N_GRID]
        return out

    def anchor(self, today):
        return self._anchor(today, self.moves)

    def encode(self, tomorrow, today):
        return self.scaler.transform(tomorrow - self.anchor(today))

    def decode(self, z, today):
        return self.scaler.inverse(z) + self.anchor(today)


def windows(z: np.ndarray, history: int = HISTORY):
    """Overlapping windows. Returns (past, target) of shapes (n, 21, d) and (n, d)."""
    idx = np.arange(len(z) - history)[:, None] + np.arange(history)
    return z[idx], z[history:]
