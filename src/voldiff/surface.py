"""Black-Scholes prices, implied volatilities and the surface grid of the paper."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtr

from .bates import BatesParams, otm_prices

M_GRID = np.array([0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4])
TAU_GRID = np.array([1 / 252, 1 / 52, 2 / 52, 1 / 12, 1 / 6, 1 / 4, 1 / 2, 3 / 4, 1.0])
N_TAU, N_M = TAU_GRID.size, M_GRID.size
N_GRID = N_TAU * N_M  # 99 points; flat order is tau first, then moneyness
SHAPE = (N_TAU, N_M)


def bs_otm(m, tau, sigma):
    """OTM Black-Scholes price / S with zero rate: put for m < 1, call for m >= 1."""
    q = sigma * np.sqrt(tau)
    d1 = -np.log(m) / q + 0.5 * q
    d2 = d1 - q
    return np.where(m >= 1, ndtr(d1) - m * ndtr(d2), m * ndtr(-d2) - ndtr(-d1))


def bs_price(m, tau, sigma, is_call):
    """Black-Scholes price / S with zero rate. tau <= 0 gives the payoff."""
    m, tau, sigma, is_call = np.broadcast_arrays(m, tau, sigma, is_call)
    payoff = np.where(is_call, np.maximum(1 - m, 0), np.maximum(m - 1, 0))
    t = np.where(tau > 0, tau, 1.0)
    parity = np.where(is_call == (m >= 1), 0.0, np.where(is_call, 1 - m, m - 1))
    return np.where(tau > 0, bs_otm(m, t, sigma) + parity, payoff)


def bs_delta_vega(m, tau, sigma, is_call):
    """Delta, and vega / S (derivative of price / S with respect to sigma)."""
    q = sigma * np.sqrt(tau)
    d1 = -np.log(m) / q + 0.5 * q
    vega = np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) * np.sqrt(tau)
    return ndtr(d1) - np.where(is_call, 0.0, 1.0), vega


def implied_vol(otm, m, tau, n_iter: int = 60):
    """Implied volatility from OTM prices / S, by bisection on sigma in [1e-3, 5]."""
    otm, m, tau = np.broadcast_arrays(otm, m, tau)
    lo, hi = np.full(otm.shape, 1e-3), np.full(otm.shape, 5.0)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        below = bs_otm(m, tau, mid) < otm
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    bad = (otm <= 0) | (lo <= 1e-3) | (hi >= 5.0)
    return np.where(bad, np.nan, 0.5 * (lo + hi))


class SurfaceMap:
    """Exact Bates surface as a function of the variance: v -> 99 log implied volatilities.

    The surface depends on the market state only through v, so we tabulate it once and
    interpolate with cubic splines in ln v. Variances under 5e-4 (about one day in 22,000) are
    clipped: the one-day m = 1.4 price falls below what double precision can resolve there.
    """

    def __init__(self, p: BatesParams, n_nodes: int = 240, v_min: float = 5e-4, v_max: float = 1.0):
        self.params = p
        self.log_v = np.linspace(np.log(v_min), np.log(v_max), n_nodes)
        self.table = exact_log_iv(np.exp(self.log_v), p)
        self._spline = CubicSpline(self.log_v, self.table, axis=0)

    def __call__(self, v):
        x = np.clip(np.log(np.asarray(v, dtype=float)), self.log_v[0], self.log_v[-1])
        return self._spline(x)


def exact_log_iv(v, p: BatesParams) -> np.ndarray:
    """Log implied volatilities on the grid, shape (n, 99), from Fourier prices."""
    v = np.atleast_1d(v)
    out = np.empty((v.size, N_TAU, N_M))
    for j, tau in enumerate(TAU_GRID):
        out[:, j] = np.log(implied_vol(otm_prices(v, tau, M_GRID, p), M_GRID, tau))
    return out.reshape(v.size, N_GRID)


def interp_vol(log_iv, m, tau: float):
    """Bilinear interpolation of implied volatility at one maturity, as in the paper's code.

    log_iv: (n, 99), m: (n, k). Outside the grid we extrapolate linearly from the edge cell.
    """
    iv = np.exp(np.asarray(log_iv)).reshape(-1, N_TAU, N_M)
    j = int(np.clip(np.searchsorted(TAU_GRID, tau) - 1, 0, N_TAU - 2))
    wt = (tau - TAU_GRID[j]) / (TAU_GRID[j + 1] - TAU_GRID[j])
    row = (1 - wt) * iv[:, j] + wt * iv[:, j + 1]
    i = np.clip(np.searchsorted(M_GRID, m) - 1, 0, N_M - 2)
    wm = (m - M_GRID[i]) / (M_GRID[i + 1] - M_GRID[i])
    n = np.arange(iv.shape[0])[:, None]
    return np.maximum((1 - wm) * row[n, i] + wm * row[n, i + 1], 1e-3)
