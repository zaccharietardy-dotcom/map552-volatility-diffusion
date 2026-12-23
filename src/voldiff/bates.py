"""Synthetic market: the Bates model (Heston stochastic variance plus lognormal jumps).

Under the pricing measure Q, with zero rate and dividend,

    dS/S- = sqrt(v) dW + (e^J - 1) dN - lam * kbar dt,   J ~ N(mu_j, sigma_j^2)
    dv    = kappa (theta - v) dt + xi sqrt(v) dB,        d<W, B> = rho dt

We take P = Q (no risk premium). Every option price is then a martingale, so the true
one-day-ahead conditional law and the true dynamic no-arbitrage relations are both known.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DT = 1.0 / 252.0
_GL_X, _GL_W = np.polynomial.legendre.leggauss(1200)


@dataclass(frozen=True)
class BatesParams:
    kappa: float = 5.0
    theta: float = 0.03
    xi: float = 0.33
    rho: float = -0.7
    lam: float = 0.5
    mu_j: float = -0.08
    sigma_j: float = 0.08

    @property
    def feller(self) -> float:
        """2 kappa theta / xi^2. Above 1 the variance never reaches zero."""
        return 2 * self.kappa * self.theta / self.xi**2

    @property
    def kbar(self) -> float:
        return float(np.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0)


def log_cf_coefficients(u, tau: float, p: BatesParams):
    """Return (A, D) such that E[exp(iu ln(S_T/S_t)) | v_t = v] = exp(A(u) + D(u) v)."""
    u = np.asarray(u, dtype=complex)
    b = p.kappa - p.rho * p.xi * 1j * u
    d = np.sqrt(b * b + p.xi**2 * (u * u + 1j * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * tau)
    a_heston = p.kappa * p.theta / p.xi**2 * ((b - d) * tau - 2 * np.log((1 - g * e) / (1 - g)))
    big_d = (b - d) / p.xi**2 * (1 - e) / (1 - g * e)
    jump = p.lam * tau * (np.exp(1j * u * p.mu_j - 0.5 * p.sigma_j**2 * u * u) - 1 - 1j * u * p.kbar)
    return a_heston + jump, big_d


def otm_prices(v, tau: float, m, p: BatesParams, chunk: int = 2_000_000) -> np.ndarray:
    """Out-of-the-money price / S: put for m < 1, call for m >= 1 (damped Fourier inversion).

    v has shape (n,), m has shape (n, k) or (k,). Working with OTM prices keeps relative
    accuracy in the wings, where an in-the-money call would lose it by cancellation.
    """
    v = np.atleast_1d(np.asarray(v, dtype=float))
    m = np.broadcast_to(np.atleast_2d(np.asarray(m, dtype=float)), (v.size, np.shape(m)[-1]))
    out = np.empty(m.shape)
    upper = min(4000.0, 40.0 / np.sqrt(max(float(v.min()), 2e-3) * tau))
    # Quadratic change of variable: more nodes near u = 0, where the integrand varies most.
    x = 0.5 * (_GL_X + 1.0)
    u, w = upper * x**2, _GL_W * upper * x
    rows, cols = np.indices(m.shape)
    for alpha, mask in ((-3.0, m < 1.0), (2.0, m >= 1.0)):
        if not mask.any():
            continue
        a_u, d_u = log_cf_coefficients(u - (alpha + 1) * 1j, tau, p)
        kernel = w * np.exp(a_u) / (alpha**2 + alpha - u**2 + 1j * (2 * alpha + 1) * u)
        r, c = rows[mask], cols[mask]
        logm = np.log(m[r, c])
        res = np.empty(r.size)
        step = max(1, chunk // u.size)
        for s in range(0, r.size, step):
            sl = slice(s, s + step)
            z = np.exp(np.outer(v[r[sl]], d_u) - 1j * np.outer(logm[sl], u))
            res[sl] = np.exp(-alpha * logm[sl]) / np.pi * (z @ kernel).real
        out[r, c] = res
    return out


def price(v, tau: float, m, is_call, p: BatesParams) -> np.ndarray:
    """Call or put price / S, from the OTM price and put-call parity C - P = 1 - m."""
    m = np.asarray(m, dtype=float)
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), m.shape)
    if tau <= 0:
        return np.where(is_call, np.maximum(1 - m, 0), np.maximum(m - 1, 0))
    otm = otm_prices(v, tau, m, p)
    parity = np.where(is_call, 1 - m, m - 1)
    otm_is_call = m >= 1
    return otm + np.where(is_call == otm_is_call, 0.0, parity)


def simulate_step(v, rng: np.random.Generator, p: BatesParams, substeps: int = 8):
    """One trading day. Returns (log return, next variance), same shape as v.

    v is sampled from its exact noncentral chi-square transition on each substep. Given the
    variance path the return is Gaussian (Broadie-Kaya); the only approximation is the
    trapezoidal rule for the integrated variance.
    """
    v0 = np.asarray(v, dtype=float)
    h = DT / substeps
    c = p.xi**2 * (1 - np.exp(-p.kappa * h)) / (4 * p.kappa)
    dof = 4 * p.kappa * p.theta / p.xi**2
    cur, integral = v0, np.zeros_like(v0)
    for _ in range(substeps):
        nxt = c * rng.noncentral_chisquare(dof, cur * np.exp(-p.kappa * h) / c)
        integral = integral + 0.5 * h * (cur + nxt)
        cur = nxt
    stoch = (cur - v0 - p.kappa * p.theta * DT + p.kappa * integral) / p.xi
    n_jumps = rng.poisson(p.lam * DT, size=v0.shape)
    jumps = n_jumps * p.mu_j + np.sqrt(n_jumps) * p.sigma_j * rng.standard_normal(v0.shape)
    log_ret = (
        -0.5 * integral
        + p.rho * stoch
        + np.sqrt((1 - p.rho**2) * integral) * rng.standard_normal(v0.shape)
        + jumps
        - p.lam * p.kbar * DT
    )
    return log_ret, cur


def simulate_path(n_days: int, rng: np.random.Generator, p: BatesParams, v0: float | None = None):
    """Daily path of length n_days + 1. v0 defaults to a draw from the stationary Gamma law."""
    if v0 is None:
        v0 = rng.gamma(p.feller, p.xi**2 / (2 * p.kappa))
    v = np.empty(n_days + 1)
    r = np.zeros(n_days + 1)
    v[0] = v0
    for t in range(n_days):
        ret, nxt = simulate_step(np.array([v[t]]), rng, p)
        r[t + 1], v[t + 1] = ret[0], nxt[0]
    return r, v
