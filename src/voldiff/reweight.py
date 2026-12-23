"""Dynamic no-arbitrage by entropic reweighting of generated scenarios (our extension).

For price changes x_k of the hedging instruments under scenario k, we solve

    min_w  KL(w || 1/N) + sum_i (sum_k w_k x_ki)^2 / (2 eta_i).

The minimiser is w_k proportional to exp(l . x_k), where l minimises the convex dual
F(l) = log mean_k exp(l . x_k) + sum_i eta_i l_i^2 / 2. As eta -> 0 strictly positive weights
with zero mean change exist iff there is no one-period arbitrage on the scenarios (finite
fundamental theorem of asset pricing). eta_i is the tolerance of constraint i: today's
price is only known up to quote error, so its mean change need not be exactly zero.
"""

from __future__ import annotations

import numpy as np


def entropic_weights(x, eta: float, quote_error=0.0, floor: float = 0.0, n_iter: int = 60, tol: float = 1e-10):
    """x: (B, N, d) price changes. Returns weights (B, N) and dual variables (B, d).

    quote_error: (B, d) or scalar, standard error of today's prices, in price units.
    Each instrument is scaled by its standard deviation s, so the tolerance has no unit:
    eta_i = eta + (quote_error_i / s_i)^2, with eta covering the sampling error. Instruments
    whose price moves less than floor are scaled by floor: a worthless option must not
    impose a constraint made of rounding errors.
    """
    b, _n, d = x.shape
    s = np.maximum(x.std(1, keepdims=True), floor)
    z = x / np.where(s > 0, s, 1.0)
    lam = np.zeros((b, d))
    tol_i = eta + (np.broadcast_to(quote_error, (b, d)) / np.where(s > 0, s, 1.0)[:, 0]) ** 2

    def dual(l_):
        a = np.einsum("bnd,bd->bn", z, l_)
        top = a.max(1, keepdims=True)
        e = np.exp(a - top)
        val = np.log(e.mean(1)) + top[:, 0] + 0.5 * (tol_i * l_**2).sum(1)
        return val, e / e.sum(1, keepdims=True)

    val, w = dual(lam)
    for _ in range(n_iter):
        mean = np.einsum("bn,bnd->bd", w, z)
        grad = mean + tol_i * lam
        if np.abs(grad).max() < tol:
            break
        c = z - mean[:, None]
        hess = np.einsum("bn,bnd,bne->bde", w, c, c) + tol_i[:, :, None] * np.eye(d)
        step = np.linalg.solve(hess, grad[..., None])[..., 0]
        slope, t = (grad * step).sum(1), np.ones(b)
        for _ in range(40):  # backtracking line search, one step size per problem
            new_val, new_w = dual(lam - t[:, None] * step)
            bad = new_val > val - 1e-4 * t * slope + 1e-14
            if not bad.any():
                break
            t = np.where(bad, 0.5 * t, t)
        ok = ~bad
        lam = np.where(ok[:, None], lam - t[:, None] * step, lam)
        val, w = np.where(ok, new_val, val), np.where(ok[:, None], new_w, w)
        if not ok.any():
            break
    return w, lam
