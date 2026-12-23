import numpy as np
import pytest
from scipy.stats import ncx2

from voldiff.arbitrage import penalties, penalty_torch
from voldiff.bates import DT, BatesParams, otm_prices, price, simulate_step
from voldiff.surface import (
    M_GRID,
    TAU_GRID,
    SurfaceMap,
    bs_otm,
    bs_price,
    exact_log_iv,
    implied_vol,
)

P = BatesParams()


@pytest.fixture(scope="module")
def smap():
    return SurfaceMap(P)


def test_feller():
    assert P.feller > 1


def test_reduces_to_black_scholes():
    p = BatesParams(kappa=1.0, theta=0.04, xi=1e-4, rho=0.0, lam=0.0)
    for tau in (1 / 12, 1.0):
        np.testing.assert_allclose(otm_prices([0.04], tau, M_GRID, p)[0], bs_otm(M_GRID, tau, 0.2), atol=1e-8)


def test_implied_vol_round_trip():
    s = np.full(M_GRID.size, 0.25)
    np.testing.assert_allclose(implied_vol(bs_otm(M_GRID, 0.25, s), M_GRID, 0.25), s, rtol=1e-8)


def test_put_call_parity():
    m = np.array([[0.8, 1.0, 1.2]])
    c, q = price([0.03], 0.1, m, True, P), price([0.03], 0.1, m, False, P)
    np.testing.assert_allclose(c - q, 1 - m, atol=1e-14)
    np.testing.assert_allclose(bs_price(m, 0.1, 0.2, True) - bs_price(m, 0.1, 0.2, False), 1 - m, atol=1e-14)


def test_fourier_matches_monte_carlo():
    rng = np.random.default_rng(0)
    n, days, v0 = 200_000, 21, 0.03
    x, v = np.zeros(n), np.full(n, v0)
    for _ in range(days):
        r, v = simulate_step(v, rng, P, substeps=2)
        x += r
    s = np.exp(x)
    assert abs(s.mean() - 1) < 4 * s.std() / n**0.5
    m = np.array([0.9, 0.95, 1.0, 1.05])
    pay = np.where(m >= 1, np.maximum(s[:, None] - m, 0), np.maximum(m - s[:, None], 0))
    z = (pay.mean(0) - otm_prices([v0], days * DT, m, P)[0]) / (pay.std(0) / n**0.5)
    assert np.abs(z).max() < 4


def test_variance_transition_is_exact():
    v0, n = 0.05, 200_000
    _, v = simulate_step(np.full(n, v0), np.random.default_rng(1), P)
    c = P.xi**2 * (1 - np.exp(-P.kappa * DT)) / (4 * P.kappa)
    law = ncx2(4 * P.kappa * P.theta / P.xi**2, v0 * np.exp(-P.kappa * DT) / c, scale=c)
    q = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
    np.testing.assert_allclose(law.cdf(np.quantile(v, q)), q, atol=0.005)


def test_option_prices_are_martingales():
    """E[C_{t+1}(K, T)] = C_t(K, T): the dynamic no-arbitrage relation used later on."""
    rng, n, v0, tau = np.random.default_rng(2), 40_000, 0.03, 21 * DT
    k = np.array([0.9, 1.0, 1.1])
    r, v1 = simulate_step(np.full(n, v0), rng, P)
    nxt = np.exp(r)[:, None] * price(v1, tau - DT, k / np.exp(r)[:, None], True, P)
    z = (nxt.mean(0) - price([v0], tau, k[None], True, P)[0]) / (nxt.std(0) / n**0.5)
    assert np.abs(z).max() < 4


def test_surface_map_is_accurate(smap):
    v = np.exp(np.random.default_rng(3).uniform(np.log(1e-3), np.log(0.5), 40))
    assert np.isfinite(smap.table).all()
    assert np.abs(smap(v) - exact_log_iv(v, P)).max() < 1e-3


def test_clean_surfaces_have_no_arbitrage(smap):
    pen = penalties(smap(np.array([0.002, 0.01, 0.03, 0.1, 0.4])))
    for name, x in pen.items():
        assert x.max() == 0, name


def test_penalties_detect_each_violation(smap):
    import torch

    base = smap(np.array([0.03]))[0].reshape(TAU_GRID.size, M_GRID.size)
    cal, bf, cs = base.copy(), base.copy(), base.copy()
    cs[6, 6] += 1.0  # a call more expensive than the one with a lower strike
    cal[4, 5] -= 0.5
    bf[4, 5] += 0.3
    pen = penalties(np.stack([base, cal, bf, cs]).reshape(4, -1))
    assert pen["l1"][1] > 0 and pen["l3"][2] > 0 and pen["l2"][3] > 0
    total = pen["l1"] + pen["l2"] + pen["l3"]
    got = penalty_torch(torch.tensor(np.stack([base, cal, bf, cs]).reshape(4, -1))).numpy()
    np.testing.assert_allclose(got, total, atol=1e-10)
