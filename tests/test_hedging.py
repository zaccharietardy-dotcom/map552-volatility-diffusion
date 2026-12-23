"""Hedging back-test against a plain loop, solver optimality and bootstrap."""

import numpy as np
import pytest

from voldiff.bates import DT, BatesParams, price
from voldiff.data import make_market, true_scenarios
from voldiff.hedging import HEDGE_CALL, HEDGE_K, M0S, N_DAYS, S0, Backtest, half_spread, lasso
from voldiff.metrics import LOSS_Q, episode_bootstrap, loss_stats
from voldiff.surface import SurfaceMap


@pytest.fixture(scope="module")
def world():
    p = BatesParams()
    smap = SurfaceMap(p)
    mk = make_market(90, 3000, 0.02, p, smap)
    return p, smap, mk, Backtest(mk.ret, mk.v, mk.noisy, np.array([21, 42]), p, 0.02)


def test_accounts_match_a_plain_loop(world):
    p, _, mk, bt = world
    rng = np.random.default_rng(0)
    phi, a = rng.normal(size=(12, N_DAYS, 8)), rng.normal(size=(12, N_DAYS))
    same = bt.split(bt.market[:, 0], bt.x[:, 0] * S0)[2]
    phi = np.where(same[:, None], 0, phi)
    got = bt.evaluate(phi, a)
    for e, q in ((0, 0), (1, 4)):
        s, b = bt.starts[e], 6 * e + q
        index = S0 * np.exp(np.r_[0, np.cumsum(mk.ret[s + 1 : s + N_DAYS + 1])])

        def value(k, call, d, s=s, index=index):
            m = np.array([[k * S0 / index[d]]])
            return index[d] * price(mk.v[s + d : s + d + 1], (N_DAYS - d) * DT, m, np.array([[call]]), p)[0, 0]

        v = [value(M0S[q], True, d) + value(M0S[q], False, d) for d in range(N_DAYS + 1)]
        h = [[*(value(k, c, d) for k, c in zip(HEDGE_K, HEDGE_CALL)), index[d]] for d in range(N_DAYS + 1)]
        wealth, gross, paid, pos = v[0], v[0], 0.0, np.zeros(8)
        for d in range(N_DAYS):
            fee = sum(half_spread(h[d][i]) * abs(phi[b, d, i] - pos[i]) for i in range(7))
            pos, gain = phi[b, d], sum(phi[b, d, i] * (h[d + 1][i] - h[d][i]) for i in range(8))
            wealth, gross, paid = wealth + gain - fee, gross + gain, paid + fee
            np.testing.assert_allclose(got["cumulative"][b, d], v[d + 1] - wealth, atol=1e-8)
            np.testing.assert_allclose(got["worst"][b, d], abs(v[d + 1] - gross) + paid, atol=1e-8)
            np.testing.assert_allclose(got["daily"][b, d], v[d + 1] - v[d] - a[b, d] - gain, atol=1e-8)


def test_solver_is_optimal_on_nearly_redundant_hedges(world):
    p, smap, mk, bt = world
    ret, x, _ = true_scenarios(mk.v[bt.days[:, 3]], 100, np.random.default_rng(1), 0.02, p, smap)
    y, h, _ = bt.split(*bt.changes(3, ret, x))
    w, prev = np.full(y.shape, 0.01), np.zeros((12, 8))
    th = np.repeat(0.05 * half_spread(np.array([[40.0, 60, 70, 80, 70, 60, 40, 0]])), 12, 0)
    for intercept in (True, False):
        phi, a = lasso(h, y, w, prev, th, intercept=intercept)
        obj = lambda f, c: (w * (y - c[:, None] - np.einsum("bnd,bd->bn", h, f)) ** 2).sum(1) + (th * np.abs(f)).sum(1)
        rng, best = np.random.default_rng(2), obj(phi, a)
        for size in (1e-4, 1e-2, 1):
            for _ in range(200):  # the problem is convex: no small step may improve it
                f = phi + size * rng.normal(size=phi.shape)
                c = np.einsum("bn,bn->b", w, y - np.einsum("bnd,bd->bn", h, f)) if intercept else a
                assert (obj(f, c) >= best - 1e-7 * (1 + best)).all()


def test_a_drift_moves_the_hedge_only_without_intercept():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1, 80, 2))
    y, w = x @ np.array([1.0, 0.5]) + 0.2 * rng.normal(size=(1, 80)), np.full((1, 80), 1 / 80)
    solve = lambda x, i: lasso(x, y, w, np.zeros((1, 2)), np.full((1, 2), 0.05), intercept=i)[0]
    np.testing.assert_allclose(solve(x + 1.0, True), solve(x, True), atol=1e-6)
    assert np.abs(solve(x + 1.0, False) - solve(x, False)).max() > 0.1


def test_fast_bootstrap_matches_direct_resampling():
    x = np.random.default_rng(4).exponential(size=(50, 6, 21))
    fast = episode_bootstrap({"m": x}, 300, np.random.default_rng(5), LOSS_Q)["m"]["q95"]
    counts = np.random.default_rng(5).multinomial(50, np.full(50, 0.02), 300)
    direct = [loss_stats(np.repeat(x, c, axis=0))["q95"] for c in counts]
    np.testing.assert_allclose(fast, direct, atol=0.02)
