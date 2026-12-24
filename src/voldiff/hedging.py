"""Data-driven hedging of a one-month straddle, equation (12) of the paper.

All episodes last 21 trading days and are solved in parallel. Prices are in index points
for an index worth 3,000 at the start of each episode.
"""

from __future__ import annotations

import warnings

import numpy as np

from .bates import DT, BatesParams, price
from .reweight import entropic_weights
from .surface import bs_delta_vega, bs_price, interp_vol

S0 = 3000.0
N_DAYS = 21
M0S = (0.75, 0.8, 0.9, 1.1, 1.2, 1.25)
HEDGE_K = np.array([0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.1])
HEDGE_CALL = np.array([False, False, False, True, True, True, True])
MIN_MOVE = 0.01  # points: smaller scenario moves are treated as no move at all
ALPHAS = np.round(np.arange(0.01, 0.201, 0.01), 2)


def half_spread(p):
    """Synthetic half bid-ask spread in points: 0.05 plus 0.5% of the option price."""
    return 0.05 + 0.005 * p


def _optimal(theta, sign, g, q, half, live, tol):
    """Optimality conditions of the LASSO for a candidate with the given signs."""
    r = q - np.einsum("bde,be->bd", g, theta)
    bad = np.where(sign != 0, np.abs(r - half * sign), np.maximum(np.abs(r) - half, 0))
    return (((bad <= tol) & (theta * sign >= 0)) | ~live).all(1)


def lasso(x, y, w, prev, thresh, n_iter: int = 40000, tol: float = 1e-7, intercept: bool = True):
    """min_{A, phi} sum_k w_k (y_k - A - phi.x_k)^2 + sum_i thresh_i |phi_i - prev_i|.

    With a free A only centred moves matter: a constant added to every price change cannot change phi.
    A drift of the index is not exactly that, since option prices are curved, so an effect remains (scripts/drift.py).
    intercept=False sets A = 0, and the criterion becomes variance plus squared mean.

    Batched coordinate descent. x: (B, N, d), y, w: (B, N), prev, thresh: (B, d).
    """
    mx, my = np.einsum("bn,bnd->bd", w, x), (w * y).sum(1)
    if not intercept:
        mx, my = np.zeros_like(mx), np.zeros_like(my)
    xc, yc = x - mx[:, None], y - my[:, None]
    g = np.einsum("bn,bnd,bne->bde", w, xc, xc)
    q = np.einsum("bn,bnd,bn->bd", w, xc, yc) - np.einsum("bde,be->bd", g, prev)
    diag = np.einsum("bdd->bd", g)
    live = diag > 1e-12
    inv, half = np.where(live, 1 / np.where(live, diag, 1), 0), 0.5 * thresh
    tol_i = tol * np.sqrt(diag * np.maximum((w * yc**2).sum(1), 1e-12)[:, None]) + 1e-14
    theta, todo = np.zeros_like(prev), np.arange(len(prev))
    # Coordinate descent finds the signs. It is slow when hedges are nearly redundant, so every 25 sweeps the
    # linear system of the active set is solved exactly. An answer is accepted only if it satisfies the
    # optimality conditions, whichever way it was obtained.
    for _ in range(n_iter // 25):
        gg, qq, dd, th, iv, t = g[todo], q[todo], diag[todo], half[todo], inv[todo], theta[todo]
        for _ in range(25):
            for i in range(t.shape[1]):
                rho = qq[:, i] - np.einsum("bd,bd->b", gg[:, i], t) + dd[:, i] * t[:, i]
                t[:, i] = np.sign(rho) * np.maximum(np.abs(rho) - th[:, i], 0) * iv[:, i]
        sgn, eye = np.sign(t), np.eye(t.shape[1])
        on = sgn != 0
        a = np.where(on[:, :, None] & on[:, None], gg, 0) + (~on)[:, :, None] * eye
        a += 1e-14 * np.maximum(dd.max(1), 1)[:, None, None] * eye
        exact = np.linalg.solve(a, np.where(on, qq - th * sgn, 0)[..., None])[..., 0]
        good = _optimal(exact, sgn, gg, qq, th, live[todo], tol_i[todo])
        t = np.where(good[:, None], exact, t)
        good |= _optimal(t, sgn, gg, qq, th, live[todo], tol_i[todo])
        theta[todo], todo = t, todo[~good]
        if not len(todo):
            break
    else:
        warnings.warn(f"LASSO: {len(todo)} of {len(prev)} problems stopped before optimality", stacklevel=2)
    phi = prev + theta
    return phi, my - (phi * mx).sum(1)


class Backtest:
    """Straddle episodes on one simulated test path.

    ret, v, observed: the path (T,), (T,), (T, 99). Realised prices are exact Bates prices.
    starts: first day of each episode.
    """

    def __init__(self, ret, v, observed, starts, params: BatesParams, noise: float = 0.0, m0s=M0S):
        self.p, self.obs, self.m0s = params, observed, np.asarray(m0s)
        self.starts, self.noise = np.asarray(starts), noise
        self.days = self.starts[:, None] + np.arange(N_DAYS + 1)  # (E, 22)
        level = np.exp(np.cumsum(np.r_[0.0, ret[1:]]))
        self.x = level[self.days] / level[self.starts][:, None]  # S_t / S_t0
        self.v = v[self.days]
        # Contracts: 7 hedging options, then put and call of each target straddle.
        self.k = np.r_[HEDGE_K, np.repeat(self.m0s, 2)]
        self.call = np.r_[HEDGE_CALL, np.tile([False, True], len(self.m0s))]
        self.market = np.stack(
            [self._exact(self.x[:, j], self.v[:, j], N_DAYS - j) for j in range(N_DAYS + 1)], 1
        )  # (E, 22, C)

    def _exact(self, x, v, days_left):
        m = self.k / x[:, None]
        call = np.broadcast_to(self.call, m.shape)
        return S0 * x[:, None] * price(v, days_left * DT, m, call, self.p)

    def _model(self, x, log_iv, days_left):
        m, tau = self.k / x[:, None], days_left * DT
        vol = interp_vol(log_iv, m, tau) if days_left > 0 else 1.0
        return S0 * x[:, None] * bs_price(m, tau, vol, self.call)

    def changes(self, j, ret, second, exact: bool = False):
        """Scenario price changes over day j -> j+1. Returns contracts (E, N, C), index (E, N).

        second is the scenario log-IV (E, N, 99), or the variance (E, N) if exact is True.
        """
        e, n = ret.shape
        x1, left = (self.x[:, j, None] * np.exp(ret)).ravel(), N_DAYS - j - 1
        if exact:
            now, nxt = self.market[:, j], self._exact(x1, second.ravel(), left)
        else:
            now = self._model(self.x[:, j], self.obs[self.days[:, j]], N_DAYS - j)
            nxt = self._model(x1, second.reshape(e * n, -1), left)
        ds = S0 * self.x[:, j, None] * (np.exp(ret) - 1)
        return nxt.reshape(e, n, -1) - now[:, None], ds

    def split(self, contracts, index):
        """Regroup (E, ..., C) contracts and (E, ...) index into target and hedge arrays.

        Output is (E * M, ...). A hedge identical to a target leg is removed (set to zero).
        """
        h = np.concatenate([contracts[..., :7], index[..., None]], -1)
        tgt = contracts[..., 7:].reshape(*contracts.shape[:-1], len(self.m0s), 2).sum(-1)
        tgt = np.moveaxis(tgt, -1, 1).reshape(-1, *contracts.shape[1:-1])
        h = np.repeat(h, len(self.m0s), axis=0)
        same = np.tile(np.isclose(self.m0s[:, None], HEDGE_K[None]), (len(self.starts), 1))
        same = np.c_[same, np.zeros(len(same), bool)]
        h = np.where(same.reshape(len(same), *([1] * (h.ndim - 2)), 8), 0.0, h)
        return tgt, h, same

    def run_generator(self, scenarios, exact: bool = False, n: int = 100, eta: float | None = None, intercept: bool = True):
        """Hedge with scenarios(day_index) -> (ret, second), 2n draws per date.

        The first n draws fit the hedge. The other n choose alpha by AIC on the first day,
        after which alpha is kept for the whole episode (as in the paper's code).
        eta switches on the reweighting of scenarios towards zero one-day drift.
        """
        b = len(self.starts) * len(self.m0s)
        phi, alpha = np.zeros((b, 8)), None
        hist = {"phi": [], "a": [], "defect": [], "ess": []}
        v0, _, _ = self.split(self.market[:, 0], self.x[:, 0] * S0)
        for j in range(N_DAYS):
            ret, second = scenarios(self.days[:, j])
            y, h, same = self.split(*self.changes(j, ret, second, exact))
            _, hp, _ = self.split(self.market[:, j], self.x[:, j] * S0)
            cost = np.c_[half_spread(hp[:, :7]), np.zeros(b)]
            err = np.c_[np.repeat(self._quote_error(j), len(self.m0s), 0), np.zeros(b)]
            fit_w = self._weights(h[:, :n], eta, err)
            if j == 0:
                alpha = self._aic(h, y, fit_w, self._weights(h[:, n:], eta, err), cost, v0, n, intercept)
            phi, a = lasso(h[:, :n], y[:, :n], fit_w, phi, (alpha * v0)[:, None] * cost, intercept=intercept)
            phi = np.where(same, 0.0, phi)
            hist["phi"].append(phi)
            hist["a"].append(a)
            sd = np.maximum(h[:, :n].std(1), MIN_MOVE)
            m = np.einsum("bn,bnd->bd", fit_w, h[:, :n]) / sd
            # Mean absolute drift in daily standard deviations, over the index and the options worth more
            # than one point. The true drift is zero, but its estimate on n scenarios is not: always
            # compare with the value obtained for the true law.
            live = np.c_[(hp[:, :7] > 1) & ~same[:, :7], np.ones(b, bool)]
            hist["defect"].append((np.abs(m) * live).sum(1) / live.sum(1))
            hist["ess"].append(1 / (fit_w**2).sum(1) / n)
        out = {k: np.stack(x, 1) for k, x in hist.items()}
        return self.evaluate(out["phi"], out["a"]) | {"defect": out["defect"], "ess": out["ess"], "alpha": alpha}

    def _quote_error(self, j):
        """Price error of today's hedging options caused by the noise on quoted volatility.

        Upper bound: interpolation averages 2 or 4 quotes, which reduces the error by up to a half.
        """
        x, tau = self.x[:, j, None], (N_DAYS - j) * DT
        m = HEDGE_K / x
        vol = interp_vol(self.obs[self.days[:, j]], m, tau)
        return self.noise * vol * bs_delta_vega(m, tau, vol, HEDGE_CALL)[1] * S0 * x

    @staticmethod
    def _weights(h, eta, err):
        if eta is None:
            return np.full(h.shape[:2], 1 / h.shape[1])
        return entropic_weights(h, eta, err, MIN_MOVE)[0]

    @staticmethod
    def _aic(h, y, w, w_val, cost, v0, n, intercept=True):
        best, choice = np.full(len(y), np.inf), np.full(len(y), ALPHAS[0])
        for al in ALPHAS:
            phi, a = lasso(h[:, :n], y[:, :n], w, np.zeros((len(y), 8)), (al * v0)[:, None] * cost, intercept=intercept)
            res = y[:, n:] - a[:, None] - np.einsum("bnd,bd->bn", h[:, n:], phi)
            aic = n * np.log((w_val * res**2).sum(1)) + 2 * (intercept + (np.abs(phi) > 1e-8).sum(1))
            choice, best = np.where(aic < best, al, choice), np.minimum(aic, best)
        return choice

    def run_greeks(self, vega: bool):
        """Black-Scholes delta, or delta-vega with the at-the-money call, at market vols."""
        from .surface import implied_vol

        phis, prev = [], 0.0
        for j in range(N_DAYS):
            tau, x = (N_DAYS - j) * DT, self.x[:, j]
            m = self.k / x[:, None]
            otm = np.where(self.call == (m >= 1), 0, np.where(self.call, 1 - m, m - 1))
            iv = implied_vol(self.market[:, j] / (S0 * x[:, None]) - otm, m, tau)
            # A price below double precision means no measurable volatility: use the ATM one.
            iv = np.where(np.isnan(iv), iv[:, [3]], iv)
            delta, veg = bs_delta_vega(m, tau, iv, self.call)
            tgt_d = delta[:, 7:].reshape(len(x), -1, 2).sum(-1).ravel()
            tgt_v = veg[:, 7:].reshape(len(x), -1, 2).sum(-1).ravel()
            phi = np.zeros((len(tgt_d), 8))
            if vega:
                ratio = tgt_v / np.maximum(np.repeat(veg[:, 3], len(self.m0s)), 1e-12)
                ratio = np.where(np.abs(ratio) > 10, prev, ratio)  # freeze, as in the paper's code
                phi[:, 3], prev = ratio, ratio
            phi[:, 7] = tgt_d - phi[:, 3] * np.repeat(delta[:, 3], len(self.m0s))
            phis.append(phi)
        return self.evaluate(np.stack(phis, 1), np.zeros((len(phi), N_DAYS)))

    def run_unhedged(self):
        b = len(self.starts) * len(self.m0s)
        return self.evaluate(np.zeros((b, N_DAYS, 8)), np.zeros((b, N_DAYS)))

    def evaluate(self, phi, a):
        """Realised errors, each of shape (E * M, 21).

        daily: dV - A - phi.dH, the error written in the paper.
        cumulative: V_t - Pi_t with a self-financing portfolio net of costs, the error
        computed by the paper's code. Costs enter with a plus sign, so in the lower tail,
        which the VaR of the authors' code reads, higher costs look like a gain.
        worst: |V_t - Pi_t before costs| + costs, the loss of the less lucky of the two
        sides (short or long the straddle), each paying the costs.
        """
        v, h, _ = self.split(self.market, self.x * S0)
        dv, dh = np.diff(v, axis=1), np.diff(h, axis=1)
        cost = np.concatenate([half_spread(h[..., :7]), np.zeros((*h.shape[:2], 1))], -1)[:, :-1]
        trade = np.abs(np.diff(phi, axis=1, prepend=0))
        fees = (cost * trade).sum(-1)
        gain = (phi * dh).sum(-1)
        return {
            "daily": dv - a - gain,
            "cumulative": np.cumsum(dv - gain + fees, 1),
            "worst": np.abs(np.cumsum(dv - gain, 1)) + np.cumsum(fees, 1),
            "fees": fees.sum(1),
            "n_inst": (np.abs(phi) > 1e-6).sum(-1),
        }
