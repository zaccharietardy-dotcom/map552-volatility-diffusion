"""Numbers quoted in the report that come neither from a model nor from the main tables.

Usage: python scripts/checks.py [--config configs/full.yaml]. Writes results/<name>/checks.csv.
"""

import argparse
import dataclasses

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from voldiff.arbitrage import penalties
from voldiff.bates import DT
from voldiff.data import HISTORY, true_scenarios
from voldiff.hedging import N_DAYS, S0, Backtest
from voldiff.pipeline import Run
from voldiff.surface import bs_price, exact_log_iv


def best_positive_weight(x):
    """Largest t such that weights w_k >= t exist with sum w_k = 1 and sum w_k x_k = 0. t <= 0 or None: arbitrage."""
    n, d = x.shape
    eq = np.zeros((d + 1, n + 1))
    eq[:d, :n], eq[d, :n] = x.T, 1.0
    lower = np.c_[-np.eye(n), np.ones(n)]  # t - w_k <= 0
    r = linprog(np.r_[np.zeros(n), -1.0], lower, np.zeros(n), eq, np.r_[np.zeros(d), 1.0], bounds=[(0, None)] * (n + 1))
    return r.x[-1] if r.status == 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/full.yaml")
    run = Run(ap.parse_args().config)
    train, rows = run.market("train"), []
    add = lambda name, value: rows.append({"check": name, "value": value})

    # 1. Heston alone: how many of the 99 volatilities have no price above rounding error?
    heston = dataclasses.replace(run.p, lam=0.0)
    for q in (0.01, 0.5, 0.99):
        v = np.quantile(train.v, q)
        add(f"volatilities missing without jumps, variance at its {q:.0%} quantile", np.isnan(exact_log_iv(np.array([v]), heston)).sum())

    # 2. How well does one noisy surface locate ln V? Standard error of the least-squares estimate.
    v = train.v[::50]
    slope = (run.smap(v * 1.01) - run.smap(v * 0.99)) / np.log(1.01 / 0.99)
    add("standard error of ln V given one noisy surface, median", np.median(run.noise / np.sqrt((slope**2).sum(1))))
    add("standard deviation of the daily move of ln V", np.diff(np.log(train.v)).std())

    # 3. Clean surfaces: largest penalty over the training path
    add("largest arbitrage penalty on clean training surfaces", max(x.max() for x in penalties(train.clean).values()))

    # 4. Largest daily falls, as log-returns
    for name in ("train", "val", *(f"test{i}" for i in range(run.cfg["data"]["test_paths"]))):
        add(f"smallest daily log-return, {name}", run.market(name).ret.min())

    # 5. How often do 100 scenarios of the TRUE law contain a one-day arbitrage in the 8 instruments?
    mk, rng, found = run.market("test0"), np.random.default_rng(8000), []
    starts = np.arange(HISTORY, len(mk.ret) - N_DAYS, N_DAYS)
    bt = Backtest(mk.ret, mk.v, mk.noisy, starts, run.p, run.noise, m0s=(1.25,))
    for j in (0, 10):
        ret, log_iv, _ = true_scenarios(mk.v[bt.days[:, j]], 100, rng, run.noise, run.p, run.smap)
        _, x, _ = bt.split(*bt.changes(j, ret, log_iv))
        for one in x:
            t = best_positive_weight(one / one.std(0))
            found.append(t is None or t < 1e-9)
    add(f"share of dates with an arbitrage among 100 true scenarios ({len(found)} dates)", np.mean(found))

    # 6. How concentrated are the errors?
    draws = [m + k for m in ("historical", "pca-var", "oracle") for k in ("", "_1", "_2")]
    for m in ["delta", "delta-vega", *(m for m in draws if (run.dir / f"hedge_{m}.npz").exists())]:
        with np.load(run.dir / f"hedge_{m}.npz") as z:
            e = z["cumulative"]
        sq = (e**2).sum((1, 2))
        tail = e <= np.quantile(e, 0.01)
        add(f"share of the squared error in the worst episode, {m}", sq.max() / sq.sum())
        add(f"episodes in the worst 1 % of errors, {m}", tail.any((1, 2)).sum())

    # 7. Section 5: a drift of one point of the index hardly moves the hedge ratio. Straddle m0 = 0.9, index as only
    # hedge, two scenarios of -30 and +30 points, volatility 20 %, 20 days left tomorrow.
    straddle = lambda s: s * sum(bs_price(0.9 * S0 / s, 20 * DT, 0.2, call) for call in (True, False))
    for drift in (0, 1):
        add(f"hedge ratio, two scenarios, drift of {drift} point", (straddle(S0 + 30 + drift) - straddle(S0 - 30 + drift)) / 60)

    # 8. Average move of the index announced by the scenarios, per date, in points: mean absolute value over the dates
    names = [f.stem.removeprefix("scen_").removesuffix("_0") for f in sorted(run.dir.glob("scen_*_0.npz"))]
    for tag in ("oracle", "pca-var", "historical", *(t for t in names if "_ft-" not in t)):
        d = np.arange(HISTORY, len(mk.ret) - 1, run.cfg["eval"]["law_every"])
        ret = np.asarray(run.scenarios(tag, 0, mk)(d)[0])[:, : run.cfg["sample"]["n"]]
        add(f"average index move of the scenarios (points), {tag}", np.abs(S0 * np.expm1(ret).mean(1)).mean())
        add(f"average index move of the scenarios (daily standard deviations), {tag}", np.abs(ret.mean(1) / ret.std(1)).mean())

    t = pd.DataFrame(rows)
    t.to_csv(run.out / "checks.csv", index=False, float_format="%.5g")
    print(t.to_string())


if __name__ == "__main__":
    main()
