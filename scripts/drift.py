"""Two controls on the drift of the scenarios, with the TRUE law only (no diffusion model).

1. Quote noise. Scenario price changes start from today's noisy quotes. A quote that is too high is expected to fall
   tomorrow, so all scenarios share a common move. We compare the cost of A = 0 with noisy and with clean quotes.
2. Known drift. We add d times the daily standard deviation to the index return of every scenario, and hedge
   with and without A, with and without reweighting.

Usage: python scripts/drift.py [--config configs/full.yaml]. Writes results/<name>/drift.csv.
The rules are in PROTOCOL.md, change 16.
"""

import argparse

import numpy as np
import pandas as pd

from voldiff.data import HISTORY, true_scenarios
from voldiff.hedging import N_DAYS, Backtest
from voldiff.metrics import LOSS_Q, episode_bootstrap, loss_stats
from voldiff.pipeline import Run

DRIFTS = (0.0, 0.25, 0.5, 1.0)
OPTIONS = {"": (False, True), "+a0": (False, False), "+rw": (True, True), "+a0+rw": (True, False)}  # reweighted, free A
CASES = [("noisy", d, o) for d in DRIFTS for o in OPTIONS] + [("clean", 0.0, ""), ("clean", 0.0, "+a0")]


def name(quotes, d, option):
    return f"{quotes}_{d:g}{option}"


def worst_side_loss(run, quotes, drift, option):
    """Loss (episodes, straddles, days) of the hedge computed with the true law plus a drift."""
    out, n, noise = [], run.cfg["sample"]["n"], run.noise if quotes == "noisy" else 0.0
    reweighted, intercept = OPTIONS[option]
    for i, mk in enumerate(run.tests()):
        starts = np.arange(HISTORY, len(mk.ret) - N_DAYS, N_DAYS)
        rng = np.random.default_rng([4000, i, sum(map(ord, "oracle"))])  # the draws of the reference "oracle"

        def scenarios(day, mk=mk, rng=rng):
            ret, x, _ = true_scenarios(mk.v[day], 2 * n, rng, noise, run.p, run.smap)
            return ret + drift * ret.std(1, keepdims=True), x

        bt = Backtest(mk.ret, mk.v, mk.noisy if quotes == "noisy" else mk.clean, starts, run.p, noise)
        r = bt.run_generator(scenarios, False, n, run.cfg["eval"]["eta"] if reweighted else None, intercept)
        out.append(r["worst"].reshape(len(starts), len(bt.m0s), -1))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/full.yaml")
    run = Run(ap.parse_args().config)
    loss = {name(*c): worst_side_loss(run, *c) for c in CASES}
    with np.load(run.dir / "hedge_oracle.npz") as z:  # same draws, same quotes: must be the reference itself
        assert np.allclose(z["worst"], loss["noisy_0"]), "the case without drift is not the reference 'oracle'"
    boot = episode_bootstrap(loss, run.cfg["eval"]["n_boot_main"], np.random.default_rng(6000), LOSS_Q)
    rows = []
    for quotes, d, option in CASES:
        k = name(quotes, d, option)
        row = {"quotes": quotes, "drift": d, "option": option or "free A", "q95": loss_stats(loss[k])["q95"]}
        row["q95_lo"], row["q95_hi"] = np.percentile(boot[k]["q95"], [2.5, 97.5])
        # paired gaps: to the same option without drift, to the free A, and of the reweighting
        for col, other in (("vs_no_drift", name(quotes, 0.0, option)), ("vs_free_A", name(quotes, d, option.replace("+a0", ""))),
                           ("vs_no_reweighting", name(quotes, d, option.replace("+rw", "")))):
            if other != k:
                row[col] = row["q95"] - loss_stats(loss[other])["q95"]
                row[col + "_lo"], row[col + "_hi"] = np.percentile(boot[k]["q95"] - boot[other]["q95"], [2.5, 97.5])
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(run.out / "drift.csv", index=False, float_format="%.5g")
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
