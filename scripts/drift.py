"""Two controls on the drift of the scenarios, with the TRUE law only (no diffusion model).

1. Quote noise. Scenario price changes start from today's noisy quotes. A quote that is too high is expected to fall
   tomorrow, so all scenarios share a common move. We compare the cost of A = 0 with noisy and with clean quotes.
2. Known drift. We add d times the daily standard deviation to the index return of every scenario, and hedge
   with and without A, with and without reweighting.

Usage: python scripts/drift.py run --path 0 [--config configs/full.yaml], for every test path, then
       python scripts/drift.py table. Finished parts are kept. The rules are in PROTOCOL.md, change 16.
"""

import argparse
import time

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


def one_path(run, i, end):
    mk, n = run.market(f"test{i}"), run.cfg["sample"]["n"]
    starts = np.arange(HISTORY, len(mk.ret) - N_DAYS, N_DAYS)
    for quotes, d, option in CASES:
        f = run.dir / f"drift_{name(quotes, d, option)}_{i}.npy"
        if f.exists():
            continue
        if time.time() > end:
            raise SystemExit(75)
        t0, noise = time.time(), run.noise if quotes == "noisy" else 0.0
        rng = np.random.default_rng([4000, i, sum(map(ord, "oracle"))])  # the draws of the reference "oracle"

        def scenarios(day, rng=rng, noise=noise, d=d):
            ret, x, _ = true_scenarios(mk.v[day], 2 * n, rng, noise, run.p, run.smap)
            return ret + d * ret.std(1, keepdims=True), x

        rw, intercept = OPTIONS[option]
        bt = Backtest(mk.ret, mk.v, mk.noisy if quotes == "noisy" else mk.clean, starts, run.p, noise)
        r = bt.run_generator(scenarios, False, n, run.cfg["eval"]["eta"] if rw else None, intercept)
        np.save(f, r["worst"].reshape(len(starts), len(bt.m0s), -1))
        print(f.stem, f"{time.time() - t0:.0f}s", flush=True)


def table(run):
    paths = range(run.cfg["data"]["test_paths"])
    loss = {name(*c): np.concatenate([np.load(run.dir / f"drift_{name(*c)}_{i}.npy") for i in paths]) for c in CASES}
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "table"])
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--path", type=int, nargs="*", help="test paths, all by default")
    ap.add_argument("--max-seconds", type=float, default=float("inf"))
    a = ap.parse_args()
    run, end = Run(a.config), time.time() + a.max_seconds
    if a.stage == "table":
        return table(run)
    for i in a.path if a.path else range(run.cfg["data"]["test_paths"]):
        one_path(run, i, end)


if __name__ == "__main__":
    main()
