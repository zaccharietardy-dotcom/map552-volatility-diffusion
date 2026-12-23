"""Answers to the questions of PROTOCOL.md, computed from saved outputs.

Usage: python scripts/verdict.py --config configs/full.yaml
Writes results/<name>/verdict.csv: one row per question, model and training seed.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from voldiff.metrics import episode_bootstrap, error_stats
from voldiff.pipeline import Run

MAIN = r"base_\d+"
TUNED = r"base_\d+_ft-physical"
FLOOR, GAUSS = "true-redraw", "pca-var"


def pick(names, pattern):
    return sorted(n for n in names if re.fullmatch(pattern, n))


def law_and_arbitrage(run) -> list[dict]:
    """Q1 and Q2. Test paths have equal weight."""
    w = pd.read_csv(run.out / "law.csv").groupby(["model", "feature"]).w1.mean().unstack()
    arb = pd.read_csv(run.out / "arbitrage_samples.csv.gz")
    pen = arb.assign(total=arb.l1 + arb.l2 + arb.l3).groupby(["model", "path"]).total.mean().groupby("model").mean()
    rows = []
    for m in pick(w.index, MAIN):
        ratio = w.loc[m].mean() / w.loc[FLOOR].mean()
        rows.append({"question": "Q1 recovered", "model": m, "value": ratio, "threshold": "<= 1.5", "holds": ratio <= 1.5})
        wins = int((w.loc[m] < w.loc[GAUSS]).sum())
        rows.append({"question": "Q1 better than Gaussian", "model": m, "value": wins, "threshold": ">= 4 of 5", "holds": wins >= 4})
    for m in pick(w.index, TUNED):
        base = m.split("_ft-")[0]
        fall = 1 - pen[m] / pen[base]
        rows.append({"question": "Q2 removes arbitrage", "model": m, "value": fall, "threshold": ">= 0.5", "holds": fall >= 0.5})
        grow = w.loc[m].mean() / w.loc[base].mean() - 1
        rows.append({"question": "Q2 without damage", "model": m, "value": grow, "threshold": "<= 0.1", "holds": grow <= 0.1})
    return rows


def hedging(run) -> list[dict]:
    """Q3 and Q4. A negative difference means a smaller tail loss for the model."""
    data = {f.stem.removeprefix("hedge_"): dict(np.load(f)) for f in sorted(run.dir.glob("hedge_*.npz"))}
    err = {k: v["cumulative"] for k, v in data.items()}
    boot = episode_bootstrap(err, run.cfg["eval"]["n_boot"], np.random.default_rng(6000))
    rows = []

    def compare(question, a, b, level):
        tail = 50 * (1 - level)
        for stat, name in (("var1", "1% VaR"), ("abs1", "both tails")):
            gap = error_stats(err[a])[stat] - error_stats(err[b])[stat]
            lo, hi = np.percentile(boot[a][stat] - boot[b][stat], [tail, 100 - tail])
            rows.append({"question": f"{question}, {name}", "model": a, "value": gap, "lo": lo, "hi": hi,
                         "threshold": "interval below 0", "holds": hi < 0})

    for m in pick(err, MAIN):
        for ref in ("delta-vega", GAUSS, "oracle"):
            compare(f"Q3 against {ref}", m, ref, 1 - 0.05 / 3)
        if f"{m}+rw" in err:
            before, after = data[m]["defect"].mean(), data[f"{m}+rw"]["defect"].mean()
            fall = 1 - after / before
            rows.append({"question": "Q4 removes drift", "model": m, "value": fall, "threshold": ">= 0.5", "holds": fall >= 0.5})
            compare("Q4 after reweighting", f"{m}+rw", m, 0.95)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/full.yaml")
    run = Run(ap.parse_args().config)
    t = pd.DataFrame(law_and_arbitrage(run) + hedging(run)).sort_values(["question", "model"], kind="stable")
    t.to_csv(run.out / "verdict.csv", index=False)
    print(t.round(3).to_string(index=False))
    print("\nHolds for every seed:")
    print(t.groupby("question", sort=False).holds.agg(["all", "size"]).to_string())


if __name__ == "__main__":
    main()
