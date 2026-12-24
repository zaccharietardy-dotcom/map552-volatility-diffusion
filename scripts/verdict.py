"""Answers to the questions of PROTOCOL.md, computed from saved outputs.

Usage: python scripts/verdict.py --config configs/full.yaml
Writes results/<name>/verdict.csv: one row per question, model and training seed.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from voldiff.metrics import LOSS_Q, episode_bootstrap, loss_stats
from voldiff.pipeline import VIOLATION, Run

FEATURES = ["return", "atm_1m", "skew_1m"]  # the two others are more than 80% quote noise


def judged(run) -> str:
    """The main variant, and the levels version of the paper next to it."""
    return "(" + "|".join(sorted({run.cfg["main"], "base"})) + r")_\d+"


def pick(names, pattern):
    return sorted(n for n in names if re.fullmatch(pattern, n))


def law_and_arbitrage(run) -> list[dict]:
    """Q1 and Q2. The five test paths have equal weight."""
    w = pd.read_csv(run.out / "law.csv").groupby(["model", "feature"]).w1.mean().unstack()[FEATURES]
    arb = pd.read_csv(run.out / "arbitrage_samples.csv.gz")
    arb = arb.assign(total=arb.l1 + arb.l2 + arb.l3, butterfly=(arb.l3 > VIOLATION).astype(float))
    arb = arb.groupby(["model", "path"])[["total", "butterfly"]].mean().groupby("model").mean()
    rows = []

    def add(question, model, value, threshold, holds):
        rows.append({"question": question, "model": model, "value": value, "threshold": threshold, "holds": bool(holds)})

    for m in pick(w.index, judged(run)):
        ratio = (w.loc[m] / w.loc["true-redraw"]).max()
        add("Q1 recovered (worst feature, ratio to the floor)", m, ratio, "<= 1.5", ratio <= 1.5)
        ratio = (w.loc[m] / w.loc["pca-var"]).max()
        add("Q1 better than Gaussian (worst feature, ratio)", m, ratio, "< 1", ratio < 1)
    for m in pick(w.index, judged(run) + "_ft-physical"):
        base = m.split("_ft-")[0]
        for c, name in (("total", "mean penalty"), ("butterfly", "butterfly frequency")):
            fall = 1 - arb.loc[m, c] / arb.loc[base, c]
            add(f"Q2 fall of the {name}", m, fall, ">= 0.5", fall >= 0.5)
        grow = (w.loc[m] / w.loc[base]).max() - 1
        add("Q2 growth of the distance (worst feature)", m, grow, "<= 0.1", grow <= 0.1)
    return rows


def hedging(run) -> list[dict]:
    """Q3 and Q4 on the worst-side loss. A negative difference is in favour of the model."""
    loss = {f.stem.removeprefix("hedge_"): np.load(f)["worst"] for f in sorted(run.dir.glob("hedge_*.npz"))}
    ref = {r: pick(loss, rf"{r}(_\d+)?") for r in ("delta-vega", "pca-var", "historical", "oracle")}
    models = pick(loss, judged(run))
    used = {k for v in ref.values() for k in v} | {k for k in loss if k.split("+")[0] in [*models, "pca-var", "oracle", "historical"]}
    loss = {k: loss[k] for k in sorted(used)}
    boot = episode_bootstrap(loss, run.cfg["eval"]["n_boot_main"], np.random.default_rng(6000), LOSS_Q)
    rows = []

    def compare(question, a, others, level, stat="q95", limit=0.0, draws_of_a=None):
        """others and draws_of_a: scenario draws of one method. Their statistics are averaged."""
        mine = draws_of_a or [a]
        gap = np.mean([loss_stats(loss[b])[stat] for b in mine]) - np.mean([loss_stats(loss[b])[stat] for b in others])
        draws = np.mean([boot[b][stat] for b in mine], 0) - np.mean([boot[b][stat] for b in others], 0)
        lo, hi = np.percentile(draws, [50 * (1 - level), 50 * (1 + level)])
        rows.append({"question": question, "model": a, "value": gap, "lo": lo, "hi": hi,
                     "threshold": f"interval below {limit:g}", "holds": bool(hi < limit)})

    # Description of the reference methods. They answer no question of the protocol.
    for a, b in (("pca-var", "delta-vega"), ("historical", "delta-vega"), ("pca-var", "historical"), ("oracle", "pca-var")):
        compare(f"Reference: against {b}", a, ref[b], 0.95, draws_of_a=ref[a])
    options = (("+a0", "", "cost of A = 0"), ("+rw", "", "reweighting, free A"), ("+a0+rw", "+a0", "reweighting, A = 0"))
    for m in ("pca-var", "oracle", "historical"):
        for a, b, name in options:
            if m + a in loss and m + b in loss:
                compare(f"Reference: {name}", m + a, [m + b], 0.95)
    for m in models:
        for r in ("delta-vega", "pca-var", "historical"):
            compare(f"Q3 better than {r}", m, ref[r], 1 - 0.05 / 3)
        compare("Q3 close to the true law", m, ref["oracle"], 1 - 0.05 / 3, limit=0.5)
        for a, b, name in options:
            if m + a in loss and m + b in loss:
                compare(f"Q4 {name}", m + a, [m + b], 0.95)
    return rows


def authors(run) -> list[dict]:
    """The authors' settings, added later (PROTOCOL.md, change 19). These rows answer none of the four questions."""
    w = pd.read_csv(run.out / "law.csv").groupby(["model", "feature"]).w1.mean().unstack()[FEATURES]
    loss = {f.stem.removeprefix("hedge_"): np.load(f)["worst"] for f in sorted(run.dir.glob("hedge_*.npz"))}
    ours, theirs = pick(set(w.index) & set(loss), r"base_\d+"), pick(set(w.index) & set(loss), r"authors_\d+")
    if not ours or not theirs:
        return []
    gauss, rows = pick(loss, r"pca-var(_\d+)?"), []
    boot = episode_bootstrap({k: loss[k] for k in ours + theirs + gauss}, run.cfg["eval"]["n_boot_main"], np.random.default_rng(6000), LOSS_Q)
    add = lambda q, m, x, limit, ok, lo=np.nan, hi=np.nan: rows.append(
        {"question": f"Added: {q}", "model": m, "value": x, "lo": lo, "hi": hi, "threshold": limit, "holds": bool(ok)})
    for m in theirs:
        x = (w.loc[m] / w.loc["true-redraw"]).max()
        add("recovered (worst feature, ratio to the floor)", m, x, "<= 1.5", x <= 1.5)
        x = (w.loc[m] / w.loc[ours].min()).max()
        add("closer to the truth than our levels version (worst feature, ratio to its best training)", m, x, "< 1", x < 1)
        for others, name in ((ours, "our levels version"), (gauss, "Gaussian scenarios")):
            gap = loss_stats(loss[m])["q95"] - np.mean([loss_stats(loss[k])["q95"] for k in others])
            lo, hi = np.percentile(boot[m]["q95"] - np.mean([boot[k]["q95"] for k in others], 0), [1.25, 98.75])
            add(f"hedges better than {name}", m, gap, "interval below 0", hi < 0, lo, hi)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/full.yaml")
    run = Run(ap.parse_args().config)
    t = pd.DataFrame(law_and_arbitrage(run) + hedging(run) + authors(run))
    t.to_csv(run.out / "verdict.csv", index=False, float_format="%.5g")
    print(t.round(3).to_string(index=False))
    t = t[~t.question.str.startswith("Reference")]  # the added rows keep their own block, "reported"
    t = t.assign(variant=t.model.str.split("_").str[0])
    t = t.assign(main=np.where(t.variant == run.cfg["main"], "main", "reported"))
    s = t.groupby(["main", "variant", "question"], sort=False).agg(holds=("holds", "all"), seeds=("model", "nunique"))
    print("\nHolds for every seed (the protocol asks for three):")
    print(s.to_string())


if __name__ == "__main__":
    main()
