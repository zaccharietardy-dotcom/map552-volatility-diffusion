"""Every number of the report that depends on the diffusion models, in the order of the text.

Usage: python scripts/report_numbers.py [--config configs/full.yaml]
Reads the saved results, computes nothing new, applies no rule: the answers yes or no come from scripts/verdict.py.
Writes results/<name>/report_numbers.csv.
"""

import argparse

import numpy as np
import pandas as pd

from voldiff.pipeline import FEATURES, Run
from voldiff.surface import N_GRID

LAW = ["return", "atm_1m", "skew_1m"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/full.yaml")
    run = Run(ap.parse_args().config)
    main_, rows = run.cfg["main"], []
    verdict = pd.read_csv(run.out / "verdict.csv")
    law = pd.read_csv(run.out / "law.csv").groupby(["model", "feature"]).w1.mean().unstack()[LAW]
    arb = pd.read_csv(run.out / "arbitrage.csv").set_index("model")
    penalty = arb[["mean_l1", "mean_l2", "mean_l3"]].sum(axis=1)
    hedge = pd.read_csv(run.out / "hedging.csv")
    hedge = hedge[(hedge.kind == "worst") & (hedge.m0.astype(str) == "all")].set_index("method")
    add = lambda place, what, *x: rows.append({"place": place, "number": what, "value": "  ".join(f"{v:.3g}" for v in x)})

    def seeds(index, variant, end=""):
        return sorted(m for m in index if pd.Series(m).str.fullmatch(rf"{variant}_\d+{end}").iloc[0])

    def lines(question, variant, end=""):
        """Rows of the verdict for one question, one per training."""
        t = verdict[verdict.question == question].set_index("model")
        return t.loc[seeds(t.index, variant, end)]

    # Section 4.3, law of tomorrow
    ratio = law / law.loc["true-redraw"]
    for v in (main_, "base"):
        for f in LAW:
            add("law", f"{v}: distance / floor, {f}, each training", *ratio.loc[seeds(ratio.index, v), f])
        add("law", f"{v}: worst of the three, each training", *ratio.loc[seeds(ratio.index, v)].max(axis=1))
    add("law", "Gaussian scenarios: distance / floor, " + ", ".join(LAW), *ratio.loc["pca-var"])
    add("law", "historical scenarios: distance / floor, " + ", ".join(LAW), *ratio.loc["historical"])
    gap = pd.read_csv(run.out / "law.csv")
    gap = gap[gap.feature == "atm_1m"].groupby("model").corr_ret_gap.mean()
    for v in (main_, "base"):
        add("law", f"{v}: gap of the correlation between return and volatility, each training", *gap[seeds(gap.index, v)])
    add("law", "the same between two true samples, then Gaussian scenarios", gap["true-redraw"], gap["pca-var"])
    with np.load(run.out / f"rollout_{main_}_0.npz") as z:  # 8 starting days, the paths of one start are consecutive
        spread = []
        for r, x in ((z["ret"], z["log_iv"]), (z["true_ret"], z["true_log_iv"])):
            vol = np.exp(FEATURES["atm_1m"](r, x.reshape(*r.shape, N_GRID))[:, -1]).reshape(8, -1)
            spread.append(vol.std(1).mean())
    add("law", "20 days ahead: std of the one-month volatility / true std", spread[0] / spread[1])

    # Section 4.4, fine-tuning
    code = pd.read_csv(run.out / "hedging.csv")
    code = code[(code.kind == "cumulative") & (code.m0.astype(str) == "all")].set_index("method").var1
    add("fine-tuning", "butterfly frequency (%), training data, then a second sample of the true law", *100 * arb.frequency_l3[["training", "true-redraw"]])
    for v in (main_, "base", "s10"):
        add("fine-tuning", f"{v}: butterfly frequency before fine-tuning (%), each training", *100 * arb.frequency_l3[seeds(arb.index, v)])
    for v in (main_, "base"):
        tuned = seeds(hedge.index, v, "_ft-physical")
        for name, x in (("95 % loss", hedge.q95), ("1 % VaR of the authors' code", code)):
            add("fine-tuning", f"{v}: change of the {name}, each training", *[x[m] - x[m.split("_ft-")[0]] for m in tuned])
    for v in (main_, "base"):
        for q, name in (("Q2 fall of the mean penalty", "fall of the mean penalty (%)"),
                        ("Q2 fall of the butterfly frequency", "fall of the butterfly frequency (%)"),
                        ("Q2 growth of the distance (worst feature)", "largest growth of a distance (%)")):
            add("fine-tuning", f"{v}: {name}, each training", *100 * lines(q, v, "_ft-physical").value)
    for reward in ("physical", "standardised"):
        tuned = seeds(penalty.index, main_, f"_ft-{reward}")
        add("fine-tuning", f"{main_}, {reward} reward: change of the mean penalty on real volatilities (%), each training",
            *[100 * (penalty[m] / penalty[m.split("_ft-")[0]] - 1) for m in tuned])

    # Section 4.5, hedging. "Least favourable": the training with the largest gap
    for v in (main_, "base"):
        add("hedging", f"{v}: loss, each training, then mean", *(x := hedge.loc[seeds(hedge.index, v), "q95"]), x.mean())
        for q in ("Q3 better than pca-var", "Q3 better than historical", "Q3 better than delta-vega", "Q3 close to the true law"):
            t = lines(q, v)
            worst = t.loc[t.value.idxmax()]
            add("hedging", f"{v}: {q[3:]}, least favourable training: gap, lo, hi", worst.value, worst.lo, worst.hi)

    # Section 5, extension
    for v in (main_, "base"):
        add("extension", f"{v}: drift of the scenarios, each training", *hedge.loc[seeds(hedge.index, v), "drift"])
        for option, name in ((r"\+a0", "Q4 cost of A = 0"), (r"\+rw", "Q4 reweighting, free A"), (r"\+a0\+rw", "Q4 reweighting, A = 0")):
            for m, q in lines(name, v, option).iterrows():
                add("extension", f"{m}: {name[3:]}: gap, lo, hi", q.value, q.lo, q.hi)
    for m in ("pca-var", "historical", "oracle"):
        add("extension", f"{m}: drift of the scenarios", hedge.loc[m, "drift"])

    # Added later: the authors' settings (PROTOCOL.md, change 19)
    theirs = seeds(hedge.index, "authors")
    if theirs:
        add("authors' settings", "worst ratio to the floor, each training", *ratio.loc[theirs].max(axis=1))
        add("authors' settings", "butterfly frequency (%), each training", *100 * arb.frequency_l3[theirs])
        add("authors' settings", "loss, each training, then mean", *(x := hedge.loc[theirs, "q95"]), x.mean())
        for _, q in verdict[verdict.question.str.startswith("Added: hedges")].iterrows():
            add("authors' settings", f"{q.model}: {q.question[7:]}: gap, lo, hi", q.value, q.lo, q.hi)

    checks = pd.read_csv(run.out / "checks.csv")
    for _, q in checks[checks.check.str.startswith("average index move")].iterrows():
        add("extension", q.check, q.value)

    t = pd.DataFrame(rows)
    t.to_csv(run.out / "report_numbers.csv", index=False)
    print(t.to_string(index=False, max_colwidth=100))


if __name__ == "__main__":
    main()
