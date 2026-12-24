"""Does today's quote error survive in the scenarios for tomorrow? (PROTOCOL.md, change 20: diagnostic written after the results.)

Today's quoted log-volatility is the clean one plus an error e, independent of everything else. Under the true law the mean of
tomorrow's scenarios does not depend on e. For each of the 99 points and each date we compare the mean of the scenarios with the
mean under the true law and regress the difference on e. Slope 0: the error is removed. Slope 1: it is fully carried over.

Then an intervention: e is subtracted from every scenario and the butterfly violations are counted again (same scenarios and
threshold as in the law stage). For a model that carries e, the change is the part of the violations due to e. For a model
that does not, this adds one error. Last row: true scenarios with three independent quote errors instead of one.

Usage: python scripts/quote_error.py [--config configs/full.yaml]. Writes results/<name>/quote_error.csv.
"""

import argparse

import numpy as np
import pandas as pd

from voldiff.arbitrage import penalties
from voldiff.data import HISTORY
from voldiff.pipeline import VIOLATION, Run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/full.yaml")
    run = Run(ap.parse_args().config)
    trained = [f.stem.removeprefix("scen_").removesuffix("_0") for f in sorted(run.dir.glob("scen_*_0.npz"))]
    tags, rows = ["historical", "pca-var", *(t for t in trained if "_ft-" not in t)], []
    for i in range(run.cfg["data"]["test_paths"]):
        mk = run.market(f"test{i}")
        d = np.arange(HISTORY, len(mk.ret) - 1, run.cfg["eval"]["law_every"])
        e = np.asarray(mk.noisy[d] - mk.clean[d]).reshape(len(d), -1)
        for t in ("oracle", *tags):
            x = np.asarray(run.scenarios(t, i, mk)(d)[1]).reshape(len(d), -1, e.shape[1])
            if t == "oracle":
                truth = x.mean(1)
            freq = [100 * (penalties((x[:, :10] - c).reshape(-1, e.shape[1]))["l3"] > VIOLATION).mean() for c in (0, e[:, None])]
            rows.append({"model": t, "slope": ((x.mean(1) - truth) * e).sum() / (e**2).sum(), "violations": freq[0], "violations_without_e": freq[1]})
            if t == "oracle":
                more = np.sqrt(2) * run.noise * np.random.default_rng([4100, i]).standard_normal(x[:, :10].shape)
                three = {"model": "oracle, three errors", "violations": 100 * (penalties((x[:, :10] + more).reshape(-1, e.shape[1]))["l3"] > VIOLATION).mean()}
        rows.append(three)
    out = pd.DataFrame(rows).groupby("model", sort=False).mean().reset_index()
    out.to_csv(run.out / "quote_error.csv", index=False, float_format="%.4g")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
