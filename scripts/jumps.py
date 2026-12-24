"""Jumps of the simulated paths. The models never see them; they help to read the extreme losses.

The simulator does not store the number of jumps of each day, so every path is simulated again from its seed with a
generator that notes its Poisson draws. The returns must be identical to the saved ones.

Usage: python scripts/jumps.py [--config configs/full.yaml]. Writes results/<name>/jumps.csv.
"""

import argparse

import numpy as np
import pandas as pd

from voldiff.data import HISTORY, simulate_path
from voldiff.hedging import N_DAYS
from voldiff.pipeline import Run


class Recorder:
    """A numpy generator that keeps the result of each Poisson draw."""

    def __init__(self, rng):
        self.rng, self.draws = rng, []

    def __getattr__(self, name):
        return getattr(self.rng, name)

    def poisson(self, *args, **kwargs):
        n = self.rng.poisson(*args, **kwargs)
        self.draws.append(int(np.sum(n)))
        return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/full.yaml")
    run = Run(ap.parse_args().config)
    seeds = {"train": 1000, "val": 2000}  # the seeds of voldiff.pipeline.Run.data
    seeds |= {f"test{i}": run.cfg["data"]["test_seed"] + i for i in range(run.cfg["data"]["test_paths"])}
    rows = []
    for name, seed in seeds.items():
        ret = run.market(name).ret
        rec = Recorder(np.random.default_rng(seed))
        again, _ = simulate_path(len(ret) - 1, rec, run.p)
        assert np.array_equal(ret, again), f"{name}: the path is not the saved one"
        jumps = np.array([0, *rec.draws])  # day 0 has no return
        row = {"path": name, "days": len(ret) - 1, "jumps": jumps.sum(), "worst_return": ret.min(), "worst_is_jump": jumps[ret.argmin()] > 0}
        if name.startswith("test"):  # hedging episodes of 21 days, as in hedging.py
            starts = range(HISTORY, len(ret) - N_DAYS, N_DAYS)
            row |= {"episodes": len(starts), "episodes_with_jump": sum(jumps[a + 1 : a + N_DAYS + 1].any() for a in starts)}
        rows.append(row)
    d = pd.DataFrame(rows)
    out = run.out / "jumps.csv"
    d.to_csv(out, index=False)
    print(d.to_string(index=False), f"\nwritten: {out}")


if __name__ == "__main__":
    main()
