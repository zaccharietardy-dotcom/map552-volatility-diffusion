"""Choice of the training length, learning rate, dropout and network size.

Every candidate is trained with seed 0 and compared on the validation path only. The test
paths are never used here. Usage: python scripts/sweep.py [--config ...] [--max-seconds S]
"""

import argparse
import time

import pandas as pd
import torch

from voldiff.diffusion import device, train
from voldiff.pipeline import Run

TRIALS = {
    "steps18000_lr3e-4": ({}, {"steps": 18000, "lr": 3e-4, "patience": 2500}),
    "steps6000_lr3e-4": ({}, {"steps": 6000, "lr": 3e-4}),
    "steps6000_lr1e-4": ({}, {"steps": 6000, "lr": 1e-4}),
    "steps6000_lr3e-4_drop0.3": ({"dropout": 0.3}, {"steps": 6000, "lr": 3e-4}),
    "small128x4_steps8000_lr5e-4": ({"dim": 128, "depth": 4}, {"steps": 8000, "lr": 5e-4}),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--max-seconds", type=float, default=float("inf"))
    a = ap.parse_args()
    run, t0, rows, done = Run(a.config), time.time(), [], True
    _, w = run.scaled()
    base = run.cfg["model"] | {"dropout": 0.1}  # starting point of the comparison
    for name, (model, opt) in TRIALS.items():
        left = a.max_seconds - (time.time() - t0)
        path = run.dir / f"sweep_{name}.pt"
        if left <= 0:
            raise SystemExit(75)
        run.cfg["model"] = base | model
        torch.manual_seed(0)
        diff = run.build("base").to(device())
        done = train(diff, *w["train"], w["val"], run.cfg["train"] | opt | {"seed": 0}, path, max_seconds=left)
        if not done:
            raise SystemExit(75)
        h = torch.load(path, map_location="cpu", weights_only=False)["state"]["history"]
        rows += [{"trial": name, "step": s, "train": x, "val": v} for s, x, v in h]
    t = pd.DataFrame(rows)
    t.to_csv(run.out / "sweep.csv", index=False)
    print(t.loc[t.groupby("trial").val.idxmin()].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
