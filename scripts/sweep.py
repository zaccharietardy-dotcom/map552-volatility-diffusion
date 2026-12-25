"""Choice of the generated quantity, dropout, training length and network size.

Every candidate is trained with seed 0. The choice uses the validation path only: the CRPS of three
features against the realised next day, divided by the CRPS of Gaussian scenarios. The noise-prediction
loss is reported too, but it cannot compare candidates that generate different quantities.
Rule (PROTOCOL.md, change 7): the lowest mean ratio wins. Scores within 0.01 of it are ties, and the first of the list wins.
Usage: python scripts/sweep.py [--config configs/full.yaml]
"""

import argparse

import pandas as pd
import torch

from voldiff.diffusion import device, train
from voldiff.pipeline import Run

TIE = 0.01
SMALL = {"dropout": 0.1, "dim": 128, "depth": 4}
# name: (variant, changes to the model, changes to the training)
TRIALS = {
    "levels, dropout 0.1": ("base", {"dropout": 0.1}, {}),
    "levels, dropout 0.3": ("base", {"dropout": 0.3}, {}),
    "levels, dropout 0.1, 18000 steps": ("base", {"dropout": 0.1}, {"steps": 18000, "patience": 2500}),
    "levels, small network": ("base", SMALL, {"steps": 8000, "lr": 5e-4}),
    "moves, dropout 0.1": ("moves", {"dropout": 0.1}, {}),
    "moves, dropout 0.3": ("moves", {"dropout": 0.3}, {}),
    "moves, small network": ("moves", SMALL, {"steps": 8000, "lr": 5e-4}),
}


def select(scores: dict[str, float], names) -> str:
    """First name whose score is within TIE of the lowest."""
    best = min(scores[n] for n in names)
    return next(n for n in names if scores[n] <= best + TIE)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/full.yaml")
    run, curves, rows = Run(ap.parse_args().config), [], []
    model0, train0 = run.cfg["model"], run.cfg["train"]
    for name, (variant, model, opt) in TRIALS.items():
        run.cfg["model"], run.cfg["train"] = model0 | model, train0 | opt
        _, _, w = run.scaled(variant)
        torch.manual_seed(0)
        diff = run.build(variant).to(device())
        history = train(diff, *w["train"][:2], w["val"][:2], run.cfg["train"] | {"seed": 0})
        curves += [{"trial": name, "step": s, "train": a, "val": b} for s, a, b in history]
        best, score = min(history, key=lambda h: h[2]), run.skill(diff.eval(), variant)
        rows.append({"trial": name, "best_step": best[0], "train": best[1], "val": best[2]} | score
                    | {"crps_ratio": sum(score.values()) / len(score)})
        print(rows[-1], flush=True)
    pd.DataFrame(curves).to_csv(run.out / "sweep_curves.csv", index=False)
    t = pd.DataFrame(rows)
    t.to_csv(run.out / "sweep.csv", index=False, float_format="%.5g")
    print(t.round(4).to_string(index=False))
    scores = dict(zip(t.trial, t.crps_ratio))
    print("retained:", select(scores, TRIALS), "| best levels version:", select(scores, [n for n in TRIALS if n.startswith("levels")]))


if __name__ == "__main__":
    main()
