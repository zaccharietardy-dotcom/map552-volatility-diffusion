"""Choice of the generated quantity, dropout, training length and network size.

Every candidate is trained with seed 0. The choice uses the validation path only: the CRPS of three
features against the realised next day, divided by the CRPS of Gaussian scenarios. The noise-prediction
loss is reported too, but it cannot compare candidates that generate different quantities.
Usage: python scripts/sweep.py [--config ...] [--max-seconds S]
"""

import argparse
import json
import time

import pandas as pd
import torch

from voldiff.diffusion import device, train
from voldiff.pipeline import Run

# name: (variant, changes to the model, changes to the training)
TRIALS = {
    "levels, dropout 0.1": ("base", {"dropout": 0.1}, {}),
    "levels, dropout 0.3": ("base", {"dropout": 0.3}, {}),
    "levels, dropout 0.1, 18000 steps": ("base", {"dropout": 0.1}, {"steps": 18000, "patience": 2500}),
    "levels, small network": ("base", {"dropout": 0.1, "dim": 128, "depth": 4}, {"steps": 8000, "lr": 5e-4}),
    "moves, dropout 0.1": ("moves", {"dropout": 0.1}, {}),
    "moves, dropout 0.3": ("moves", {"dropout": 0.3}, {}),
    "moves, small network": ("moves", {"dropout": 0.1, "dim": 128, "depth": 4}, {"steps": 8000, "lr": 5e-4}),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--max-seconds", type=float, default=float("inf"))
    a = ap.parse_args()
    run, t0, rows, scores = Run(a.config), time.time(), [], []
    model0, train0 = dict(run.cfg["model"]), dict(run.cfg["train"])
    for v in run.cfg["variants"].values():  # the retained settings must not leak into the comparison
        v.pop("model", None), v.pop("train", None)
    for name, (variant, model, opt) in TRIALS.items():
        left = a.max_seconds - (time.time() - t0)
        slug = "sweep_" + name.replace(", ", "_").replace(" ", "-")
        path, score = run.dir / f"{slug}.pt", run.dir / f"{slug}.json"
        if left <= 0:
            raise SystemExit(75)
        run.cfg["model"], run.cfg["train"] = model0 | model, train0 | opt
        _, _, w = run.scaled(variant)
        torch.manual_seed(0)
        diff = run.build(variant).to(device())
        cfg = run.settings(variant, "train") | {"seed": 0}
        if not train(diff, *w["train"][:2], w["val"][:2], cfg, path, max_seconds=left):
            raise SystemExit(75)
        h = torch.load(path, map_location="cpu", weights_only=False)["state"]["history"]
        rows += [{"trial": name, "step": s, "train": x, "val": v} for s, x, v in h]
        if not score.exists():
            score.write_text(json.dumps(run.skill(diff.eval(), variant)))
        s = json.loads(score.read_text())
        best = min(h, key=lambda x: x[2])
        scores.append({"trial": name, "best_step": best[0], "train": best[1], "val": best[2]} | s | {"crps_ratio": sum(s.values()) / len(s)})
        print(scores[-1], flush=True)
    pd.DataFrame(rows).to_csv(run.out / "sweep_curves.csv", index=False)
    t = pd.DataFrame(scores)
    t.to_csv(run.out / "sweep.csv", index=False, float_format="%.5g")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
