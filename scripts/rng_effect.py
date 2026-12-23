"""Effect of the random generator bug, on the validation path only (change 8 of PROTOCOL.md).

Usage: python scripts/rng_effect.py FOLDER, where FOLDER holds base_0.pt, base_1.pt and base_2.pt trained with
commit c6892e9. They are compared with the corrected model of the same settings, trained by scripts/sweep.py.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from voldiff.diffusion import device
from voldiff.pipeline import Run


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--max-seconds", type=float)  # accepted for the queue, short script
    a = ap.parse_args()
    run, rows = Run("configs/full.yaml"), []
    run.cfg["variants"]["base"] = {"s": 0.008, "model": {"dropout": 0.3}}
    val = [torch.as_tensor(x).to(device()) for x in run.scaled("base")[2]["val"][:2]]
    files = {f"before correction, seed {i}": a.folder / f"base_{i}.pt" for i in range(3)}
    files["after correction, seed 0"] = run.dir / "sweep_levels_dropout-0.3.pt"
    for name, f in files.items():
        diff = run.build("base")
        diff.load_state_dict(torch.load(f, map_location="cpu", weights_only=False)["best_model"])
        diff.to(device()).eval()
        torch.manual_seed(12345)
        loss = sum(diff.loss(*val, 8).item() for _ in range(4)) / 4
        rows.append({"model": name, "validation_loss": loss} | run.skill(diff, "base"))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(run.out / "rng_effect.csv", index=False, float_format="%.5g")


if __name__ == "__main__":
    main()
