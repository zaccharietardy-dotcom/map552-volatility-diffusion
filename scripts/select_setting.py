"""Apply the selection rule of PROTOCOL.md (change 7) to results/full/sweep.csv. No judgement left to us.

Lowest mean CRPS ratio wins. Scores within 0.01 of the lowest are ties, broken by the order of the list
in scripts/sweep.py. If the winner generates moves, the same rule picks the levels version to report too.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from sweep import TRIALS  # noqa: E402

TIE = 0.01


def select(scores: dict[str, float], names) -> str:
    names = [n for n in names if n in scores]
    best = min(scores[n] for n in names)
    return next(n for n in names if scores[n] <= best + TIE)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", default="results/full/sweep.csv")
    t = pd.read_csv(ap.parse_args().sweep)
    scores = dict(zip(t.trial, t.crps_ratio))
    if missing := set(TRIALS) - set(scores):
        raise SystemExit(f"The rule needs all candidates. Missing: {sorted(missing)}")
    kept = select(scores, TRIALS)
    print("retained:", kept, TRIALS[kept])
    if TRIALS[kept][0] == "moves":
        levels = select(scores, [n for n in TRIALS if TRIALS[n][0] == "base"])
        print("levels version, reported next to it:", levels, TRIALS[levels])


if __name__ == "__main__":
    main()
