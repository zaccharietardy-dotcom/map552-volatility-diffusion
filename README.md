# Diffusion models for implied-volatility surfaces, checked against a known truth

MAP552 semester project, subject 3b, by Yasser Oufqir, Zaccharie Tardy and Eva Tu. We reproduce the method of Han, Zhang, Torres, Acero and
Xu (2026), *Diffusion models for dynamic volatility surface generation and data-driven hedging*
([arXiv:2609.13402](https://arxiv.org/abs/2609.13402)), on a synthetic market whose true
next-day law is known. We then compare hedges with and without the constant of the hedging
regression, before and after reweighting the scenarios.

The questions, measures and thresholds were fixed in [PROTOCOL.md](PROTOCOL.md) before the
evaluation. Sources are in [CITATIONS.md](CITATIONS.md).

## Install

You need [uv](https://docs.astral.sh/uv/) (tested with 0.12.4) and `make` (tested with GNU Make 3.81). uv installs
Python 3.12 and the exact package versions of `uv.lock`. The installed environment takes 1 GB. The PDF files also need
[tectonic](https://tectonic-typesetting.github.io) (tested with 0.17.0), which downloads its LaTeX packages the first time (50 MB).

```bash
uv sync          # or: make setup
make test        # about 30 tests, 20 s
make lint
```

## Run

| Command | What it does | Time |
|---|---|---|
| `make fast` | the whole pipeline in small. It checks the code, its numbers have no meaning | 7 to 9 min on a CPU |
| `make full` | everything behind the report, from an empty folder | several hours, with a GPU |
| `make figures` | every figure and table, from the saved results. The market figures also need `make data` (2 s) | 2 to 6 s per figure |
| `make report`, `make slides` | the PDF files. | under 1 min each |
| `make notebook` | runs `notebooks/main.ipynb` and saves its outputs | not timed |

The CPU time was measured on an Apple M4 Max (38 GB) with 4 threads and low priority, stage by stage.
`configs/*.yaml` name the main variant in the line `main:`. It is `moves` (the network generates the change of the surface since today), as
retained by the rule of PROTOCOL.md. The version that generates the level, as in the paper (`base`), is computed next to it.

The device is chosen automatically: CUDA, then Apple GPU, then CPU. Use `VOLDIFF_DEVICE=cpu` to force one.

An interrupted `make full` keeps the trained models and the scenarios already written, except those of `sweep.py`. If it
was stopped while writing a file, delete the last file of `runs/full/` first. To start again from zero, delete `runs/full/`.
Do it too after any change of the code or of the settings.

## Where things are

| Path | Content |
|---|---|
| `configs/fast.yaml`, `configs/full.yaml` | every setting and every seed |
| `src/voldiff/` | the method, listed below |
| `scripts/` | one file per experiment, listed below |
| `runs/<name>/` | data, models and scenarios, not in git |
| `results/<name>/` | the CSV files behind the figures. `results/full` and `results/toy` are in git |
| `report/figures/`, `report/tables/` | written by `make figures` |

`make fast` writes its figures to `runs/fast/`, never over those of the report.

The code follows the paper, step by step:

| Step | Paper | File |
|---|---|---|
| Simulated market instead of real quotes | | `bates.py`, `surface.py`, `data.py` |
| Static arbitrage penalty | eq. (1) to (5) | `arbitrage.py` |
| Conditional diffusion, causal Transformer | Section 2 | `diffusion.py`, `model.py` |
| Fine-tuning: LoRA, reward, KL | Section 2 | `finetune.py` |
| Hedge of a straddle by LASSO on scenarios | Section 3, eq. (12) | `hedging.py` |
| Simple scenarios to compare with | | `baselines.py` |
| Our extension: reweighted scenarios | | `reweight.py` |
| Stages of the experiment, statistics | | `pipeline.py`, `metrics.py` |

| Script | Result |
|---|---|
| `toy.py` | loss and sampler checked on a law with a known score |
| `sweep.py` | choice of the setting on the validation path |
| `verdict.py` | the four questions of PROTOCOL.md, yes or no |
| `checks.py` | isolated numbers of the report |
| `drift.py`, `quote_error.py` | two controls: a known drift, today's quote error |
| `jumps.py` | number of jumps of each simulated path |
| `figures.py` | every figure and table |

## What differs from the paper

- **Data.** A simulated market instead of the S&P 500 options, so that the true law of tomorrow is known.
- **Network.** One token per day. The paper also describes attention between the points of the grid.
- **Main model.** It generates the change of the surface since today and outputs `v`, with a small last noise level (`s = 0.008`). The levels
  version and the authors' settings (output `Z0`, `s = 10`, 1000 passes) are trained next to it.
- **Training.** 6000 steps, four noise draws per window, averaged weights, clipped gradients, warm-up then cosine decay of the learning rate.
- **Fine-tuning.** One generated day after a true past, instead of a whole generated window. 200 updates. The KL is averaged over the coordinates.
- **Hedging.** As in the authors' code: the penalty `alpha` is chosen on the first day among 0.01, 0.02, ..., 0.20, and the delta-vega ratio is
  frozen above 10. Ours: the main loss counts both tails. The one-day error of the paper and its three VaR levels are in `results/full/hedging.csv`.
- **Not done.** VolGAN, and moneyness levels next to 1.

## Data

There is no market data to download. `src/voldiff/bates.py` simulates an index with random variance and jumps (Bates model),
prices the options by Fourier inversion, and adds a 2 % quote noise to the volatilities. Training (4,600 days), validation (600 days)
and the five test paths (1,200 days each) have separate seeds. `make test` checks the prices against Monte Carlo and
Black-Scholes, the martingale property, and that a surface without noise has no static arbitrage.

## What can be reproduced exactly

Every random draw has a fixed seed. We ran `configs/fast.yaml` twice from an empty folder on one CPU. The data, the trained and
fine-tuned models, the scenarios, the distances to the true law and the eight hedges we recomputed were identical to the last digit. The GPU has its own random generator
and rounding, so another GPU, or a CPU, trains slightly different models. Expect the same conclusions, not the same digits.
The simulated market and the reference hedges do not use the GPU. Recomputed on the CPU, delta, delta-vega and Gaussian scenarios
gave the figures of `results/full/hedging.csv`, to the two decimals printed.

The results of the report were computed before the code was shortened (commit `941838b`). The short version gives the same files as the long
one on `make fast`, to the last digit, with `VOLDIFF_DEVICE=cpu OMP_NUM_THREADS=4` (PROTOCOL.md, change 21). Another number of threads
changes about the eighth digit. One file cannot be rebuilt: `results/full/rng_effect.csv`, the effect of a bug
corrected on 23 December (change 8). Its script is in the history, at the same commit.
