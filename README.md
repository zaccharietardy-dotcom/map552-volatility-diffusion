# Diffusion models for implied-volatility surfaces, checked against a known truth

MAP552 semester project, subject 3b. We reproduce the method of Han, Zhang, Torres, Acero and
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
| `make fast` | the whole pipeline in small. It checks the code, its numbers have no meaning | about 7 min on a CPU (5 measured, plus 2 for the drift controls) |
| `make full` | everything behind the report, from an empty folder | several hours, with a GPU |
| `make figures` | every figure and table, from the saved results. The market figures also need `make data` (2 s) | 2 to 6 s per figure |
| `make report`, `make slides` | the PDF files. A figure that does not exist yet is replaced by a red frame, without any error | under 1 min each |
| `make notebook` | runs `notebooks/main.ipynb` and saves its outputs | not timed |

The CPU time was measured on an Apple M4 Max (38 GB) with 4 threads and low priority, stage by stage.
`configs/*.yaml` name the main variant in the line `main:`. It is `moves` (the network generates the change of the surface since today), as
retained by the rule of PROTOCOL.md. The version that generates the level, as in the paper (`base`), is computed next to it.

The device is chosen automatically: CUDA, then Apple GPU, then CPU. Use `VOLDIFF_DEVICE=cpu` to force one.

An interrupted `make full` continues where it stopped: finished models and scenarios are kept. To start again from zero,
delete `runs/full/`. Do it too after any change of the code, because saved scenarios are not checked against the code that made them.

## Where things are

| Path | Content |
|---|---|
| `configs/fast.yaml`, `configs/full.yaml` | every setting and every seed |
| `src/voldiff/` | market (`bates.py`, `surface.py`), model (`model.py`, `diffusion.py`), fine-tuning, hedging, statistics |
| `scripts/` | known-score experiment, comparison of settings, verdict, controls on the drift (`drift.py`), share of today's quote error kept by the scenarios (`quote_error.py`), jumps of each simulated path (`jumps.py`), figures, list of the numbers quoted in the report (`report_numbers.py`) |
| `runs/<name>/` | data, models and scenarios, not in git |
| `results/<name>/` | the CSV files behind the figures. `results/full` and `results/toy` are in git |
| `report/figures/`, `report/tables/` | written by `make figures` |

`make fast` writes its figures to `runs/fast/`, never over those of the report.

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

One result cannot be rebuilt by `make full`: the effect of the random generator bug (PROTOCOL.md, change 8). It needs the
three discarded models, trained with commit `c6892e9`, then `python scripts/rng_effect.py FOLDER`.
