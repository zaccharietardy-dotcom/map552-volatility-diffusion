# Diffusion models for implied-volatility surfaces, checked against a known truth

MAP552 semester project, subject 3b. We reproduce the method of Han, Zhang, Torres, Acero and
Xu (2026), *Diffusion models for dynamic volatility surface generation and data-driven hedging*
([arXiv:2609.13402](https://arxiv.org/abs/2609.13402)), on a synthetic market whose true
next-day law is known.

Work in progress: results are not final.

## Quick start

```bash
uv sync
uv run pytest -n 4
uv run python -m voldiff.pipeline data --config configs/fast.yaml
```
