# Sources

No third-party source code is copied in this repository. No market data is used: every price
is simulated by `src/voldiff/bates.py`.

## Paper and code under study
- Y. Han, J. Y. Zhang, M. Torres, F. Acero, R. Xu (2026). *Diffusion models for dynamic volatility surface
  generation and data-driven hedging*. arXiv:2609.13402, version 4.
- Authors' code: <https://github.com/yinbinhan/volatility-surface-simulation> (MIT). We read it to
  settle details that the paper leaves open (noise schedule, loss weighting, hedge ratio cap,
  choice of the LASSO penalty). Our implementation is separate.

## Methods
- D. Bates (1996). *Jumps and stochastic volatility: exchange rate processes implicit in
  Deutsche Mark options*. Review of Financial Studies 9(1), 69-107. Synthetic market.
- S. Heston (1993). *A closed-form solution for options with stochastic volatility*. Review of Financial Studies 6(2).
- B. Anderson (1982). *Reverse-time diffusion equation models*. Stochastic Processes and their Applications 12(3).
- P. Vincent (2011). *A connection between score matching and denoising autoencoders*. Neural Computation 23(7).
- J. Ho, A. Jain, P. Abbeel (2020). *Denoising diffusion probabilistic models*. NeurIPS.
- A. Nichol, P. Dhariwal (2021). *Improved denoising diffusion probabilistic models*. ICML. Cosine schedule.
- Y. Song et al. (2021). *Score-based generative modeling through stochastic differential equations*. ICLR.
- J. Song, C. Meng, S. Ermon (2021). *Denoising diffusion implicit models*. ICLR.
- T. Salimans, J. Ho (2022). *Progressive distillation for fast sampling of diffusion models*. ICLR. The v output.
- E. Hu et al. (2022). *LoRA: low-rank adaptation of large language models*. ICLR.
- R. Tibshirani (1996). *Regression shrinkage and selection via the lasso*. JRSS B 58(1).
- M. Avellaneda, R. Buff, C. Friedman, N. Grandechamp, L. Kruk, J. Newman (2001). *Weighted Monte Carlo: a new technique for calibrating asset-pricing models*.
  International Journal of Theoretical and Applied Finance 4(1), 91-119. Entropic weights on scenarios.
- R. Cont, M. Vuletić (2023). *Simulation of arbitrage-free implied volatility surfaces*. Applied Mathematical
  Finance 30(2), 94-121. Scenario reweighting against static arbitrage.
- M. Vuletić, R. Cont (2024). *VolGAN: a generative model for arbitrage-free implied volatility surfaces*.
  Applied Mathematical Finance 31(4), 203-238. We quote its published hedging results through Han et al.
- R. Cont, M. Vuletić (2025). *Data-driven hedging with generative models*. SSRN 5282525. We could not read the
  article itself and rely on its description by Han et al.

## Software
NumPy, SciPy, PyTorch, pandas, Matplotlib, PyYAML. Exact versions are in `uv.lock`.
