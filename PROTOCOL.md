# Evaluation protocol

Written on 23 December 2026, after the six diffusion models were trained and before any of
their scenarios were evaluated. Later changes are listed at the bottom, never made silently.

**Already known when this was written:** the training and validation losses, the sampling times,
and the hedging errors of the reference methods (unhedged, delta, delta-vega, Gaussian scenarios,
true law). The thresholds below are therefore blind for the diffusion models only.

**Never used for a choice:** the five test paths. The network setting was chosen on the validation path.

## Main questions

Each question has one main measure and one threshold. A statement is made only if it holds for
**all three training seeds**. Otherwise the report says that nothing is shown.

| | Question | Main measure | Threshold |
|---|---|---|---|
| Q1 | Is the true law of tomorrow recovered? | Wasserstein-1 distance to the true law, in units of its standard deviation, averaged over five features (return, at-the-money 1 month and 1 year, skew, wing) | "recovered" if at most 1.5 times the distance between two independent samples of the true law; "better than Gaussian scenarios" if smaller on at least 4 features out of 5 |
| Q2 | Does fine-tuning remove static arbitrage without damaging the law? | mean penalty L; distance of Q1 | "removes" if L falls by at least half; "without damage" if the distance grows by at most 10 % |
| Q3 | Does the diffusion model hedge better? | 1 % VaR of the cumulative error, six straddles pooled; compared with delta-vega, Gaussian scenarios and the true law | the interval of the paired difference excludes 0. Three comparisons, so each interval has level 98.3 %. The rule must hold for the 1 % VaR **and** for both tails at once (change 1) |
| Q4 | What does a spurious one-day drift change, and does reweighting help? (change 2) | mean one-day drift of the hedging instruments; 1 % VaR and both tails, with a free constant A and with A = 0 | drift: falls by at least half; hedging: same rule as Q3, one interval at 95 % for each version |

## Uncertainty

- Hedging: whole 21-day episodes are redrawn, the same ones for all methods. The six straddles of
  one episode share its path and are never separated.
- Law and arbitrage: the five test paths are the independent units. The report shows the range over paths.
- Training: three seeds. The report shows each seed, never the best one.

## Secondary results

Everything else (other quantiles, standard deviation, single moneyness levels, noise offset s = 10,
reward on standardised surfaces) is descriptive. It is reported without a claim of significance.

## Changes

1. **23 December 2026, before any evaluation of the final diffusion models. Both tails count.**
   The 1 % VaR of the paper only looks at the cases where the target is worth less than the hedge.
   While testing the small configuration (`make fast`, whose numbers have no meaning), a model
   had a 1 % VaR of 6.1 points but an upper 1 % quantile of 29.1 points. A method could thus look
   good while failing on the other side. For Q3 and Q4, "hedges better" now also requires a smaller
   level exceeded by 1 % of the absolute errors, with the same interval rule.
2. **23 December 2026, before any evaluation of the final diffusion models. Q4 is reformulated.**
   A review of the mathematics showed that our first motivation was wrong. The constant A of the
   hedging regression absorbs any mean change of the scenarios, so a spurious drift cannot move the
   hedge ratios (proof in the supplement). Reweighting then acts through the covariances only.
   We now compare hedges with a free A, as in the paper, and with A = 0, where the drift matters.
   We also stop saying that reweighting removes arbitrage: positive weights do not change which
   scenarios are possible.
