# Evaluation protocol

Written on 23 December 2026, after the six diffusion models were trained and before any of
their scenarios were evaluated. Later changes are listed at the bottom, never made silently.

**Already known when this was written:** the training and validation losses, the sampling times,
and the hedging errors of the reference methods (unhedged, delta, delta-vega, Gaussian scenarios,
true law). The thresholds below are therefore blind for the diffusion models only.

**Never used for a choice:** the five test paths. The network setting was chosen on the validation path. (One qualification: change 3.)

## Main questions

Each question has one main measure and one threshold. A statement is made only if it holds for
**all three training seeds**. Otherwise the report says that nothing is shown.

| | Question | Main measure | Threshold |
|---|---|---|---|
| Q1 | Is the true law of tomorrow recovered? | Wasserstein-1 distance to the true law, in units of its standard deviation, for the return, the one-month at-the-money volatility and the one-month skew | "recovered" if at most 1.5 times the distance between two independent samples of the true law, on each of the three; "better than Gaussian scenarios" if smaller on each of the three |
| Q2 | Does fine-tuning remove static arbitrage without damaging the law? | mean penalty L; frequency of butterfly violations above 1e-4; distances of Q1 | "removes" if both fall by at least half; "without damage" if no distance grows by more than 10 % |
| Q3 | Does the diffusion model hedge better? | 95 % quantile of the worst-side loss: absolute cumulative error before costs, plus the costs paid. Six straddles and 21 days pooled | "better than X" if the interval of the paired difference is below 0; "useful model" if better than both Gaussian and historical scenarios; "close to the true law" if the interval of the difference is below 0.5 point. Level 98.3 % |
| Q4 | What does a spurious one-day drift change, and does reweighting help? | same loss as Q3, with a free constant A and with A = 0 | interval of the paired difference below 0, level 95 % |

An interval that contains 0 is never read as "equal". It means "not shown".

## Uncertainty

- Hedging: whole 21-day episodes are redrawn, the same ones for all methods. The six straddles of
  one episode share its path and are never separated.
- Law and arbitrage: the five test paths are the independent units. The report shows the range over paths.
- Training: three seeds. The report shows each seed, never the best one.
- Scenarios: Gaussian, historical and true-law hedges are run with three independent scenario draws.
  Their statistics are averaged in the comparisons.
- Main intervals use 10,000 redraws.

## Secondary results

Everything else is descriptive: other quantiles, the VaR of the paper, standard deviation, single
moneyness levels, noise offset s = 10, reward on standardised surfaces, the two features made mostly of
quote noise, the drift of the scenarios. It is reported without a claim of significance.

## Reading grid of the final run

Written on 24 December 2026, before the final training starts. It changes no rule for a "yes". It says which printed number answers each question
and which sentence follows. "Yes" always means yes for the three training seeds. With one or two seeds out of three, the report
writes "not shown: the answer depends on the training seed" and gives the three values.

The answer of the project is the one of the main variant (`moves`). The levels version (`base`) is the comparison with the
paper. A failure of one is never replaced by a success of the other.

| | Line of `verdict.csv` | Yes if | Sentence if yes | Sentence if no |
|---|---|---|---|---|
| Q1a | `Q1 recovered`, worst of the three features | ratio at most 1.5 | the law of tomorrow is recovered on these three features | it is not recovered, the ratio is given |
| Q1b | `Q1 better than Gaussian`, worst of the three features | ratio below 1 | closer to the true law than Gaussian scenarios | not closer on every feature, the failing ones are named |
| Q2a | `Q2 fall of the mean penalty` and `Q2 fall of the butterfly frequency` | both at least 0.5 | fine-tuning removes most static arbitrage | it does not halve both, the two falls are given |
| Q2b | `Q2 growth of the distance` | at most 0.1 | without damage to the law on these features | the law is damaged, or damage is not excluded |
| Q3a | `Q3 better than pca-var` and `Q3 better than historical` | both intervals entirely below 0 | the model is useful for hedging in this market | its use is not shown against methods without a network |
| Q3b | `Q3 better than delta-vega` | interval entirely below 0 | better than the classical hedge | not shown |
| Q3c | `Q3 close to the true law` | interval entirely below 0.5 point | little remains to be gained | the gap to the true law is given |
| Q4 | `Q4 reweighting, free A` and `Q4 reweighting, A = 0`, read separately | interval entirely below 0 | reweighting helps in that setting | no gain shown in that setting |

If an interval lies entirely above 0 in Q3a, Q3b or Q4, the report writes "worse", not "not shown".

**Checked before any reading.** All scenario files exist, have the same shape and contain finite numbers. The reference rows must
be those already published (delta-vega 5.03, Gaussian 3.67, historical 3.95, true law 2.95). If one has moved, the run is
investigated before the diffusion models are read.

**What this run cannot answer.** One simulated market, one structure of target options, no real quotes. The networks train with
smaller fine-tuning than in the paper. A failure here does not show that the method of the paper fails on real data. A success
does not show that it works there.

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

3. **23 December 2026. All diffusion models are discarded and trained again.** A code review found that
   the GPU random generator restarted from the same state after each validation pass. After step 500 the
   models saw the same 500 random batches again and again, and the three seeds shared them. The
   scenario files of these models are set aside. During that review, the reviewer looked at the test scenarios of two of these discarded
   models to check the dates, and reported to us that their volatility forecasts were poor. No other test
   evaluation of a diffusion model was made. As a consequence we now also compare, **on the validation path only**, networks
   that generate the change of the surface instead of its level.
4. **23 December 2026, before any evaluation of the new models. New main loss and new references.**
   In the authors' code, costs are added to the signed cumulative error, so in the tail that is read, higher costs
   look like a gain. On our reference methods this explains most of the gap between Gaussian scenarios
   and the true law. Our main loss now counts costs as a loss on both sides. We read it at the 95 %
   level: at 99 % the reference methods themselves cannot be separated. We add historical scenarios (today
   plus a past one-day move), a baseline without any model. The reference results were
   known when these rules were written. The thresholds are blind for diffusion models only.
5. **23 December 2026. The setting is chosen on the validation CRPS** of the three features of Q1 against the
   realised next day, relative to Gaussian scenarios. The noise-prediction loss cannot compare networks that generate
   different quantities. The variant with the best score becomes the main model of Q1 to Q4. The
   version that generates levels, as in the paper, is reported next to it with the same measures.
6. **Drift.** Its first definition was dominated by nearly worthless options on the last days. It is now measured on the index and on
   options worth more than one point, always next to the value of the true law. It has no threshold.
7. **23 December 2026, 17:41, before the first of the seven settings was trained. Selection rule.**
   The seven candidates are listed in `scripts/sweep.py`. No other candidate will be added.
   - Sorting: one training with seed 0 each, score = mean of the three CRPS ratios on the validation path.
   - The lowest score wins. Scores within 0.01 of the lowest count as ties. Among ties we take the first
     in the order of the list, which starts with the choices closest to the paper.
   - Only the retained setting is trained with the three seeds and evaluated on the test paths. If it generates
     moves, the best candidate that generates levels is trained with three seeds too, as the paper's version.
     The variant s = 10 uses the setting of the levels.
   - All seven scores are reported.
8. **Effect of the random generator bug.** The discarded models are compared with models trained
   after the correction, on the validation path only. The result is reported whatever it is.
9. The statistics of the paper (standard deviation, 5 %, 2.5 % and 1 % VaR of the cumulative error, costs
   added as in the authors' code) stay in every table, next to our loss, to allow a comparison with the article.
10. **23 December 2026, precisions after a hostile review. No rule changes.**
   - Test scenarios of an earlier trial (`long_0`) were generated between 15:07 and 15:14, before this
     protocol (16:59). No hedging or law evaluation of them was run by the pipeline. The reviewer
     of change 3 read those of the first two test paths, after the protocol. The model is discarded.
   - The error written in the article (section 3) is a one-day error without costs. The authors' code computes the
     cumulative error of a self-financed portfolio, with costs, and pools all days of all episodes.
     We report both, under the names "daily" and "cumulative". The article does not say which one its Table 1 uses.
   - The three scenario draws of each reference are averaged. Their range is printed.
   - The standard deviation is not used to compare methods: one episode, which contains a one-day fall of 30 % in log price,
     carries most of the squared error of every hedged method.
11. **23 December 2026, 18:30, after three of the seven scores. No rule changes.** The name of the main variant is
   now read from the configuration by the verdict, the figures and the Makefile. The verdict script named the
   levels version directly and would have ignored change 5 if a variant of moves had been retained. The quote error
   used in the reweighting is an upper bound. It is kept as it is.
12. **23 December 2026, before any evaluation of the new models. Two clarifications.**
   - Change 2 says that a spurious drift cannot move the hedge ratios. This is exact for a constant added to every price
     change. A drift of the index also moves the deltas (gamma). The effect is small, not zero. Q4 is unchanged.
   - Change 4 replaces change 1. The main loss already covers both sides, so the condition on the level
     exceeded by 1 % of the absolute errors no longer applies. The table of main questions is the rule.
13. **23 December 2026, 18:52. Outcome of changes 7 and 8, before any test evaluation.** `scripts/select_setting.py` applied the rule.
   - Retained: moves, dropout 0.1 (score 1.016). The lowest score is moves, dropout 0.3 (1.013), within the
     tolerance of 0.01, and dropout 0.1 comes first in the list. Best levels version: dropout 0.1 (1.213).
   - All seven scores are above 1: on validation, no diffusion model beats the Gaussian scenarios.
   - The random generator bug had no visible effect on validation. With the same setting, the three old models score 1.194, 1.209 and
     1.175, the corrected one 1.223 (one seed). The weak volatility forecasts come from generating
     levels, not from the bug.
14. **23 December 2026, evening. Additions that change no rule.** `scripts/verdict.py` also prints the paired gaps between
   the reference methods (rows "Reference"). They describe, they answer no question. `scripts/checks.py` recomputes the
   isolated numbers quoted in the report. `results/full/data.json` was still using an older threshold (any violation above rounding), it now uses 1e-4
   like the rest. In figures, the models are called "levels" and "moves", since our levels version does not use the
   noise schedule and the output of the authors.
15. **24 December 2026, before the final training starts. Reading grid added.** It fixes in advance the sentence that follows each
   outcome. No question, measure or threshold changes.
16. **24 December 2026, after the results of the reference methods, before any evaluation of the diffusion models. A wrong
   explanation, two controls.** A reader of the draft found that the scenario price changes start from today's noisy quotes. Even
   under the true law, all scenarios then share a common move, which A absorbs. Our draft blamed the finite number of scenarios. `scripts/drift.py`
   tests both points with the true law only. Fixed before running it:
   - Quote noise: the cost of A = 0 is measured again with clean quotes (today's surface and scenarios without noise). If its 95 %
     interval contains 0 or its value is less than half of the cost with noisy quotes, we write that the noise is the main reason. Otherwise we do not give a reason.
   - Known drift: 0, 0.25, 0.5 and 1 daily standard deviation, added to the index return of every scenario, with the four hedges
     of Q4. All values are reported. A gain or a loss is stated only if the paired 95 % interval excludes 0.
   - No model, question, measure or threshold of Q1 to Q4 changes.
   - *Outcome, the same day (`results/full/drift.csv`).* With clean quotes the cost of A = 0 is -0.04 [-0.14, 0.02] instead of 0.56: the quote
     noise is the main reason. With a free A, a drift of 0.5 and 1 standard deviation costs 0.24 and 0.85 point. The effect called
     small in change 12 is therefore small only for a small drift. Reweighting lowers the loss by 0.26 and 0.45 point at these two values.
17. **24 December 2026, before any evaluation of the diffusion models. One qualification, two additions to the report.**
   - The idea of generating moves came after the remark of change 3, which was based on test scenarios of discarded models. The choice between the seven
     settings used the validation path only, but the list itself was influenced by this remark. The report now says so.
   - The report will also give the butterfly frequency before fine-tuning, next to that of the training data, and the change of our loss and
     of the 1 % VaR caused by fine-tuning, because the paper makes these two comparisons. They are descriptive and have no threshold.
18. **24 December 2026, 4 am. An early look, by mistake.** `scripts/checks.py` was run to refresh the numbers of the reference methods.
   It also printed one number per final model of moves, before the planned opening of the test: the average index move of its scenarios on test dates,
   0.19, 0.15 and 0.16 daily standard deviation for the three trainings, against 0.08 for the true law. This number is descriptive. It has no threshold
   and enters no rule. No model, rule, measure or setting was changed after it. No distance, penalty or hedging loss of these models was seen.
19. **24 December 2026, before any evaluation of the diffusion models. One addition: the authors' settings.** Our levels version uses the output v and
   the offset 0.008. A reader rightly objected that the authors' own settings were never trained. We add them as a separate model, `authors`. It
   starts only when all other results are written. It answers none of Q1 to Q4, and no sentence about the other models depends on it.
   - *Settings*, read in the authors' repository at commit 479a920 (`adapted_sequential_diffusion/config.py` and the training command of the README): levels, output Z0,
     offset 10, 200 steps, dropout 0.1, batches of 256, 1000 passes over the data (17 000 steps), learning rate 7e-5 with a warm-up over 1600/3000 of the
     training then a cosine decay to 1e-6, weight decay 0.01, averaged weights, last weights kept without selection.
   - *What still differs:* our network code, a fixed past of 21 days instead of a random day of a 22-day window, four noise draws per window
     instead of one, full precision, one normalisation for all days of the window. No fine-tuning and no reweighting of this model.
   - *Three trainings*, seeds 0, 1 and 2. If fewer are finished on 30 December in the evening, the report says how many and gives no yes or no answer.
   - *Rules, rows "Added" of `verdict.csv`.* Each yes needs the three trainings. (a) "Recovered": the rule of Q1. (b) "Closer to the truth than our levels
     version": on each of the three features, its distance is smaller than that of the best of our three trainings. (c) "Hedges better than our levels
     version" and (d) "better than Gaussian scenarios": the interval of the paired difference of the 95 % loss is below 0, at the level 97.5 % (two comparisons). An
     interval above 0 for the three trainings is written "worse". Everything else is written "not shown".
   - *Check:* the rows of all other models in `law.csv`, `arbitrage.csv` and `hedging.csv` must be the same before and after. Otherwise the earlier files are put back.
20. **24 December 2026, about 17:05, after the results were read. A diagnostic, not a test.** The model of moves violates the butterfly
    condition about as often as past moves drawn at random (82 % and 80 %, against 29 % under the true law), and removing `A` does not
    cost it anything visible. One explanation would account for both: tomorrow's scenarios keep today's quote error. In our market this
    error is known, so `scripts/quote_error.py` measures the share of it that remains in the mean of the scenarios (0: removed, 1: kept).
    It was written after seeing the results, to explain them. It changes no model, rule, threshold or answer. It is reported as such.
   - *Extended at about 17:15*, after a reader objected that this slope alone proves neither point. We subtract the known error from the scenarios
     and count the violations again. We count them for true scenarios with three quote errors instead of one. We also run past moves with A = 0
     (row `historical+a0` of `verdict.csv`): they keep the whole error by construction, so the explanation predicts no visible cost.
21. **25 December 2026, after all results. The code is shortened, no result changes.** Commit `941838b` holds the version that produced every number of the
    report. We then removed what only served our long runs on a shared machine (time slots, resumed trainings, checks of old files), an unused sampler,
    two figures or tables that the report does not use, and three scripts: `select_setting.py` (its rule is now in `sweep.py`), `rng_effect.py` (change 8)
    and `report_numbers.py`, a list of numbers copied from the other result files. Before and after,
    `make fast` was run on one CPU and its result files compared: see the README.
