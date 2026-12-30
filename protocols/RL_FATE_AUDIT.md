# Audit of the estimators and replication protocol

30 December 2026. The original protocol and all its verdicts are unchanged. **No DQN tuning or copying has been run.** Scripts and data: `records/rl_fate/audit/`.

## Outcome
The arithmetic is right and the replication verdicts stand. Four problems need reporting before the next stage:

| # | Problem | Type | Effect |
|---|---|---|---|
| 1 | H includes whatever the predictor failed to learn, so it is an **upper limit** on what is truly hidden. The frozen rule can support a "hidden" effect that does not exist | Statistical, substantive | Wording must weaken; next stage redesigned |
| 2 | My statement that the baseline levels off by 60 to 120 runs was **wrong for Snake** | Reporting error | With 600 runs and routine logs, the visible part passes half of F in Snake, and just passes it in Breakout |
| 3 | Snake copies shared the simulator's fruit-placement key until their current game ended. This breaks the protocol's "fresh randomness" | Implementation | None found: verdict the same when fixed |
| 4 | DQN was scored without exploration, so 99% of games in a short Snake test got stuck looping | Implementation | DQN Snake was already invalid. Its training score never improved either |

## 1. Definitions and formulas: F and H correct, V needs care
For parent i with true mean outcome m_i, prediction p_i, M copies, within-parent variance w (true variation plus evaluation noise) and evaluation noise e:
- Between-parent variance: b = var(copy means) - w/M. Total: T = b + w - e. **F = b / T.**
- **H = [mean((copy mean - p)^2) - w/M] / T.**
- **V = F - H holds by definition.** It is not a separately estimated quantity, so the identity is not evidence that either is right.

A separate implementation, using products of different copies so that noise cancels, matches F and H to four decimals on all seven data sets.

**What H means:** it equals the truly unpredictable part *plus* the predictor's own error. So H is an upper limit on "hidden", and V a lower limit on "visible". V can be negative when the predictor does worse than a constant.

**Test on real curves with invented outcomes (100 trials each):**

| Truth | Estimated H | Rule says "supports" |
|---|---|---|
| Nothing hidden, simple pattern (F 0.5 / 0.9) | 0.05 / 0.01 | 1% / 0% |
| Nothing hidden, **complicated** pattern (F 0.5 / 0.9) | 0.34 / 0.41 | **61% / 36%** |
| Truly hidden, 0.40 / 0.65 | 0.47 / 0.74 | 85% / 100% |

The complicated case was built to be hard and may not resemble real curves. It shows the rule alone cannot rule this explanation out.

## 2. Uncertainty
- **Parents:** resampling whole parents is correct.
- **Predictor fitting was missing and matters.** I refitted and reselected the model on random halves of the training runs. Fitting adds a standard deviation of 0.04 to 0.15, similar in size to the parent uncertainty.

| Task (returns) | H | Frozen interval | With fitting | Chance F > 0.40 and V < F/2 under resampling |
|---|---|---|---|---|
| Snake | 0.43 | [0.31, 0.56] | [0.27, 0.59] | 97% |
| Seaquest | 0.66 | [0.38, 1.21] | [0.30, 1.31] | 84% |
| Lava Crossing | 0.11 | [0.04, 0.23] | [0.01, 0.25] | 0% |
| Space Invaders | 0.51 | [0.39, 0.68] | [0.34, 0.75] | 71% |
| Breakout | 0.52 | [0.37, 0.75] | [0.32, 0.82] | 73% |
| DQN Breakout | 0.30 | [0.13, 0.47] | [0.07, 0.60] | 37% |

- In the trials above with a simple pattern, frozen intervals for H covered the truth 69 to 87% of the time. With fitting included, 91 to 99%. In the complicated case neither works (18% or less), because the problem there is bias.
- The rule V < F/2 uses a point estimate. Space Invaders and Breakout pass it narrowly.
- Persistence intervals (24 parents) cover 89 to 93% rather than 95%.
- Swap tests: each run appears twice, which row resampling ignored. Corrected intervals are wider (for example 0.93 +/- 0.13 for Breakout actor weights) but the conclusions hold.

## 3. Does "hidden" shrink with more training runs?
Rule written before running:
Snake and Breakout, 480 extra ordinary PPO runs each from new seeds, giving 600 curves to learn from instead of 120. Same parents, copies, features, models and selection. No original verdict changes.
- **Material problem:** with 600 runs, the task would no longer meet the original criteria, or H falls by more than one third.
- **Not material:** neither happens. H still remains an upper bound.

**Result**

| Task and inputs | H, 120 runs (original) | H, 600 runs | V, 600 runs | F / 2 | Meets the criteria? |
|---|---|---|---|---|---|
| Snake, returns | 0.43 | 0.35 [0.23, 0.51] | 0.17 | 0.26 | Yes |
| Breakout, returns | 0.52 | 0.48 [0.29, 0.77] | 0.43 | 0.45 | Yes, narrowly |
| Snake, routine logs | 0.33 | 0.23 [0.12, 0.35] | 0.30 | 0.26 | **No** |
| Breakout, routine logs | 0.51 | 0.43 [0.23, 0.77] | 0.48 | 0.45 | **No**, narrowly |

- **Returns, the original primary baseline: not material.** The fall is 17% in Snake and 9% in Breakout.
- **Routine logs: material.** My rule did not say which inputs it applied to, so I report both. H stays above 0.10, so the effect is not removed, but "less than half visible" no longer holds.
- The curve flattens between 480 and 600 runs. A different kind of predictor could still do better.
- Not checked for Seaquest, the other supporting task, because its runs are slow. Its interval is already the widest.

## 4. Information leaks: none found
- Copies are made after update 40, and predictors see updates 1 to 40 only. Replacing all later values with nonsense left every feature unchanged.
- Model choice and scaling use only the separate training runs. Parents are scored once.
- Training runs and parents have different random keys. No curves are shared, except among 63 Lava Crossing runs that had earned no reward yet. Their other logs all differ.
- The final scores of the training runs are used as labels. That is intended.

## 5. Shared simulator key in Snake
Only Snake and Lava Crossing store a key inside the simulator. I reran Snake's primary copies with every key refreshed: F 0.57 [0.43, 0.68], V 0.11, H 0.46 [0.34, 0.61]. The criteria are still met. Lava Crossing was not rerun; it did not support the effect, and shared randomness would inflate F, not create a support.

## 6. Power
The original 40-parent design had about 56% power at a true fixed share of 0.50 and 80% at 0.60, using DQN Breakout's variances. **DQN Breakout's 0.38 was therefore inconclusive as evidence,** although its verdict under the frozen rule remains "does not support". The [draft DQN protocol](RL_FATE_DQN_PROTOCOL_DRAFT.md) uses 80 parents, 4 copies and 320 curve runs: 85% and 96%.

## 7. What was fixed in advance
| Result | Status |
|---|---|
| Five-task PPO replication, thresholds, primary and logs baselines | **Preregistered** |
| Persistence in Breakout and Lava Crossing, both schedules | **Preregistered**. The rule compares 3x with 1x but did not define 1x for the stretched schedule. I used the score at the original budget |
| **Seaquest persistence** | **Exploratory.** Added after the replication results were known, because Lava Crossing did not support the effect |
| **Lower learning rate in Breakout** | **Exploratory.** The idea came from the Breakout persistence results. Its rule was written before running, on the same parents, so it is not independent evidence |
| Part swaps; DQN on Breakout and Snake | Rules written before running, but after the replication. A second tier, not part of the frozen protocol |
| Precise-score check, discard analysis, accumulated-rate pattern | **Exploratory** |
| Everything in this audit | After the fact. The rule in section 3 was written before its runs |

Seaquest persistence is the only case where early differences lasted at a constant rate without qualification. It needs its own confirmation on fresh seeds before it carries any claim.

## 8. Wording to use from now on
"In PPO on several small games, much of the final difference between runs is already fixed a third of the way through, and most of it is **not predicted from the return curve** by standard models." Avoid "hidden" or "invisible" without that qualifier, and do not extend "most" to routine logs.
