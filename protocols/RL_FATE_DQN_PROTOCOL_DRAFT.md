# DRAFT protocol: does the effect extend to DQN?

30 December 2026. **Draft, not frozen. No tuning or copying has started.** It is a new stage: the original protocol and its verdicts stay as they are, including DQN Breakout as a non-support and DQN Snake as invalid.

## Corrections built in from the [audit](RL_FATE_AUDIT.md)
- Every random key is refreshed at copying, **including any key inside the simulator**. An automatic check stops the run if two copies share one.
- DQN is scored with the same 2% exploration it trains with. The share of games stuck at the step limit is recorded.
- Intervals include uncertainty from fitting the predictor.
- The gap is called **"not predicted from the curve"**. "Hidden" is not used as if it were proven.

## Stage A: tuning (development seeds only, no copying)
- **Games:** Breakout, Snake and Seaquest, the games where PPO met the criteria among the decision tasks and the retest. No substitutes if one fails.
- **Search:** at most 8 settings per game, 8 development runs each, chosen by median final score. Learning rate 1e-4, 2.5e-4, 5e-4 or 1e-3, with 1 or 2 gradient steps per iteration. Same 983,040-step budget as PPO.
- Spread between runs, curves' predictive value and anything about fate are **not** used for choosing.

## Learning criterion (must be met before any copying)
The best setting gets 16 **fresh qualification runs**, once. All must hold:

| Requirement | Reason |
|---|---|
| Median score at least halfway from random play to PPO's mean at the same budget | A functioning agent, without demanding that DQN match PPO |
| At least 14 of 16 runs score above the 95th percentile of untrained networks | Not carried by a few good runs |
| Score in the last sixth of training above that in the second sixth, by paired 95% interval | It is still learning around and after the copy point |
| Fewer than 5% of evaluation games stuck at the step limit | Catches the looping seen in Snake |
| Spread between runs at least twice the evaluation error | Otherwise there is nothing to measure |

A game that fails is reported as "DQN not adequate here" and is not copied, retuned or replaced. If fewer than two games qualify, the stage stops with "not testable at this budget".

## Stage B: confirmation (fresh seeds, never used before)
- 80 parents, 4 copies, copied at one third. 320 separate curve runs (the audit found 120 too few). 128 evaluation episodes.
- **Supports:** the original thresholds, unchanged: F > 0.40, V < F/2, and the 95% interval for H above 0.10, now including fitting uncertainty.
- **Logs baseline, reported beside it:** if a game supports on returns but V reaches half of F with routine logs, the claim for that game is "not predicted from returns", not "not predicted from routine monitoring".
- **Absent:** the 95% interval for F lies wholly below 0.40, or the one for H wholly below 0.10.
- **Inconclusive:** anything else. This is reported as such, not as a failure or a near miss.
- **Conclusion:** at least two supporting games extend the claim to DQN. Otherwise the claim stays limited to PPO.
- No extra parents are added after seeing results.

## Power, from the variances observed in DQN Breakout
| True fixed share | 40 parents, 5 copies, 120 curve runs | 80 parents, 4 copies, 320 curve runs |
|---|---|---|
| 0.38 (the observed value) | 23% | 34% |
| 0.50 | 56% | 85% |
| 0.60 | 80% | 96% |
| 0.75 | 94% | 99% |

Figures are the chance of "supports", assuming a fifth of the fixed part is visible. **If the true value is near 0.38, no sample size will settle it,** because it sits at the threshold, and "supports" would then be wrong about a third of the time. The design is meant to detect fixed shares of about 0.5 or more. Going to 120 parents adds only about 7 points at 0.50.

## Analysis status
Stage B's rules are confirmatory once frozen. Anything else, including persistence, swaps and learning-rate changes with DQN, is exploratory.
