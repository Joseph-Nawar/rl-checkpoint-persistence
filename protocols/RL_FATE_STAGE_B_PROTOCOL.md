# Stage B protocol: does the effect extend to DQN?

**Frozen 30 December 2026, after Stage A. NOT LAUNCHED: only one game qualified and two are required.** It replaces the [draft](RL_FATE_DQN_PROTOCOL_DRAFT.md). The original PPO protocol and all its verdicts are unchanged.

## 1. What is measured
- **F, fixed share:** share of the variance in final score explained by which run a copy came from, evaluation noise removed. It needs no predictor.
- **H, prediction gap:** H(P, O, n) = F minus the share predicted by predictor family **P**, from observations **O**, trained on **n** separate runs.
  - **P:** constant, ridge, nearest neighbours, random forest, boosted trees, Gaussian process; chosen by cross-validation on the training runs.
  - **O:** training returns up to the copy point (primary), or returns plus routine logs (secondary).
  - **n:** 640.
- H is a fact about P, O and n together. Changing any of them changes H. **It is not evidence that information is absent from the agent, or that the outcome is unpredictable.** The reasoning follows [usable information](https://arxiv.org/abs/2002.10689), which defines predictability relative to a set of allowed models.

## 2. What the decision rule can and cannot support
I tested the rule on real PPO curves with invented outcomes that were entirely readable from the curve, so the true gap was zero (80 trials each, 80 parents, 4 copies, no fitting uncertainty).

| Invented pattern | Curve runs | False "supports", Snake curves | False "supports", Breakout curves |
|---|---|---|---|
| Simple | 120 / 320 / 640 | 0 / 0 / 0% | 0 / 0 / 0% |
| Curved | 120 / 320 / 640 | 17 / 0 / 0% | 0 / 0 / 0% |
| Complicated | 120 / 320 / 640 | 74 / 36 / 19% | 47 / 12 / 3% |

| Conclusion | Legitimate? |
|---|---|
| A share F of the final spread is fixed at the copy point, for this algorithm, budget and schedule | Yes |
| These predictors, with these inputs and n runs, leave a gap H | Yes |
| Adding routine logs narrows the gap | Yes, as a comparison |
| A simple or gently curved relationship to the return curve was missed | Unlikely at n = 640 |
| No predictor could close the gap; the information is hidden; outcomes are fundamentally unpredictable | **No** |

The earlier PPO verdicts stand as verdicts of their rule. They support only the "yes" rows, with n = 120.

## 3. Why 640 training runs, not 320
In the audit, the PPO gap fell as n grew. Fitting H(n) = limit + c/n to those points gives this expected overstatement:

| | n = 120 | n = 320 | n = 640 |
|---|---|---|---|
| Snake, returns / logs | 0.07 / 0.08 | 0.03 / 0.03 | 0.01 / 0.02 |
| Breakout, returns / logs | 0.04 / 0.06 | 0.01 / 0.02 | 0.01 / 0.01 |

320 would be adequate for simple patterns but not complicated ones, and 640 costs only about 1.5 hours more in total. The curve in n is from PPO; DQN may differ.

**Sensitivity analysis, fixed now:** report H at n = 80, 160, 320 and 640 (10 random subsets below 640), for returns and logs, and fit limit + c/n.
- **Settled:** H(320) minus H(640) is below 0.05.
- **Not settled:** otherwise. The gap is then reported as an upper bound still falling, and the game cannot count as "supports".
- **No runs beyond 640,** whatever the result.

## 4. Decision rule
80 parents, 4 copies, copied at one third, 128 evaluation episodes, fresh seeds.
- **Supports:** F > 0.40, V < F/2, 95% interval for H above 0.10 (fitting uncertainty included), and the gap settled.
- **Contradicts:** interval for F wholly below 0.40, or for H wholly below 0.10.
- **Inconclusive:** anything else.
- **Logs:** if V reaches F/2 with logs, the claim is "not predicted from returns" only.
- The claim extends to DQN only with at least two supporting games.

## 5. Power, corrected
**Correction:** I said no sample size could settle a true share of 0.38 against 0.40. That was wrong. Enough data can separate them: about **8,000 parents with 4 copies** for 80% power, using DQN Breakout's variances. At 933 run-equivalents per 80 parents, that is roughly 100 times this design's copying cost, so it is impractical, not impossible.

| True F | Chance of "supports" (returns, before the "settled" condition) |
|---|---|
| 0.38 | 34% |
| 0.50 | 92% |
| 0.60 | 99% |

The point rule F > 0.40 will often accept values just below 0.40. "Supports" means "about 0.4 or more", not "proven above 0.40"; the interval must always be quoted.

## 6. Conditional on selected games
Games had to be learnable and to show spread between runs larger than evaluation error. That has consequences:
- Results describe **games where runs differ measurably**, not reinforcement learning in general.
- F is a share of the spread. Where runs barely differ, a high or low F would matter little in practice.
- Screening on spread probably favours games with a high F, since stable differences between runs add to spread. **The frequency of the effect across games cannot be estimated from this sample.**
- Excluded games must be listed: Asterix, Freeway, Pong, DoorKey, MetaMaze, KeyCorridor and Craftax for PPO; Breakout and Snake for DQN.

## 7. Scoring
- **Primary:** 2% exploration, as in training. **Secondary:** greedy play, with the share of games at the step limit. Greedy scores are not interpreted where more than 5% of games hit the limit.
- Original greedy-based results stay as recorded: DQN Breakout F = 0.38, does not support; DQN Snake invalid. Those networks were not saved, so they cannot be rescored.

## 8. Compute, estimated before any launch
Per game: 80 parents, 320 copies over two thirds of training, 640 curve runs. That is about 933 full runs.

| Game | Seconds per run | Time | Memory |
|---|---|---|---|
| Breakout | 2.8 | 0.7 to 0.9 h | about 3 GB |
| Seaquest | 11.1 | 2.9 to 3.6 h | about 6 GB |

**Total about 4 to 5 hours, free, within 16 GB.** Upper figures use the slower qualification timings. Copies are made 40 at a time, with every random key refreshed and checked.

## Launch condition
At least two qualifying games. **Not met.** Analysis code must be hashed before any future launch.
