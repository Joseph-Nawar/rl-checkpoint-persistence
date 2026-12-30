# Protocol: replication of the "early fixed, not visible" result

Frozen 29 December 2026, before any copy-based result existed for the three decision tasks. Changes after this point will be listed at the bottom.

## Quantities
A parent run is copied at checkpoint t; each copy continues with fresh randomness to the end. Copies of one parent are dependent, so **the parent is the unit of analysis** and all intervals resample parents.
- **F, fixed share:** between-parent variance of the final score / total variance, with evaluation noise removed (one-way random-effects estimate).
- **V, visible share:** share of the same total variance predicted from the learning curve up to t, by a model trained on *separate* runs.
- **H = F - V, hidden share:** computed directly as the prediction's squared error about the parents' true means, corrected for within-parent noise.

F describes this algorithm, budget and learning-rate schedule. It does **not** show that a run's future is permanently determined.

## Tasks
| Task | Role | Dynamics | Learning rate |
|---|---|---|---|
| MinAtar Seaquest | Decision | gradual, several skills | 0.005 |
| Navix LavaCrossing S9N2 | Decision | no reward until breakthrough; some runs fail | 0.0025 |
| Jumanji Snake | Decision | slow steady growth | 0.005 |
| MinAtar Space Invaders | Supplementary (an uninformative noisy version was seen earlier) | fast dense reward | 0.005 |
| MinAtar Breakout | Retest with the stronger baseline; not a replication | original result | 0.005 |

Chosen from ordinary training runs only: agents clearly beat random play, and spread between runs exceeds evaluation error. Screened and not used: Asterix (learns poorly), Freeway and Pong (little spread), DoorKey (solved), MetaMaze (noisy evaluation), KeyCorridor (second sparse task, not needed), Craftax (too slow).

## Design
PPO, 983,040 steps, 64 environments, learning rate falling to zero. 40 parents, 5 copies each, at t = 1/3 (**primary**) and 1/6 (secondary). 120 separate runs train the learning-curve models. Final score: mean of 128 fresh episodes.

**Learning-curve baseline (primary):** training-return curve up to t. Ridge, nearest neighbours, random forest, boosted trees and Gaussian process; the best by cross-validation on the 120 runs is applied once to the parents.
**Stricter secondary baseline:** the same plus episode counts, reward rate, entropy, value loss, KL, gradient norm, mean value and explained variance.

## Decision rules
A decision task **supports** the effect if, at t = 1/3: F > 0.40, V < F/2, **and** the 95% interval for H lies above 0.10.
- **Continue** (second algorithm, tuned transplants) only if at least 2 of the 3 decision tasks support it. This is the earlier stop rule plus the new interval requirement.
- 1 of 3: narrower phenomenon; describe conditions, no extension. 0 of 3: isolated Breakout result.
- If the stricter baseline removes the effect, the claim becomes "not visible in returns, but visible in routine logs".

Why these numbers: 0.40 and one half come from the rule stated before this stage. 0.10 is the smallest hidden share I would call practically relevant.

## Persistence (run whatever the outcome above, on Breakout and the decision task with the largest F)
24 new parents, 4 copies, copied at 327,680 steps. (a) constant learning rate, copies scored at 1x, 2x and 3x the budget; (b) falling learning rate stretched over 3x the budget, scored at the end.
- **Persists:** F and the between-parent spread at 3x are both at least half their 1x values.
- **Fades:** both are below one third. **Partly:** anything else.
- **Same end, different speed:** spread shrinks while the average keeps rising.

## Log of additions after freezing (29 December, evening)
1. **Decision outcome:** Snake and Seaquest support, LavaCrossing does not. Rule met (2 of 3), so the extension goes ahead.
2. **Added after seeing the results, therefore exploratory: precise-skill check.** At t = 1/3, each parent and each of the 120 training runs is scored on 1,024 fresh episodes. If this score plus the curve and logs brings H below 0.10, "hidden" only meant "badly measured".
3. **Persistence tasks:** the frozen rule selects Breakout and LavaCrossing (largest F). Seaquest with a constant rate is added because LavaCrossing did not support the effect.
4. **Learning-rate intervention (added after seeing the Breakout persistence results; exploratory hypothesis, rule set before running).** Same Breakout parents and checkpoint as the constant-rate test; copies continue at one quarter of the rate. Prediction: early differences last longer. Supported if both F and parent spread at 3x are higher than at the full rate, with the 95% interval for the difference in spread above 0 (parents paired).
5. **DQN extension (rule set before any DQN copies).** Same criteria as the decision tasks, on Breakout and Snake. Snake was picked over Seaquest for running time. Settings from ordinary runs only.
6. **Random-pair part swaps (before running).** Tuned PPO on Breakout, then Seaquest. For each part, regress the hybrid's score on both donors' fates. A part "carries" the effect if its donor's coefficient has a 95% interval above 0.5 while the other donor's is below 0.5.
7. **DQN on Snake, rerun.** The first run ran out of memory when making the primary copies (200 replay buffers, about 29 GB); no primary result existed or was seen. Rerun with the same seeds, copying 40 at a time (checked identical). Only the primary checkpoint is scored.
8. **DQN on Snake is invalid.** The agent scored 0.10 against 2.14 for PPO. Item 5 required settings from ordinary runs, but that check was done on Breakout only. Not retuned or repeated.
9. **Code change after freezing:** `fate.py` gained the optional setting `LR2F` for item 4. The replication used the frozen version.
