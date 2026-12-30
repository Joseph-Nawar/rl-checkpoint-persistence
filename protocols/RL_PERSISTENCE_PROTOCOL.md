# Protocol: when do early differences between PPO agents last?

**Frozen 30 December 2026, before any confirmatory run.** The original protocol, the DQN results and the frozen Stage B protocol are unchanged. [Novelty assessment](RL_PERSISTENCE_NOVELTY.md).

## Design
- **Games:** Breakout, Seaquest, Space Invaders, Snake: every game where PPO met the earlier replication criteria. Lava Crossing is excluded in advance: its score is success or failure, so the average alone almost fixes the possible spread.
- **Agent:** the same PPO, learning rate 0.005, constant. **80 parents per game** trained for 40 updates (327,680 steps).
- **Two conditions from identical parents:** continue at the **full** rate or at **one quarter**. 3 copies each, for 320 more updates (the original budget had 80 left at that point).
- **Randomness:** copies of a parent get different keys, including simulator keys. The two conditions share the same future keys, copy by copy.
- **Scores:** 128 fresh episodes at 0, 20, 50, 80, 140, 200, 260 and 320 updates after copying. "1x" is 80 (the original budget); "3x" is 320.
- **Fresh seeds:** Breakout 9201, Seaquest 9202, Space Invaders 9203, Snake 9204. None used before. Seed 9901 was a throwaway code test.

## Primary outcomes (parents are the unit; 4,000 bootstrap resamples)
- **Persistence slope:** points of lead at 3x per point of lead at 1x, full rate. Computed across different copies, so chance shared within one copy does not count. 1 = kept, below 1 = shrinking, above 1 = growing.
- **Proportional slope:** the same, relative to the average score at each time. **"Reinforced" may only be claimed without qualification if both slopes are above 1.**
- **Matched-progress spread:** difference between conditions in between-parent standard deviation *when both have the same average score*, divided by that score. The level is the highest average both reach.

## Answering the critical objection
If a lower rate only slows learning, a quarter-rate agent resembles a full-rate agent at an earlier time, and the spread at equal progress is the same: this measure is zero. In simulation of exactly that case it was wrongly positive 2.5% of the time. Two further comparisons are reported but not used for decisions: **equal duration** and **equal accumulated learning rate** (quarter at 320 against full at 80).

A positive result would show that slowing is not the whole explanation. It would **not** show why.

## Hypotheses
| | Supported if |
|---|---|
| H1 Seaquest's early advantage lasts | 95% interval for its slope is above 0.5 |
| H1b Breakout's early advantage shrinks | 95% interval for its slope is below 1 |
| H2 Breakout keeps more spread at equal progress with the lower rate | 95% interval above 0 |
| **H3 The same holds elsewhere** | H2's criterion met in at least 2 of the other 3 games |
| **H4 Persistence depends on the game** | Slopes differ across the four games, absolute **and** proportional, both p < 0.05 |

H1, H1b and H2 confirm exploratory findings. H3 and H4 are the distinctive ones. An interval that includes the threshold is **inconclusive**, not negative.

## Decision, fixed now
- **H3 and H4 both supported:** develop further.
- **Anything else: close this direction.** One alone is too incremental, for the reasons in the novelty assessment.
- No new games, seeds, thresholds, conditions or extra parents afterwards.

## Power and cost
From the exploratory data, 80 parents and 3 copies give about 99% power for H2 and 93% for the Seaquest-Breakout difference in proportional slope. If the true effects are half as large: 60% and 41%. Exploratory effects are often inflated, so an inconclusive result is a real possibility.

About 6 hours on this Mac, free. **Limit: 10 hours of running time.** Order: Breakout, Space Invaders, Snake, Seaquest. A game not finished by then is reported as missing. A crashed run may be repeated only with the same seeds.

## Limits accepted in advance
Four small games chosen for measurable spread, one algorithm, small networks. No claim beyond these. Snake's spread is small, so its result may be imprecise.
