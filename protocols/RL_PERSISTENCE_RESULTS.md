# Results and final decision: when do early PPO differences last?

30 December 2026. [Frozen protocol](RL_PERSISTENCE_PROTOCOL.md), [novelty assessment](RL_PERSISTENCE_NOVELTY.md). Raw output: `records/rl_fate/persistence/conf/analysis_output.txt`.

## Decision
**The frozen rule returned "develop". I nevertheless close this as a route to a substantial paper**, under the separate instruction to close if the contribution remains too incremental. This is a judgement made after seeing the results, not an outcome of the rule. The reasons are below so it can be challenged.

## Conduct
All 8 runs completed: 4 games, 80 fresh parents each, 2 learning rates, 3 copies. Running time was 6 h 50 min (limit 10 h), with no crashes or repeats. Frozen files were unchanged when the analysis ran.

## Preregistered results
| Game | Slope, full rate | Proportional slope, full rate | Extra spread at equal progress, quarter rate |
|---|---|---|---|
| Breakout | 0.52 [0.24, 0.88] | 0.34 [0.16, 0.58] | **0.100 [0.060, 0.143]** |
| Seaquest | 1.51 [1.17, 1.94] | 0.68 [0.53, 0.87] | -0.025 [-0.053, 0.003] |
| Space Invaders | 1.66 [1.19, 2.16] | 1.05 [0.76, 1.36] | 0.036 [0.0003, 0.069] |
| Snake | 4.26 [2.99, 6.17] | 1.49 [1.05, 2.17] | 0.080 [0.003, 0.182] |

Slope: points of lead at 320 updates per point of lead at 80. Brackets are 95% intervals.

| Hypothesis | Frozen verdict | Comment |
|---|---|---|
| H1 Seaquest's advantage lasts | Supported | Clear. It grows in points but shrinks relative to the average score |
| H1b Breakout's advantage shrinks | Supported | Clear |
| H2 Breakout keeps more spread at equal progress | Supported | Clear |
| H3 The same in at least 2 of 3 other games | **Supported, by a hair** | Space Invaders and Snake pass; Seaquest does not |
| H4 Persistence depends on the game | Supported | p < 0.00001 absolute, p = 0.0002 proportional |

## Fixed share (full rate / quarter rate)
| Game | 80 updates | 320 updates |
|---|---|---|
| Breakout | .57 / .79 | .19 / .70 |
| Seaquest | .91 / .97 | .71 / .77 |
| Space Invaders | .62 / .90 | .58 / .80 |
| Snake | .35 / .50 | .13 / .38 |

## Secondary comparisons (preregistered as reported only)
**Average score at 320 updates, full / quarter rate:** Breakout 16.5 / 14.9, Snake 6.1 / 5.2, Seaquest 4.2 / 5.1, Space Invaders 57.5 / 80.9. **The lower rate learned faster in Seaquest and Space Invaders.**

**Difference in spread relative to the mean, quarter minus full:**

| Game | Equal duration (320 updates) | Equal accumulated rate (quarter at 320, full at 80) |
|---|---|---|
| Breakout | 0.132 | 0.052 [0.018, 0.083] |
| Seaquest | -0.049 | -0.071 [-0.115, -0.016] |
| Space Invaders | -0.033 | -0.024 [-0.052, 0.002] |
| Snake | 0.104 | 0.127 [0.065, 0.179] |

Equal-duration figures have no intervals.

## Post hoc checks (not preregistered)
Code and output: `records/rl_fate/persistence/post/`. The 20-seed counts and equal-duration figures came from a one-off command.

1. **H3 is close to a coin toss.** Changing only the random seed of the bootstrap, Space Invaders passes in 11 of 20 repeats and Snake in 19 of 20. The frozen seed was one where both passed. Had Space Invaders failed, the rule would have said close.
2. **The test is slightly too lenient for these two games.** With no true difference it is wrongly positive about 4-5% of the time, not 2.5% (300 simulations each).
3. **Snake's result depends on the comparison level.** It clears zero only at the highest shared score. At 40% of the way there it is -0.024, and at 60% it is 0.002. Breakout is positive at every level tested.
4. **H4 is solid.** It survives leaving out any one game (all p < 0.01) and a log scale.
5. **"Leaders are just ahead in time" does not explain H4.** That account predicts full-rate slopes of roughly 0.4-0.5, 0.4-0.7, 0.4-0.5 and 1.5 in table order. Observed: 0.5, 1.5, 1.7, 4.3. It fits Breakout only. This is a rough approximation.

## Was the critical objection answered?
**Only partly, and my design had a gap.**

- The matched-progress test rules out "the lower rate is simply slower" in Breakout, where the effect is clear.
- In Space Invaders the objection was the wrong one: the lower rate reached the matched score in 138 updates, against 320. Less training after copying is itself a reason to retain more spread.
- In every game the quarter-rate agent has used **less accumulated learning rate** when scores match. Earlier work already links accumulated learning rate to memory of the start, so a positive result was partly expected. I should have weighted this comparison more heavily before freezing.
- At equal accumulated rate, the effect is positive in Breakout and Snake, negative in Seaquest and unresolved in Space Invaders. So neither simple account fits all games, but we have no explanation for the pattern.

## Publication readiness
**Independently supported, for this PPO and these games**
- Early advantages last to very different degrees in different games under identical training (H4). The Seaquest and Breakout patterns both replicated on fresh seeds.
- In Breakout, a lower rate keeps more spread at equal progress.

**Not established**
- That the learning-rate effect generalises beyond Breakout. The formal pass is too fragile to rely on, and Seaquest points the other way.
- That advantages are "reinforced" in general. Only Snake meets the preregistered standard, and by 320 updates only 13% of its variation is fixed by the parent.
- Any mechanism, or anything beyond PPO.

**Novel, as far as I found:** the persistence measurement for ordinary RL runs, and its dependence on the game. The learning-rate effect is mostly an extension of known results. The search was not exhaustive.

**Enough for a substantial paper? No.** The solid new result is that games differ, which the novelty assessment called too incremental on its own, before any data existed. The part meant to lift it above that is fragile and partly expected.

**Essential evidence still missing**
1. A factor measured *in advance* that predicts which games keep early advantages, tested on games not used to find it. Four games cannot supply this.
2. A second algorithm. The DQN attempt did not qualify, and is not being rescued.
3. A causal explanation of why games differ.

These amount to a new project, not a finishing step.

## Closure
No further games, seeds, conditions or reformulations. All data and negative results are kept. The solid findings could support a short, modest empirical report, with H3 described as fragile.
