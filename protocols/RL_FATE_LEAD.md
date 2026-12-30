# Lead: when is a reinforcement-learning run's fate decided?

29 December 2026. **Status: promising exploratory lead, not a confirmed finding.** All runs were local and free.

**Update, 30 December: this page is the exploratory stage. The replication is in [RL_FATE_REPLICATION.md](RL_FATE_REPLICATION.md).**

## Question
Identical RL agents that differ only in their random seed often end with very different scores. **When does that difference become fixed, can you see it at the time, and which part of the agent carries it?**

## Method
Train a set of runs. At a checkpoint, copy each run's full state several times and continue each copy with fresh randomness. If copies of one run end alike but differ from copies of other runs, the outcome was already fixed.
- **Fixed share:** the part of the final spread, after removing evaluation noise, that is explained by which run a copy came from.
- **Visible share:** how much of that fixed part the learning curve so far can predict (leave-one-out).

## Main result
MinAtar Breakout with 10% sticky actions, PPO, about 1M steps, 24 runs, 5 copies each.

| Point in training | Fixed share (95% interval) | Visible in the learning curve |
|---|---|---|
| Start (weights only) | 0.04 [-0.12, 0.22] | not applicable |
| 1/6 | 0.61 [0.35, 0.76] | about none (-0.16; adjusted 0.00 [-0.21, 0.55]) |
| 1/3 | 0.90 [0.76, 0.97] | 0.24 (adjusted 0.35 [0.05, 0.76]) |

The start-weight fate does not correlate with the later fate (r = -0.08 and -0.03).

## Attempts to break it
Rules were written before each run in `records/rl_fate/RULES.txt`.

| Threat | Outcome |
|---|---|
| Learning curves show it anyway | Survived. In the small setup it passed only narrowly (63% visible at 2/3 of training; 70% would have killed it) |
| Poorly tuned agent | Survived: 0.65 at 1/6 and 0.92 at 1/3 without sticky actions |
| Agents stuck in repeating loops | Survived sticky actions |
| Starting weights decide | Rejected in this setup |
| Only a head start | **Partly true.** With double the budget and a constant learning rate, early fate still correlated with the outcome (0.78, 0.55), but the fixed share fell to 0.39 and 0.14 |
| A few exceptional runs drive it | Weakened, not removed, in the small setup (0.55 to 0.29 at 2/3 after dropping the best 4 of 48) |

## Which part carries it (small, untuned setup without sticky actions only)
- At 2/3 of training, outcomes followed whoever supplied the actor weights (0.90, 0.91), not the critic (0.11, 0.03).
- At 1/6, giving ordinary agents the policy network of three "destined" agents raised breakthroughs (score above 8) from 4% to 60%. The value network gave 3%. The three agents were chosen for being extreme, then confirmed with fresh randomness.
- **No mechanism found.** My named guess, that destined agents already use the ball's trail, was weak at 1/6 (0.32) and failed at 1/3 (0.16).

## Other tasks (exploratory, small setup unless stated)
| Task | Pattern |
|---|---|
| CartPole, high learning rate | Almost never fixed (0.11 or less throughout): bad moments, not bad seeds |
| Acrobot, high learning rate | Fixed early (0.61 at 1/8) and visible; driven largely by stuck runs |
| Freeway | Fixed by 1/3 (0.75) and mostly visible |
| Space Invaders, tuned and sticky | Uninformative: evaluation noise too large |
| Asterix, tuned and sticky | Stopped: agents barely learned |

**So hidden early fate has been shown in one game only.**

## Closest work
| Work | Overlap | What it leaves open |
|---|---|---|
| [Bjorck et al. 2022](https://arxiv.org/abs/2110.11222) | Pairs of runs sharing weights and early experience barely correlate | Only the start of training. **The strongest precedent** |
| [When Do Models Admit They Are Wrong? 2026](https://arxiv.org/abs/2609.33220) | Branches language-model RL runs mid-training | Studies reporting behaviour, not when score outcomes become fixed |
| [Dormant but Not Diverging, 2026](https://arxiv.org/abs/2609.32819) | Forecasts which seeds diverge from early value growth | Divergence only; no branching or part swaps |
| [Fort et al. 2020](https://arxiv.org/abs/2010.15110), [Butterfly Effect 2025](https://arxiv.org/abs/2506.13234) | Same branching idea in supervised learning | Not RL outcomes |
| [Rahn et al. 2023](https://arxiv.org/abs/2309.14597) | Same-score policies can differ in stability | Not their future learning |
| [MF-PBT 2025](https://arxiv.org/abs/2506.03225) | Copying lucky agents helps | Does not measure when luck lasts |

Branching is **not** new. The possible contribution is the measurement over time, the gap between fixed and visible, and the part that carries it. Fort et al. was read through search summaries only. I found no paper that already does this, which is not proof that none exists.

## Likely reviewer objections
1. One small game, one algorithm, small fully connected networks.
2. "Early training matters" is expected. The hidden part must carry the paper.
3. A decaying learning rate strengthens lock-in, so the result may be about schedules.
4. No mechanism.
5. 24 runs give wide intervals, especially for the visible share.

## Next stage, with a stop rule
1. At least three more tasks with enough evaluation episodes, chosen before looking at fork results.
2. DQN as well as PPO. Its replay memory lets us ask whether data or network carries fate. A script exists but has never been run.
3. Constant and decaying learning rates side by side.
4. Fresh runs for the part swaps in the tuned setup.

**Stop if** fewer than two new tasks show a fixed share above 0.4 by 1/3 of training with less than half of it visible.
**If it holds:** a realistic target is the Reinforcement Learning Conference or TMLR. A larger venue would also need a mechanism or a practical use, such as choosing which runs to keep, and probably tests on bigger tasks.
