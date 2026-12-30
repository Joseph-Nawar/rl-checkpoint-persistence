# Publication readiness, 30 December 2026

## Verdict: not ready for a full paper
The measurements are sound, but the claims are narrow and a recent paper has taken much of the conceptual novelty.

## What can be claimed now
| Claim | Evidence | Strength |
|---|---|---|
| In PPO on Snake, Seaquest, Breakout and Space Invaders, 52 to 92% of the final spread is already fixed a third of the way through | Preregistered; Breakout is a retest and Space Invaders was supplementary | Good, within selected small games |
| In those games, standard predictors trained on 120 return curves leave a gap of 0.43 to 0.66 | Preregistered; the gap shrinks somewhat with more runs | Moderate, and relative to those predictors |
| Lava Crossing is mostly predictable from its curve | Preregistered negative | Good |
| In Breakout and Seaquest, the outcome travels with the actor's weights | Rules written before running, after the replication | Good for two games; no mechanism |
| How long differences last varies by game and, in Breakout, with the learning rate | Mostly exploratory | Preliminary |
| Extends to DQN | One earlier non-support, one invalid test, one of three games qualified | **Not established** |

## Novelty, revised downwards
| Closest work | Overlap | Still open |
|---|---|---|
| [Pretraining Representation Lottery, 2026](https://arxiv.org/abs/2611.28777) | **Very close design, in supervised learning.** Seven pretrained models, 14 fine-tuning seeds each; the same kind of random-effects share (89.9%); loss explains little (R-squared 0.17); transplanting representations changes the outcome | RL, one continuous training process, when outcomes become fixed, whether they stay fixed, actor against critic |
| [MultiBERTs, 2021](https://arxiv.org/abs/2106.16163) | Differences between pretraining checkpoints drive much of the later variation | RL; time course (search summary only) |
| [RL Excursions, 2026](https://arxiv.org/abs/2606.04272) | Nearly identical training-reward curves hide diverging test outcomes between RL seeds in language models | No measurement of how much was fixed |
| [Do Deep Networks Forget Initialization?, 2026](https://arxiv.org/abs/2605.29152) | Learning rate and optimiser govern how long a starting point is remembered | RL and mid-training differences |
| [Where Does Forgetting Live in Actor-Critic?, 2026](https://arxiv.org/abs/2612.22921) | Protecting the actor preserves past performance best | Forgetting across tasks, not differences between seeds |
| [Bjorck et al., 2022](https://arxiv.org/abs/2110.11222), [FIRE PBT, 2021](https://arxiv.org/abs/2109.13800) | Seed variation; misleading early performance | As recorded earlier |

**"Equal-looking runs have different futures" is no longer new as an idea.** What appears unclaimed is the RL time course: when differences become fixed, whether they last or fade, what controls that, and that the actor carries them. I found no paper doing this, which is not proof that none exists. I read targeted parts of these papers, not every page.

## What reviewers would object to
1. Small games, tiny networks, one algorithm.
2. Games selected for measurable spread, so no general rate can be claimed.
3. The gap depends on the predictors. A stronger one, such as one reading network weights, might close it.
4. The most distinctive results, persistence and the learning rate, are exploratory.
5. No explanation of what in the actor's weights matters.

## Where it could go
- **Now:** at most a short workshop paper on PPO, framed as a measurement study.
- **For TMLR or the Reinforcement Learning Conference:** a preregistered confirmation of the persistence and learning-rate results on fresh seeds in several games, plus either a mechanism or a predictor that reads the network.
- **Recommendation:** make "when do early differences last, and what controls it?" the main question. It is furthest from the pretraining paper and needs no DQN claim. **Stop** if the fresh confirmation fails.
