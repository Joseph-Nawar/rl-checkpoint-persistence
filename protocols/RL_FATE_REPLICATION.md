# Replication results: early-fixed, hidden outcomes in RL

30 December 2026. Follows the frozen [protocol](RL_FATE_PROTOCOL.md). The first-stage lead is in [RL_FATE_LEAD.md](RL_FATE_LEAD.md). All runs were local and free.

> **Correction, 30 December, after an [audit](RL_FATE_AUDIT.md).** Verdicts are unchanged. (1) "Hidden" below means "not predicted by the models tried" and is an upper limit. (2) The claim that the visible share levels off by 60 to 120 runs is wrong for Snake. With 600 runs and routine logs, more than half of the fixed part is visible in Snake, and just over half in Breakout. (3) Intervals for the hidden share leave out predictor-fitting uncertainty and are too narrow. (4) Seaquest persistence and the learning-rate test are exploratory.

## Verdict
**A narrower phenomenon under identifiable conditions.** It is more than an isolated Breakout result, but not a general law of reinforcement learning.

- **Where it holds:** PPO on games where skill builds up gradually. It replicated in Snake and Seaquest, and also appeared in Space Invaders and the Breakout retest.
- **Where it does not:** Lava Crossing, where a breakthrough shows up directly in the curve.
- **Not established beyond PPO:** Double DQN narrowly missed the threshold in Breakout. The Snake test was invalid because the agent barely learned.
- **How long it lasts** depends on the task and the learning rate.
- **Novelty:** the measurement appears new; the ingredients are not. This justifies more work but not yet a full paper.

## 1. Replication (fixed in advance)
PPO, about 1M steps, falling learning rate. 40 runs per task, copied 5 times at one third of training. The learning-curve model was trained on 120 separate runs.

- **Fixed:** share of the final spread explained by which run a copy came from, evaluation noise removed.
- **Visible:** share of that same spread the learning curve predicts.
- **Hidden:** fixed minus visible.

| Task | Role | Fixed | Visible | Hidden | Supports? |
|---|---|---|---|---|---|
| Snake | Decision | 0.52 [0.40, 0.63] | 0.10 [-0.01, 0.16] | 0.43 [0.31, 0.56] | Yes |
| Seaquest | Decision | 0.91 [0.82, 0.95] | 0.25 [-0.35, 0.54] | 0.66 [0.38, 1.21] | Yes |
| Lava Crossing | Decision | 0.92 [0.84, 0.98] | 0.81 [0.66, 0.91] | 0.11 [0.04, 0.23] | **No** |
| Space Invaders | Supplementary | 0.92 [0.85, 0.96] | 0.42 [0.24, 0.54] | 0.51 [0.39, 0.68] | Yes, not counted |
| Breakout | Retest | 0.91 [0.82, 0.96] | 0.39 [0.11, 0.56] | 0.52 [0.37, 0.75] | Yes, not a replication |

**Two of three decision tasks support the effect, so the rule to continue was met.**

- **Lava Crossing** is a goal-reaching task: a run has either broken through by one third or it has not, and the curve shows which.
- **Snake's** spread is small in absolute terms (mean 2.14, sd 0.25), and little was fixed at one sixth (0.19).
- Seaquest's visible share is very uncertain.
- Simulations before the runs showed these 95% intervals cover the truth only 83 to 98% of the time, so they are slightly too narrow.

### Is "hidden" just a weak baseline?
| Check | Result |
|---|---|
| Add routine logs (entropy, value loss, KL and others) | Hidden share stays at 0.33 (Snake), 0.58 (Seaquest), 0.57 (Space Invaders), 0.51 (Breakout) |
| More training runs for the predictor | Visible share levels off by 60 to 120 runs |
| Score each agent on 1,024 fresh episodes at the checkpoint (added later, exploratory) | Hidden share with the score alone: 0.28 (Snake), 0.47 (Seaquest), 0.34 (Space Invaders), 0.68 (Breakout) |

Precise scoring helps in three of the four tasks but does not close the gap. **The hidden share is relative to the predictors tried.** A better predictor, such as one that reads the network's weights, could shrink it.

## 2. Head start or lasting difference?
24 new runs per task, copied 4 times at the same point, then followed to three times the budget.

| Task and schedule | Fixed at 1x | Fixed at 3x | Spread, 3x / 1x | Frozen verdict |
|---|---|---|---|---|
| Breakout, constant | 0.69 | 0.28 [0.01, 0.54] | 0.66 | Partly |
| Breakout, falling over 3x | 0.76 | 0.65 [0.50, 0.74] | 1.56 | Persists |
| Lava Crossing, constant | 0.84 | 0.46 [0.11, 0.76] | 0.53 | Persists, barely |
| Lava Crossing, falling over 3x | 0.85 | 0.58 [0.34, 0.77] | 0.75 | Persists |
| Seaquest, constant (added after the replication) | 0.92 | 0.74 [0.52, 0.88] | 1.49 | Persists |

Under resampling, the constant-rate verdicts are fragile: Lava Crossing's "persists" held in 47% of resamples and Breakout's "partly" in 61%. The falling-rate verdicts held in 92% and 100%, and Seaquest's in 99%.

**The answer depends on the task.**
- **Breakout, constant rate:** weak runs largely catch up while the average keeps rising. The bottom third goes from 9.8 to 16.1, the top third from 13.3 to 17.2. That is mostly the same destination at different speeds.
- **Lava Crossing, constant rate:** late runs also break through, so the bottom third goes from 0.03 to 0.62.
- **Seaquest, constant rate:** the gap widens. The bottom third goes from 1.3 to 3.2, the top third from 3.2 to 6.1. This is not explained by the schedule within three times the budget.

The fixed share describes a budget and a schedule, not an agent's permanent destiny. Longer training could still close the Seaquest gap.

### Changing only the learning rate (added later; rule written before the run)
The same Breakout runs were copied at the same point and continued at a quarter of the rate.

| Budget | Fixed, full rate | Fixed, quarter rate | Difference in spread |
|---|---|---|---|
| 1x | 0.69 | 0.86 | 0.21 [-0.27, 0.68] |
| 2x | 0.42 | 0.77 | 0.80 [0.21, 1.56] |
| 3x | 0.28 | 0.69 | 1.06 [0.37, 1.92] |

This was a controlled intervention on paired runs, and it met its rule: **in Breakout, a lower rate after the copy point makes early differences last longer.** The cost is a lower average at 3x (15.5 against 16.8). It has been tested in one task only.

**Post hoc pattern:** the fixed share follows the *accumulated* learning rate after the copy point (rank correlation -0.95 in Breakout, -1.00 in Lava Crossing) more closely than training time (-0.65, -0.87). It does not carry over cleanly: at the same accumulated rate, Seaquest keeps 0.74 where Breakout keeps 0.28, and in Seaquest rate and time cannot be separated. These points share runs and were not predicted in advance, so this is a hypothesis.

## 3. Extension
### Which part carries it (tuned PPO, sticky actions)
All 40 runs were paired at random, not chosen for being extreme. Each hybrid takes one part from one run and everything else from another. 1.0 means the outcome follows that donor fully.

| Part swapped | Breakout: donor of part / rest | Seaquest: donor of part / rest |
|---|---|---|
| Actor weights | **0.93** [0.85, 1.03] / 0.05 | **1.01** [0.91, 1.13] / -0.03 |
| Actor weights and optimiser state | **0.98** [0.89, 1.05] / -0.11 | **0.94** [0.84, 1.02] / -0.11 |
| Actor optimiser state only | -0.05 / **0.95** [0.88, 1.04] | 0.03 / **1.05** [0.94, 1.16] |
| Critic weights and optimiser state | -0.02 / **0.92** [0.82, 1.01] | 0.02 / **1.04** [0.88, 1.14] |
| Game state only | 0.05 / **0.96** [0.88, 1.03] | 0.00 / **1.02** [0.92, 1.12] |

**In both games the outcome travels with the actor's weights.** The critic, optimiser memory and game state do not carry it. Hybrids scored about as well as intact runs, so the swaps did little damage. This locates the effect but does not explain what in the weights causes it.

### Second algorithm: Double DQN
| Task | Fixed | Visible | Hidden | Supports? |
|---|---|---|---|---|
| Breakout | 0.38 [0.16, 0.58] | 0.09 [-0.01, 0.14] | 0.30 [0.13, 0.47] | **No** (0.40 needed) |
| Snake | 0.22 [-0.17, 0.68] | 0.02 | 0.20 [-0.16, 0.68] | No, but the test is **invalid** |

- **Breakout** misses the fixed threshold by 0.02, and its interval spans it. By the rule this is a non-support; it does not show the effect is absent in DQN.
- **Snake** says nothing either way. DQN scored 0.10 there against PPO's 2.14. I had checked DQN's settings with ordinary runs on Breakout only, and should have done so on Snake too. I did not retune and retry.

## 4. Do learning curves make people discard good agents?
Exploratory, from saved data. Keep the better half of 40 runs at one third of training, then count how many of the eventual top quarter were thrown away. Chance is 50%.

| Task | Lost, by current score | Lost, by trained curve model |
|---|---|---|
| Snake | 34% [0, 70] | 24% |
| Seaquest | 25% [0, 50] | 25% |
| Breakout | 18% [0, 50] | 19% |
| Space Invaders | 14% [0, 40] | 11% |
| Lava Crossing | 1% [0, 10] | 3% |

Choosing by current score is much better than chance but does lose good agents. The intervals are wide. Judging runs by two trial copies loses 0 to 7%, but it costs more compute than finishing every run, so **it is a measuring tool, not a practical method.**

## 5. Is it new?
| Work | What it already shows | What it leaves open |
|---|---|---|
| [Bjorck et al. 2022](https://arxiv.org/abs/2110.11222) | Runs sharing weights and early experience barely correlate | Only the start of training |
| [Primacy bias, 2022](https://arxiv.org/abs/2205.07802) | Heavy early overtraining can do lasting damage | A deliberate extreme, not ordinary seed differences |
| [FIRE PBT, 2021](https://arxiv.org/abs/2109.13800) | Current performance misleads selection; continues training from copied weights to judge potential | Does not measure how much is fixed or hidden. **Closest to the "potential versus performance" idea** |
| [MF-PBT, 2025](https://arxiv.org/abs/2506.03225) | Cloning lucky agents helps | How long luck lasts |
| [Do Deep Networks Forget Initialization?, NeurIPS 2026](https://arxiv.org/abs/2605.29152) | In supervised learning, how long the initialisation scale is remembered depends on accumulated learning rate and optimiser. **Closest to the learning-rate result** | RL, mid-training differences, and hidden versus visible |
| [Fort et al. 2020](https://arxiv.org/abs/2010.15110), [Butterfly Effect, 2025](https://arxiv.org/abs/2506.13234) | Mid-training branching in supervised learning | RL outcomes |

- **Not new:** branching runs; "early training matters"; "current performance can mislead"; the general idea that accumulated learning rate controls forgetting.
- **Apparently new:** measuring over time how much of an ordinary RL run's outcome is fixed, how much of that is invisible in the curve, which part carries it, and how the later learning rate controls how long it lasts.

I found no paper that already measures this, which is not proof that none exists. Several recent papers were read only as abstracts or excerpts. The learning-rate literature got a short search and needs a full one.

## 6. Limits
- Small games, small fully connected networks, about 1M steps, one main algorithm.
- The first three persistence rules and the replication were fixed in advance. The precise-score check, learning-rate intervention, accumulated-rate pattern and discard analysis came later.
- `fate.py` gained one optional setting (`LR2F`) after freezing, used only for the learning-rate intervention. The replication ran on the frozen version, whose hash was checked before analysis.

- The first DQN Snake run ran out of memory and was repeated with the same seeds.

Data, scripts and logs: `records/rl_fate/v2/`.
