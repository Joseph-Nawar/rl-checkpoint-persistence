# When Do Early Learning Advantages Persist? An Empirical Investigation of Reinforcement Learning Training Dynamics

**Joseph Nawar**, independent researcher and project lead · 30 December 2026 · Version 1.0

> **Independent empirical research report. Not peer reviewed.** It has not been submitted to or accepted by any conference, workshop or journal.

## Abstract

Reinforcement-learning agents that differ only in their random seed often finish with very different scores. We ask when such a difference becomes fixed, how long it lasts, and what influences how long it lasts. We copy the complete state of partly trained agents, continue each copy with fresh randomness, and separate the variance that a copy inherits from its parent from the variance that arises later. In small games with Proximal Policy Optimization (PPO), 52% to 92% of the final variance was already fixed one third of the way through training. This met a rule fixed in advance in two of three decision tasks. Standard predictors given the return curve recovered only part of it in most tasks, but an audit showed that this gap is an upper limit that depends on the predictor and its training data. Exchanging network parts between randomly paired agents showed that the outcome followed the policy network's weights in both games tested. A second algorithm, Double DQN, did not pass our qualification rules in enough games, so nothing is claimed beyond PPO. In a final confirmatory study on fresh seeds (four games, 80 parents each), early advantages lasted to clearly different degrees across games trained identically: one point of early lead became 0.52 points later in Breakout and 4.26 in Snake. A lower learning rate kept more difference between agents at equal average score in Breakout. The frozen rule for extending this to other games was formally met, and the overall rule returned "develop", but the result was fragile: one of the two games it needed passed in only 11 of 20 bootstrap seeds. We therefore judged the contribution too incremental for a flagship paper and closed the programme. We report all negative and inconclusive results.

## 1. Motivation

Seed-to-seed variation is a well-known obstacle in reinforcement learning (RL) [1, 2, 3]. It is usually treated as noise to average away. It can also be asked *when* the variation arises. If two runs already differ in a way that will last, then early training matters and choosing between runs early could make sense. If later training erases the difference, it was only a head start.

A learning curve cannot settle this, because it shows one realised path. Our approach is to take a partly trained agent, copy it exactly, and train the copies onward with different random numbers. Copies that finish alike, but unlike the copies of other agents, share something that was already settled when they were copied.

The programme's final question was: *under what conditions do early differences between agents persist, and what determines whether later training erases or reinforces them?*

## 2. Related work and novelty

**Seed variability.** Henderson et al. [1] and Agarwal et al. [2] document how unreliable small numbers of seeds are. Bjorck et al. [4] found that pairs of runs sharing their initial weights and first experience barely correlate later. That concerns the very start of training; we study later points.

**Early training that leaves a mark.** Heavy overtraining on early data can cause lasting damage in RL [5], and early sensory deficits can be permanent in supervised networks [6]. Both impose an unusual disturbance. We study ordinary differences between seeds.

**Loss of plasticity.** Networks can lose the ability to keep learning [7], and the exploration noise of PPO policies affects this [8]. Large updates can also make PPO stagnate [9]. This work concerns average performance, not whether differences between runs last.

**Branching.** Training several copies from one checkpoint is an established method in supervised learning [10, 11, 12] and has been used mid-training in RL for language models [13]. **We do not claim branching as new.**

**A close design in supervised learning.** Yang and Park [14] show that models with similar pretraining loss can differ greatly after fine-tuning, that repeated fine-tuning of the same pretrained model mostly preserves its rank, and that transferring learned representations transfers the outcome. The idea that equal-looking models can have different futures is therefore not new either. A recent study of RL during language-model pretraining also reports nearly identical training-reward curves that precede different test outcomes [15].

**Learning rate and memory.** Das et al. [16] show in supervised learning that how long a network remembers the scale of its starting weights is governed by accumulated optimisation, including the summed learning rate for adaptive optimisers. **This makes "a lower learning rate preserves differences" an expected result**, and it shaped how we interpret Section 10.

**Selecting among runs.** Population-based methods copy promising agents, and it is known that current performance can mislead such selection [17, 18]. Component-level analysis in continual RL found that protecting the actor preserved past performance best [19]. Schaul et al. [20] explain how an agent's influence on its own data can create plateaus, a possible reason for lasting leads.

**What this study adds.** To our knowledge, the following had not been reported:

1. A measurement over training time of how much of an ordinary RL run's outcome is fixed, with later chance and evaluation noise removed.
2. A confirmatory test that the persistence of early advantages depends on the game when algorithm, learning rate and training length are the same.
3. A comparison of the effect of a lower learning rate at equal average score, equal duration and equal accumulated rate.

Our search was targeted rather than systematic, and several papers were read in extracts, not in full. Not finding a precedent does not prove that none exists.

## 3. Evidence levels

| Label | Meaning here |
|---|---|
| **Preregistered** | Hypotheses, thresholds, analysis code and seeds were written down and hashed before the runs they concern |
| **Rule set before running** | A decision rule was written before those runs, but after seeing earlier results, so it is weaker evidence |
| **Exploratory** | Questions or analyses suggested by data already seen |
| **Post hoc** | Checks made after a confirmatory result was known |

"Preregistered" means frozen **locally**. The protocols were not lodged with an external registry, so readers must rely on the file hashes and history in this repository, which is weaker than independent registration.

## 4. Method

### 4.1 Checkpoint branching

![Checkpoint branching](../figures/fig2_checkpoint_branching.png)

**Figure 1.** Checkpoint branching in the confirmatory study. Each parent is trained for 40 updates and copied exactly: weights, optimiser state, simulator state and step count. Only random keys change. Three parents are drawn; the study used 80 per game.

Tests confirmed that a copy given its parent's original key reproduces the parent exactly, and that copies with new keys diverge.

### 4.2 Fixed share

Let $Y_{ij}$ be the final score of copy $j=1,\dots,M$ of parent $i=1,\dots,N$, each the mean of 128 fresh evaluation episodes with estimated sampling variance $V_{ij}$. We use a one-way random-effects model:

$$Y_{ij} = \mu + a_i + c_{ij} + e_{ij},$$

where $a_i$ is the parent effect, $c_{ij}$ is chance after copying and $e_{ij}$ is evaluation noise. With $\bar Y_i$ the mean over the copies of parent $i$,

$$w = \frac{1}{N}\sum_{i} \frac{1}{M-1}\sum_{j}(Y_{ij}-\bar Y_i)^2, \qquad b = \mathrm{Var}_i(\bar Y_i) - \frac{w}{M}, \qquad e = \frac{1}{NM}\sum_{i,j} V_{ij}.$$

The total variance without evaluation noise is $T = b + w - e$, and the **fixed share** is

$$F = \frac{b}{T}.$$

$F$ near 1 means that the parent settles the outcome; $F$ near 0 means that later chance does. Sampling error can push estimates slightly outside the range from 0 to 1. **$F$ describes one algorithm, budget and learning-rate schedule. It does not show that a run's future is permanently determined.** $\sqrt{b}$ is called the **spread** between parents, set to zero when $b$ is negative.

### 4.3 Prediction gap

Let $p_i$ be a prediction of parent $i$'s outcome from what was observed up to the copy, made by a model trained on *separate* runs. The **prediction gap** is

$$H = \frac{1}{T}\left[\frac{1}{N}\sum_i(\bar Y_i-p_i)^2 - \frac{w}{M}\right], \qquad V = F - H.$$

$H$ depends on the family of predictors, their inputs and the number of training runs. This follows the idea of usable information [21]. It includes any failure of the predictor, so **$H$ is an upper limit on what is unpredictable from those inputs, not evidence of unpredictability.** $V$ is defined by subtraction and is not a separate estimate. It is negative when the predictor does worse than a constant.

The predictors were a constant, ridge regression, nearest neighbours, random forest, boosted trees and a Gaussian process. The best was chosen by cross-validation on the separate runs and applied once.

### 4.4 Persistence

Let $C(s,t)$ be the between-parent covariance of scores at two times, estimated only from products of *different* copies, so that chance shared within one copy cancels. With $s = 80$ and $t = 320$ updates after copying,

$$\beta = \frac{C(s,t)}{b_s}, \qquad \beta_{\text{prop}} = \beta\,\frac{\bar Y_s}{\bar Y_t}.$$

The **persistence slope** $\beta$ is the points of later lead per point of early lead. The **proportional slope** compares leads relative to the average score. A lead can grow in points while shrinking relative to a rising average, so we allow the unqualified word "reinforced" only when both exceed 1.

### 4.5 Separating persistence from slower learning

A lower learning rate produces smaller updates, so agents naturally change more slowly. That alone is not informative. Let $m$ be the highest average score that both conditions reach, and let $S_q(m)$ and $S_f(m)$ be the spreads, linearly interpolated between scoring times, when the quarter-rate and full-rate conditions have average $m$. The **matched-progress spread** is

$$D = \frac{S_q(m) - S_f(m)}{m}.$$

If a lower rate only slowed learning, a quarter-rate agent would resemble a full-rate agent at an earlier time and $D$ would be 0. In simulations of exactly that case, made before freezing, $D$ averaged 0.000 and was wrongly declared positive 2.5% of the time. We also compare the conditions at equal duration, and at equal accumulated learning rate (quarter rate after 320 updates against full rate after 80).

### 4.6 Uncertainty

Parents are the independent units. Intervals are 95% percentile bootstrap intervals from 4,000 resamples of whole parents, unless stated otherwise. Differences in slope between games were tested with Cochran's $Q$ and inverse-variance weights,

$$Q=\sum_g \frac{(\hat\beta_g-\bar\beta)^2}{\mathrm{SE}_g^2},$$

compared with a chi-squared distribution on 3 degrees of freedom. In simulations with four equal slopes this test was falsely significant about 5% of the time, and slope intervals covered the truth 93% of the time.

### 4.7 Agents and environments

| Setting | PPO | Double DQN |
|---|---|---|
| Networks | Separate actor and critic, two layers of 64 units, tanh | Two layers of 64 units, ReLU |
| Parallel environments | 64, with 128 steps per update | 32 |
| Optimiser | Adam, gradient norm clipped at 0.5 | Adam, gradient norm clipped at 10 |
| Learning rate | 0.005 (Lava Crossing 0.0025) | Tuned in Section 9 |
| Other settings | 4 epochs, 8 minibatches, discount 0.99, GAE 0.95, clip 0.2, entropy 0.01 | Replay 50,000, batch 64, discount 0.99, exploration falling to 2% |
| Budget | 983,040 steps (120 updates) | 983,040 steps |

PPO [22] and Double DQN [23] were written in JAX. Breakout, Seaquest and Space Invaders are the MinAtar games [24] in Pgx [25], where the previous action repeats with probability 10%. Snake comes from Jumanji [26] and Lava Crossing (S9N2) from NAVIX [27]. The first exploratory stage used the MinAtar games in Gymnax [28]. Everything ran on one Apple M5 laptop with 16 GB of memory, at no cost.

**How games were chosen.** Games had to be learnable and to show more spread between runs than evaluation error. Asterix, Freeway, Pong, DoorKey, MetaMaze, KeyCorridor and Craftax were screened and not used. Results therefore describe games where runs differ measurably. Screening on spread probably favours games with a high $F$, so **how common the effect is across games cannot be estimated from this sample.**

## 5. Exploratory findings

**Status: exploratory.** Kill rules were written before most runs and are in `experiments/exploratory/RULES.txt`.

In a small, untuned Breakout setup (48 parents), $F$ rose from 0.00 at the start to 0.55 at two thirds of training. A tuned version gave 0.65 at one sixth of training and 0.92 at one third. With 10% repeated actions (24 parents, 5 copies), the numbers were:

| Point in training | F | Share of the fixed part predicted by the curve (leave-one-out) |
|---|---:|---:|
| Start, weights only | 0.04 [-0.12, 0.22] | not applicable |
| One sixth | 0.61 [0.35, 0.76] | -0.16 |
| One third | 0.90 [0.76, 0.97] | 0.24 |

The outcomes associated with the starting weights did not correlate with those associated with the later checkpoints (r = -0.08 and -0.03).

Other tasks behaved differently. In CartPole at a high learning rate almost nothing was ever fixed. In Acrobot the outcome was fixed early but was visible, driven by runs that had got stuck. In Freeway it was fixed early and mostly visible. Space Invaders was uninformative because of evaluation noise, and an Asterix run was stopped because agents barely learned. The named mechanism we tested, use of the ball's trail in Breakout, was not supported.

## 6. Preregistered PPO replication

**Status: preregistered.** Each task used 40 new parents with 5 copies each, copied at one third of training (primary) and one sixth (secondary). Another 120 separate runs trained the predictors. A decision task supports the effect if $F > 0.40$, $V < F/2$ and the 95% interval for $H$ lies above 0.10. The programme continued only if at least two of the three decision tasks did so.

![Replication](../figures/fig5_replication.png)

**Figure 2.** Fixed and predicted shares when agents are copied at one third of training. Dots are estimates and lines are 95% intervals over parents. The DQN row is a later extension, not part of the replication.

**Table 1.** Replication results. "H with logs" adds routine training logs, such as entropy and value loss, to the returns.

| Task | Role | Fixed, F | Predicted, V | Gap, H | H with logs | Meets rule |
|---|---:|---:|---:|---:|---:|---:|
| Snake | Decision | 0.52 [0.40, 0.63] | 0.10 [-0.01, 0.16] | 0.43 [0.31, 0.56] | 0.33 | Yes |
| Seaquest | Decision | 0.91 [0.82, 0.95] | 0.25 [-0.35, 0.54] | 0.66 [0.38, 1.21] | 0.58 | Yes |
| Lava Crossing | Decision | 0.92 [0.84, 0.98] | 0.81 [0.66, 0.91] | 0.11 [0.04, 0.23] | 0.13 | No |
| Space Invaders | Supplementary | 0.92 [0.85, 0.96] | 0.42 [0.24, 0.54] | 0.51 [0.39, 0.68] | 0.57 | Yes |
| Breakout | Retest | 0.91 [0.82, 0.96] | 0.39 [0.11, 0.56] | 0.52 [0.37, 0.75] | 0.51 | Yes |
| Breakout (DQN) | Extension | 0.38 [0.16, 0.58] | 0.09 [-0.01, 0.14] | 0.30 [0.13, 0.47] | 0.39 | No |

Snake and Seaquest supported the effect, so the rule was met. **Lava Crossing did not**: a run has either broken through by one third of training or it has not, and the curve shows which. Space Invaders and the Breakout retest met the criteria but were not counted. Seaquest's predicted share is very uncertain. Snake's spread is small in absolute terms (mean 2.14, standard deviation 0.25 between runs), and only 0.19 of its variance was fixed at one sixth of training.

## 7. Audit and the limits of the predictors

**Status: post hoc audit.** The rule for the extra-runs check was written before those runs. Original verdicts were not changed.

A separate implementation reproduced $F$ and $H$ to four decimals on all seven data sets, and no information leak was found. The audit did find substantive problems.

**The rule can support an effect that does not exist.** We gave real curves invented outcomes that were completely determined by the curve, so the true gap was zero. For linear patterns the rule was wrong in 1% of trials or fewer. A moderately curved pattern misled a later version of the test in 17% of trials with Snake curves and 120 training runs, and in none with 320 or more. For a deliberately complicated pattern it was wrong in 61% (Snake curves) and 36% (Seaquest curves) of trials.

**More training runs shrink the gap.** An early statement that predictions had levelled off by 60 to 120 runs was wrong for Snake.

**Table 2.** The prediction gap with more training runs for the predictor.

| Task and inputs | H, original 120 | H, 240 | H, 480 | H, 600 | V, 600 | Meets rule at 600 |
|---|---:|---:|---:|---:|---:|---:|
| Snake, returns | 0.43 | 0.37 | 0.36 | 0.35 [0.23, 0.51] | 0.17 | Yes |
| Snake, returns and logs | 0.33 | 0.25 | 0.24 | 0.23 [0.12, 0.35] | 0.30 | No |
| Breakout, returns | 0.52 | 0.47 | 0.46 | 0.48 [0.29, 0.77] | 0.43 | Yes |
| Breakout, returns and logs | 0.51 | 0.44 | 0.43 | 0.43 [0.23, 0.77] | 0.48 | No |

With routine logs and 600 runs, **neither game still met the original criteria.** The defensible statement is narrow: much of the final variance was not predicted *from the return curve by these standard models at this sample size*.

![Predictor limits](../figures/fig7_predictor_limits.png)

**Figure 3.** (a, b) The gap shrinks as the predictor sees more runs. (c) How often the criteria are wrongly met when a complicated pattern is fully determined by the curve, using 80 parents and 4 copies.

**Other findings**

- Intervals for $H$ left out the uncertainty of fitting the predictor and were too narrow. Verdicts did not change.
- Copies in Snake had shared the simulator's own random key, against the protocol. Refreshing every key gave F = 0.57 instead of 0.52, and the criteria were still met. The primary analysis was not replaced.
- Scoring each agent on 1,024 fresh episodes at the copy (exploratory) reduced the gap in three of four tasks but did not remove it.
- The persistence intervals in Section 10.1, with 24 parents, cover the truth 89% to 93% of the time, not 95%.

## 8. Which part of the agent carries the outcome?

**Status: rule set before running, after the replication.** All 40 parents were paired at random in each game. Each hybrid took one component from one agent and everything else from another, then finished training. We regressed the hybrid's score on both donors' separately measured outcomes, corrected for measurement error. A weight of 1 means that the result follows that donor completely.

![Transplants](../figures/fig6_transplants.png)

**Figure 4.** Whose outcome a hybrid agent follows. Lines are 95% intervals.

**Table 3.** Transplant results.

| Part moved | Breakout: part donor | Breakout: rest donor | Seaquest: part donor | Seaquest: rest donor |
|---|---:|---:|---:|---:|
| Actor weights | 0.93 [0.85, 1.03] | 0.05 [-0.04, 0.14] | 1.01 [0.91, 1.13] | -0.03 [-0.16, 0.08] |
| Actor weights and optimiser state | 0.98 [0.89, 1.05] | -0.11 [-0.24, 0.01] | 0.94 [0.84, 1.02] | -0.11 [-0.19, -0.04] |
| Actor optimiser state only | -0.05 [-0.15, 0.05] | 0.95 [0.88, 1.04] | 0.03 [-0.13, 0.14] | 1.05 [0.94, 1.16] |
| Critic weights and optimiser state | -0.02 [-0.12, 0.07] | 0.92 [0.82, 1.01] | 0.02 [-0.06, 0.14] | 1.04 [0.88, 1.14] |
| Game state only | 0.05 [-0.03, 0.15] | 0.96 [0.88, 1.03] | 0.00 [-0.11, 0.08] | 1.02 [0.92, 1.12] |

In both games **the outcome followed the actor's weights**, not the critic, the optimiser's memory or the game state. Hybrids scored about as well as intact agents. The exchange is an intervention, so within these two games it supports a causal statement about *which component carries* the difference. It does not explain what in the weights matters. Each agent appears in two pairs. Allowing for that widens the intervals, for example to 0.93 ± 0.13 for Breakout actor weights, without changing the conclusion.

## 9. Double DQN: not established

**First test (rule set before running).** On Breakout, $F$ was 0.38 [0.16, 0.58], below the required 0.40. By the rule this is a non-support. With about 56% power at a true value of 0.50 it was also inconclusive, and does not show that the effect is absent. On Snake the test was **invalid**: DQN scored 0.10 against 2.14 for PPO, because its settings had been checked on Breakout only.

**Qualification (Stage A, rules fixed first).** Eight settings per game were tried on eight development runs each. The best setting then had one attempt on 16 fresh runs, and had to pass five requirements.

**Table 4.** Median score for each tuning setting, with 2% exploration.

| Learning rate, gradient steps | Breakout | Snake | Seaquest |
|---|---:|---:|---:|
| 0.0001, 1 | 3.30 | 0.16 | 0.59 |
| 0.00025, 1 | 5.18 | 0.20 | 0.77 |
| 0.0005, 1 | 7.13 | 0.24 | 1.17 |
| 0.001, 1 | 7.98 | 0.21 | 0.86 |
| 0.0001, 2 | 4.02 | 0.18 | 0.63 |
| 0.00025, 2 | 6.90 | 0.25 | 1.72 |
| 0.0005, 2 | 8.39 | 0.30 | 2.32 |
| 0.001, 2 | 10.14 | 0.33 | 1.05 |

| Requirement | Breakout | Snake | Seaquest |
|---|---|---|---|
| Median score, against the score needed | 10.03 against 5.78, pass | 0.28 against 1.08, **fail** | 2.10 against 1.15, pass |
| At least 14 of 16 runs above untrained agents | 16, pass | 16, pass | 16, pass |
| Still improving after the copy point | pass | **fail** | pass |
| Under 5% of games at the step limit | 0%, pass | 20%, **fail** | 0%, pass |
| Spread at least twice the evaluation error | 1.05 against 1.14, **fail** | **fail** | 0.82 against 0.29, pass |
| **Outcome** | **Does not qualify** | **Does not qualify** | **Qualifies** |

Two qualifying games were required, so the frozen Stage B experiment **was never run**. Breakout was a near miss on a criterion that depends partly on our choice of 128 evaluation episodes. We noticed this only after the result, so the verdict stands. **Nothing in this report is claimed for DQN.**

## 10. Persistence and the learning rate

### 10.1 First persistence experiments

**Status: mixed.** Breakout and Lava Crossing under both schedules were preregistered. Seaquest and the quarter-rate condition were added after seeing earlier results and are exploratory. The slopes were calculated later and are exploratory throughout. Each condition used 24 parents with 4 copies; "1x" is the original budget.

**Table 5.** First persistence experiments.

| Task and later schedule | F at 1x | F at 3x | Spread ratio, 3x/1x | Slope | Proportional slope |
|---|---:|---:|---:|---:|---:|
| Breakout, constant | 0.69 | 0.28 [0.01, 0.54] | 0.66 | 0.40 [0.03, 0.83] | 0.27 [0.02, 0.56] |
| Breakout, quarter rate | 0.86 | 0.69 [0.49, 0.83] | 1.15 | 0.79 [0.43, 1.18] | 0.58 [0.31, 0.89] |
| Breakout, decay over 3x | 0.76 | 0.65 [0.50, 0.75] | 1.56 | 1.48 [1.13, 1.95] | 0.90 [0.68, 1.20] |
| Lava Crossing, constant | 0.84 | 0.46 [0.10, 0.76] | 0.53 | 0.39 [0.19, 0.61] | 0.24 [0.10, 0.42] |
| Lava Crossing, decay over 3x | 0.85 | 0.58 [0.34, 0.76] | 0.75 | not computed | not computed |
| Seaquest, constant | 0.92 | 0.74 [0.52, 0.87] | 1.49 | 1.27 [0.98, 1.94] | 0.59 [0.44, 0.84] |

Early differences faded substantially in Breakout at a constant rate and lasted in Seaquest. A quarter learning rate after copying slowed the fading in Breakout. Across schedules in Breakout and Lava Crossing, $F$ tracked accumulated learning rate more closely than training time (rank correlations -0.95 against -0.65, and -1.00 against -0.87). In Seaquest it did not (-0.80 against -0.95, from only four points).

### 10.2 Confirmatory design

**Status: preregistered**, on seeds never used before. Four games: every game where PPO had met the replication criteria. In each, 80 parents were trained for 40 updates at a constant rate and copied three times into each of two conditions, continuing at the **full** or at **one quarter** of the learning rate for 320 more updates. The conditions shared parents and future random keys. Lava Crossing was excluded in advance because a success-or-failure score largely ties the spread to the average.

| Hypothesis | Supported if |
|---|---|
| H1: Seaquest's early advantage lasts | Interval for its slope above 0.5 |
| H1b: Breakout's early advantage shrinks | Interval for its slope below 1 |
| H2: Breakout keeps more spread at equal average score with the lower rate | Interval for $D$ above 0 |
| **H3: The same holds elsewhere** | H2's criterion met in at least 2 of the other 3 games |
| **H4: Persistence depends on the game** | Slopes differ across games, absolute and proportional, both p < 0.05 |

H1, H1b and H2 confirm exploratory results. H3 and H4 were the distinctive hypotheses. **Decision rule: develop the direction further if both H3 and H4 are supported; otherwise close it.**

### 10.3 Confirmatory results

![Persistence by game](../figures/fig1_persistence_by_game.png)

**Figure 5.** How much of an early advantage remains after 320 updates, at the full learning rate. Lines are 95% intervals over 80 parents.

**Table 6.** Persistence slopes.

| Game | Slope, full rate | Proportional slope, full rate | Slope, quarter rate | Proportional slope, quarter rate |
|---|---:|---:|---:|---:|
| Breakout | 0.52 [0.24, 0.88] | 0.34 [0.16, 0.58] | 1.20 [0.94, 1.46] | 0.85 [0.66, 1.05] |
| Seaquest | 1.51 [1.17, 1.94] | 0.68 [0.52, 0.87] | 1.26 [0.92, 1.63] | 0.55 [0.40, 0.72] |
| Space Invaders | 1.66 [1.19, 2.16] | 1.05 [0.76, 1.36] | 0.95 [0.79, 1.13] | 0.53 [0.44, 0.63] |
| Snake | 4.26 [2.99, 6.17] | 1.48 [1.05, 2.17] | 3.17 [1.44, 5.68] | 1.23 [0.56, 2.19] |

![Training after copying](../figures/fig3_training_after_copying.png)

**Figure 6.** Average score, spread between parents and fixed share after copying. Bands are 95% intervals. Estimates of $F$ can exceed 1 slightly; the axis is cut at 1.08.

**Table 7.** Scores, spreads and fixed shares at 80 and 320 updates, each as full rate / quarter rate.

| Game | Mean, 80 | Mean, 320 | Spread, 80 | Spread, 320 | F, 80 | F, 320 |
|---|---:|---:|---:|---:|---:|---:|
| Breakout | 10.9 / 10.6 | 16.5 / 14.9 | 1.59 / 2.15 | 1.10 / 2.96 | 0.57 / 0.79 | 0.19 / 0.70 |
| Seaquest | 1.9 / 2.2 | 4.2 / 5.1 | 0.61 / 0.66 | 1.26 / 1.27 | 0.91 / 0.97 | 0.71 / 0.77 |
| Space Invaders | 36.3 / 45.1 | 57.5 / 80.9 | 4.16 / 7.20 | 7.06 / 7.28 | 0.62 / 0.90 | 0.58 / 0.80 |
| Snake | 2.1 / 2.0 | 6.1 / 5.2 | 0.19 / 0.19 | 0.70 / 1.13 | 0.35 / 0.50 | 0.13 / 0.38 |

![Learning rate](../figures/fig4_learning_rate.png)

**Figure 7.** Effect of the lower rate on relative spread (a) at equal average score, the primary comparison, and (b) at equal accumulated learning rate. (c) Post hoc: the lower limit of panel a's interval when only the bootstrap seed changes. Hollow points would fail the criterion.

**Table 8.** Difference in relative spread, quarter rate minus full rate. Positive values mean that the lower rate keeps more difference between agents.

| Game | Equal average score (primary) | Equal accumulated rate | Equal duration, 320 updates |
|---|---:|---:|---:|
| Breakout | 0.100 [0.060, 0.143] | 0.052 [0.018, 0.083] | 0.132 [0.091, 0.186] |
| Seaquest | -0.025 [-0.053, 0.003] | -0.071 [-0.115, -0.016] | -0.049 [-0.081, -0.016] |
| Space Invaders | 0.036 [0.000, 0.069] | -0.024 [-0.052, 0.002] | -0.033 [-0.062, -0.003] |
| Snake | 0.080 [0.003, 0.182] | 0.127 [0.065, 0.179] | 0.104 [0.033, 0.200] |

The equal-duration intervals were calculated after the results were known.

| Hypothesis | Frozen verdict | Our reading |
|---|---|---|
| H1 | Supported | Clear. Seaquest's lead grows in points but shrinks relative to the average |
| H1b | Supported | Clear |
| H2 | Supported | Clear |
| H3 | **Supported** | **Fragile.** Space Invaders and Snake pass; Seaquest does not |
| H4 | Supported | Clear. p < 0.00001 absolute and p = 0.0002 proportional |

Only Snake meets the standard for the word "reinforced", and even there the parent fixes just 13% of the variance by 320 updates at the full rate.

**The frozen decision rule returned "develop".**

### 10.4 Post hoc checks

**Status: post hoc.**

- **H3 is highly sensitive to the bootstrap seed.** The lower limit for Space Invaders was 0.0003. Changing only the bootstrap seed, it passed in 11 of 20 repeats, and Snake in 19 of 20. Had Space Invaders failed, the rule would have returned "close".
- **The test is slightly lenient here.** With no true difference and each game's own noise, it was wrongly positive in 4.7% of simulations for Space Invaders and 4.3% for Snake, instead of 2.5%.
- **Snake's result depends on the score at which conditions are matched.** The estimate is -0.024 at 40% of the way to the highest shared score, 0.002 at 60% and 0.080 at the top. Breakout is positive at every level tested.
- **H4 is robust.** On a log scale it holds with any one game left out (all p < 0.01).
- **A simple head start does not explain H4.** If leading agents were only a fixed time ahead, slopes would follow the shape of the average curve. That predicts roughly 0.4 to 0.5 in Breakout, 0.4 to 0.7 in Seaquest, 0.4 to 0.5 in Space Invaders and 1.5 to 1.6 in Snake. It fits Breakout only. This is a rough approximation.

### 10.5 Is it only slower learning?

The matched-progress test rules out plain slowing in Breakout, but the design had a gap that we recognised only afterwards. In every game the quarter-rate agents had used **less accumulated learning rate** when the averages matched, and earlier work already links that quantity to memory of the starting point [16]. A positive result was therefore partly expected.

In Space Invaders the slower-learning objection did not apply, because the lower rate learned *faster*. It reached the matched score in 138 updates instead of 320, which leaves less time for differences to fade.

At equal accumulated rate the effect is positive in Breakout and Snake, negative in Seaquest and unresolved in Space Invaders. Neither simple account fits all four games, and we have no explanation for the pattern.

## 11. Decision and publication readiness

Two judgements must be kept apart.

1. **The frozen decision rule returned "develop".** That is the preregistered outcome and it is not revised here.
2. **The later publication-readiness judgement was to close the programme as a flagship project.** It was made after seeing the results. H4 is solid, but the novelty assessment had stated *before* the data existed that "games differ" would be too incremental alone. H3, which was meant to lift the contribution above that, is fragile and partly expected.

A stronger paper would need a factor measured *in advance* that predicts which games keep early advantages, tested on games not used to find it; a second algorithm; and a causal explanation. That would be a new project.

## 12. Negative and inconclusive results

| Result | Status |
|---|---|
| Lava Crossing did not support the replication | Negative, preregistered |
| With 600 runs and routine logs, Snake and Breakout no longer met the original criteria | Negative, rule set before running |
| DQN on Breakout: F = 0.38, below 0.40 | Non-support, and underpowered |
| DQN on Snake, first test | Invalid; agent settings were not validated for this game |
| DQN Stage A: one of three games qualified | Negative; Stage B not run |
| Seaquest did not keep more spread at equal progress with the lower rate | Interval includes zero; estimate negative |
| Seaquest kept *less* relative spread at equal accumulated rate and at equal duration | Opposite to Breakout |
| H3 | Formally supported, fragile |
| Named mechanism in Breakout (the ball's trail) | Not supported |
| Space Invaders and Asterix, first stage | Uninformative |
| Lava Crossing's "persists" verdict at a constant rate | Held in only 47% of resamples |

## 13. Limitations and future directions

**Limitations**

- **Scale.** Small games, networks with two layers of 64 units, about one to three million steps, and one algorithm with positive results.
- **Selection.** Games were chosen for measurable spread, and only four entered the confirmatory study.
- **Predictors.** $H$ depends on the models tried. A better one, such as one that reads the weights, might close the gap.
- **Two learning rates.** Only a full and a quarter rate were tested in the confirmatory study.
- **Intervals.** Percentile bootstrap intervals were slightly too narrow in several settings.
- **Preregistration was local, and the audit was internal.** The audit was conducted within the project by the same means as the study itself (Section 14). It is not an independent review.
- **Expert review.** The code and derivations have not been checked line by line by an independent expert.
- **Reproduction.** The *analyses* were re-run from saved scores in a clean environment. **The training experiments have not been independently reproduced.**

**Future directions, none of them started:** measure candidate factors, such as the shape of the learning curve or the diversity of visited states, before testing persistence in new games; compare conditions at equal accumulated rate as the primary analysis; test larger networks and other algorithms; and predict outcomes directly from actor weights.

## 14. Contributions and acknowledgement

**Joseph Nawar** led the research. This comprised:

- setting the central research question, scope and evidence standards, and selecting the hypotheses to be tested;
- commissioning the replication, the constant-rate and longer-budget experiments, the component transplants, the DQN qualification and the confirmatory study;
- requiring held-out predictor baselines, fresh confirmatory seeds and protocols frozen before outcomes were examined;
- challenging the methodology, including the interpretation of $H$, the adequacy of the predictor training set, the statement of statistical power, and the objection that a lower learning rate merely slows learning (Section 4.5);
- evaluating the findings, setting the criterion for closing the programme, and taking the final decision to close it.

**Acknowledgement of AI assistance.** Claude (Anthropic), used through Claude Code under the author's direction, carried out the literature search, the initial exploration that identified the topic, detailed study design (including formal thresholds), software implementation, execution of the experiments, statistical analysis and internal audit, and drafted the protocols and this report. The author takes responsibility for the published work.

## 15. Reproduction and data provenance

Full instructions are in [REPRODUCE.md](../REPRODUCE.md). In short, with Python 3.12:

```bash
pip install -r requirements-analysis.txt
python analysis/reproduce.py
python analysis/compute_results.py
python analysis/make_figures.py
python analysis/check_report.py
```

All raw scores come from runs made for this study on 29 and 30 December 2026 on one laptop. No third-party dataset is included. Seeds and launch commands for every experiment are in [EXPERIMENTS.md](../EXPERIMENTS.md). Saved agent weights (184 MB) are not included.

**Corrections to earlier documents.** The historical records are kept as written. In this report, Snake's proportional slope is 1.48 and the lower limit of Seaquest's is 0.52; [the results note](../protocols/RL_PERSISTENCE_RESULTS.md) shows 1.49 and 0.53 because already rounded output was rounded again. A few interval limits from the replication stage differ by 0.01 because of bootstrap random order.

## References

1. Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., Meger, D. (2018). Deep Reinforcement Learning that Matters. *AAAI*. [arXiv:1709.06560](https://arxiv.org/abs/1709.06560).
2. Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., Bellemare, M. G. (2021). Deep Reinforcement Learning at the Edge of the Statistical Precipice. *NeurIPS*. [arXiv:2108.13264](https://arxiv.org/abs/2108.13264).
3. Patterson, A., Neumann, S., White, M., White, A. (2024). Empirical Design in Reinforcement Learning. *JMLR*. [arXiv:2304.01315](https://arxiv.org/abs/2304.01315).
4. Bjorck, J., Gomes, C. P., Weinberger, K. Q. (2022). Is High Variance Unavoidable in RL? A Case Study in Continuous Control. *ICLR*. [arXiv:2110.11222](https://arxiv.org/abs/2110.11222).
5. Nikishin, E., Schwarzer, M., D'Oro, P., Bacon, P.-L., Courville, A. (2022). The Primacy Bias in Deep Reinforcement Learning. *ICML*. [arXiv:2205.07802](https://arxiv.org/abs/2205.07802).
6. Achille, A., Rovere, M., Soatto, S. (2017). Critical Learning Periods in Deep Neural Networks. arXiv preprint. [arXiv:1711.08856](https://arxiv.org/abs/1711.08856).
7. Klein, T., Luther, C., McAuliffe, M., Miklautz, L., Plant, C., Tschiatschek, S. (2024). Plasticity Loss in Deep Reinforcement Learning: A Survey. arXiv preprint. [arXiv:2411.04832](https://arxiv.org/abs/2411.04832).
8. Grieco, A. V., D'Elia, E., Caldarelli, E., Camoriano, R. (2026). Bridging Exploration and Loss of Plasticity in On-Policy Reinforcement Learning. arXiv preprint. [arXiv:2610.36309](https://arxiv.org/abs/2610.36309).
9. Beukman, M., Khetarpal, K., Zheng, Z., Dabney, W., Foerster, J., Dennis, M., et al. (2026). Preventing Learning Stagnation in PPO by Scaling to 1 Million Parallel Environments. *RLC*. [arXiv:2603.06009](https://arxiv.org/abs/2603.06009).
10. Fort, S., Dziugaite, G. K., Paul, M., Kharaghani, S., Roy, D. M., Ganguli, S. (2020). Deep learning versus kernel learning: an empirical study of loss landscape geometry and the time evolution of the Neural Tangent Kernel. *NeurIPS*. [arXiv:2010.15110](https://arxiv.org/abs/2010.15110).
11. Frankle, J., Dziugaite, G. K., Roy, D. M., Carbin, M. (2020). Linear Mode Connectivity and the Lottery Ticket Hypothesis. *ICML*. [arXiv:1912.05671](https://arxiv.org/abs/1912.05671).
12. Kwok, D., Altıntaş, G. S., Raffel, C., Rolnick, D. (2025). The Butterfly Effect: Neural Network Training Trajectories Are Highly Sensitive to Initial Conditions. *ICML*. [arXiv:2506.13234](https://arxiv.org/abs/2506.13234).
13. Feng, S. Y., Goodman, N. D., Frank, M. C., Hubinger, E., Bogdan, P. C., Lampinen, A. (2026). When Do Models Admit They Are Wrong? Failure Disclosure Is Unstable Under Reinforcement Learning. arXiv preprint. [arXiv:2609.33220](https://arxiv.org/abs/2609.33220).
14. Yang, F., Park, C. F. (2026). Pretraining Representation Lottery Determines Fine-tuning Generalization. arXiv preprint. [arXiv:2611.28777](https://arxiv.org/abs/2611.28777).
15. Bansal, R., Mohri, C., Qin, T., Alvarez-Melis, D., Kakade, S. (2026). RL Excursions during Pre-Training: Re-examining Policy Optimization for LLM training. arXiv preprint. [arXiv:2606.04272](https://arxiv.org/abs/2606.04272).
16. Das, M., Beneventano, P., Dey, S., McKinley, G. H., Poggio, T. (2026). Do Deep Networks Forget Initialization? A Forgetting-Time View of Practical Inductive Bias. *NeurIPS*. [arXiv:2605.29152](https://arxiv.org/abs/2605.29152).
17. Dalibard, V., Jaderberg, M. (2021). Faster Improvement Rate Population Based Training. arXiv preprint. [arXiv:2109.13800](https://arxiv.org/abs/2109.13800).
18. Doulazmi, W., Lehuger, A., Toromanoff, M., Charraut, V., Buhet, T., Moutarde, F. (2025). Multiple-Frequencies Population-Based Training. *RLC*. [arXiv:2506.03225](https://arxiv.org/abs/2506.03225).
19. Shin, K., Jeong, C.-H., Sul, H., Zhang, B.-T. (2026). Where Does Forgetting Live in Actor-Critic? Component-Wise Diagnosis and Targeted Protection in Continual Reinforcement Learning. arXiv preprint. [arXiv:2612.22921](https://arxiv.org/abs/2612.22921).
20. Schaul, T., Borsa, D., Modayil, J., Pascanu, R. (2019). Ray Interference: a Source of Plateaus in Deep Reinforcement Learning. arXiv preprint. [arXiv:1904.11455](https://arxiv.org/abs/1904.11455).
21. Xu, Y., Zhao, S., Song, J., Stewart, R., Ermon, S. (2020). A Theory of Usable Information Under Computational Constraints. *ICLR*. [arXiv:2002.10689](https://arxiv.org/abs/2002.10689).
22. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv preprint. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).
23. van Hasselt, H., Guez, A., Silver, D. (2016). Deep Reinforcement Learning with Double Q-learning. *AAAI*. [arXiv:1509.06461](https://arxiv.org/abs/1509.06461).
24. Young, K., Tian, T. (2019). MinAtar: An Atari-Inspired Testbed for Thorough and Reproducible Reinforcement Learning Experiments. arXiv preprint. [arXiv:1903.03176](https://arxiv.org/abs/1903.03176).
25. Koyamada, S., Okano, S., Nishimori, S., Murata, Y., Habara, K., Kita, H., et al. (2023). Pgx: Hardware-Accelerated Parallel Game Simulators for Reinforcement Learning. *NeurIPS*. [arXiv:2303.17503](https://arxiv.org/abs/2303.17503).
26. Bonnet, C., Luo, D., Byrne, D., Surana, S., Abramowitz, S., Duckworth, P., et al. (2024). Jumanji: a Diverse Suite of Scalable Reinforcement Learning Environments in JAX. *ICLR*. [arXiv:2306.09884](https://arxiv.org/abs/2306.09884).
27. Pignatelli, E., Liesen, J., Lange, R. T., Lu, C., Castro, P. S., Toni, L. (2024). NAVIX: Scaling MiniGrid Environments with JAX. arXiv preprint. [arXiv:2407.19396](https://arxiv.org/abs/2407.19396).
28. Lange, R. T. (2022). gymnax: A JAX-based Reinforcement Learning Environment Library. [Software](https://github.com/RobertTLange/gymnax).
