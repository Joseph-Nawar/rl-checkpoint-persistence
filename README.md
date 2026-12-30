# When Do Early Learning Advantages Persist?

**An empirical investigation of reinforcement-learning training dynamics** · Joseph Nawar · December 2026

📄 **[Report (PDF)](report/report.pdf)** · [Report (Markdown)](report/report.md) · [Reproduce the results](REPRODUCE.md) · [Protocols and history](protocols/README.md) · [Lessons learned](LIMITATIONS_AND_LESSONS.md)

> Independent research report. **Not peer reviewed.** Carried out with extensive AI assistance, [described below](#who-did-what).

## The question
Train the same RL agent twice with different random seeds and you can get very different scores. **When one agent pulls ahead early, does the lead last, or does further training erase it?**

A learning curve cannot answer this. So we copied partly trained agents exactly, trained the copies onward with fresh randomness, and measured how much of the final difference was already settled when they were copied.

![Partly trained agents are copied and continued at two learning rates](figures/fig2_checkpoint_branching.png)

## What we found

**1. How long an early lead lasts depends on the game.** The algorithm, learning rate and training length were identical, with 80 new agents per game. An early lead of one point was worth about half a point later in Breakout and more than four in Snake.

![Persistence of early leads in four games](figures/fig1_persistence_by_game.png)

*Dots are estimates and lines are 95% intervals. Left of the dashed line, the lead shrinks. In Seaquest a lead grows in points but shrinks relative to a rising average.*

**2. Much of the outcome was fixed early.** With PPO, 52% to 92% of the final variance between runs was settled a third of the way through training, across five small tasks.

**3. The policy network carries it.** When parts were exchanged between randomly paired agents in two games, the result followed the actor's weights, not the critic, the optimiser or the game state.

**4. A lower learning rate preserved differences in Breakout, but we could not show convincingly that this generalises.**

![Effect of a lower learning rate, and how fragile the wider claim is](figures/fig4_learning_rate.png)

*The extension to other games formally passed our test. Panel c shows why we do not rely on it: Space Invaders passed in only 11 of 20 repeats when just the random seed of the statistics changed.*

## What did not work
- **Double DQN did not qualify.** It passed our learning requirements in one of three games, so we claim nothing beyond PPO.
- **Lava Crossing did not support** the replication.
- **Our first claim of "hidden" outcomes was too strong.** With more data and routine logs, predictors recovered more than half of what was fixed in the two games we re-tested.
- **No mechanism was found** for why games differ.

## How it ended
The decision rule, fixed before the final experiment, returned **"develop"**. We then judged the contribution **too incremental for a flagship paper** and closed the project, because one of the rule's two conditions rested on a margin of 0.0003. Both facts are reported, along with [every negative result](report/report.md#12-negative-and-inconclusive-results).

## Why it may interest you
- **Researchers:** checkpoint branching with variance components separates luck before and after a point in training. The [report](report/report.md) covers its uses and pitfalls.
- **Engineers:** stopping weak runs early is safer in some tasks than in others. In these games, an early gap could fade or widen under the same algorithm.
- **Employers:** the repository shows hypothesis design, statistical simulation, JAX experiments, an audit that corrected earlier claims, and a decision to stop when the evidence was not strong enough.

## Reproduce the analysis
About three minutes, with no GPU and no training:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-analysis.txt
python analysis/reproduce.py && python analysis/compute_results.py
python analysis/make_figures.py && python analysis/check_report.py
```

The analysis was re-run from the saved scores in a fresh environment. **The training runs have not been independently reproduced.** Details are in [REPRODUCE.md](REPRODUCE.md).

## What is here
| Folder or file | Contents |
|---|---|
| [`report/`](report/) | The report in Markdown and PDF |
| [`figures/`](figures/) | Figures as PNG and SVG |
| [`analysis/`](analysis/) | Readable estimators, reproduction scripts and automatic checks |
| [`results/`](results/) | Main results as CSV |
| [`experiments/`](experiments/) | Original scripts, raw scores and logs; [commands and seeds](EXPERIMENTS.md) |
| [`protocols/`](protocols/README.md) | Frozen protocols, amendments, audit and decisions, as written |

## Who did what
Joseph Nawar set the goals, constraints and evidence standards, commissioned the audit and confirmatory stages, and made the decisions to continue, narrow and stop. **Claude (Anthropic)**, used through Claude Code, searched the literature, designed and ran the experiments, wrote the code and analyses, and drafted the documents. The work has not been checked line by line by an independent expert. See [Section 14 of the report](report/report.md#14-contributions-and-ai-assistance).

## Citation and licence
Use the "Cite this repository" button or [CITATION.cff](CITATION.cff). Code is under [MIT](LICENSE). The report, figures and data are under [CC BY 4.0](LICENSE-DOCS). See also [third-party software](THIRD_PARTY.md).
