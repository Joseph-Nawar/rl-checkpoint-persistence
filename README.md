# When Do Early Learning Advantages Persist?

**An empirical investigation of reinforcement-learning training dynamics**

Joseph Nawar, independent researcher and project lead · December 2026

**[Report (PDF)](report/report.pdf)** · [Report (Markdown)](report/report.md) · [Reproduce the results](REPRODUCE.md) · [Protocols and history](protocols/README.md) · [Lessons learned](LIMITATIONS_AND_LESSONS.md)

> Independent research report. **Not peer reviewed.**

## Research question
Reinforcement-learning agents that differ only in their random seed can reach very different scores. **When one agent pulls ahead early, does the lead last, or does further training erase it?**

A learning curve shows only one realised path and cannot answer this. This study copies partly trained agents exactly, continues each copy with fresh randomness, and measures how much of the final difference was already determined at the point of copying. Hypotheses, thresholds and analysis code for the main stages were fixed before the corresponding runs.

![Partly trained agents are copied and continued at two learning rates](figures/fig2_checkpoint_branching.png)

## Key findings

**1. The persistence of an early lead depends on the game.** The algorithm, learning rate and training length were identical, with 80 new agents per game. An early lead of one point was worth about half a point later in Breakout and more than four in Snake.

![Persistence of early leads in four games](figures/fig1_persistence_by_game.png)

*Dots are estimates and lines are 95% intervals. Left of the dashed line, the lead shrinks. In Seaquest a lead grows in points but shrinks relative to a rising average.*

**2. Much of the outcome was fixed early.** With PPO, 52% to 92% of the final variance between runs was settled a third of the way through training, across five small tasks.

**3. The policy network carries the outcome.** When components were exchanged between randomly paired agents in two games, the result followed the actor's weights, not the critic, the optimiser or the game state.

**4. A lower learning rate preserved differences in Breakout, but the evidence that this generalises is fragile.**

![Effect of a lower learning rate, and how fragile the wider claim is](figures/fig4_learning_rate.png)

*The extension to other games formally met the preregistered criterion. Panel c shows its sensitivity: Space Invaders passed in only 11 of 20 repeats when only the bootstrap seed changed.*

## Negative and inconclusive results
- **Double DQN did not qualify.** It met the learning requirements in one of three games, so no claim is made beyond PPO.
- **Lava Crossing did not support** the replication.
- **The initial "hidden outcome" interpretation was too strong.** The audit showed that, with more data and routine logs, predictors recovered more than half of the fixed variance in the two games re-tested.
- **No mechanism was identified** for the differences between games.

## Decision
The decision rule, fixed before the final experiment, returned **"develop"**. The subsequent publication-readiness assessment judged the contribution **too incremental for a flagship paper**, partly because one of the rule's two conditions rested on a margin of 0.0003, and the programme was closed. The report documents both judgements and [all negative and inconclusive results](report/report.md#12-negative-and-inconclusive-results).

## Significance
- **Researchers:** checkpoint branching with variance components separates variation arising before and after a given point in training. The [report](report/report.md) sets out its uses and limitations.
- **AI engineers:** the reliability of early performance as a basis for stopping or selecting runs may depend on the task. In these games, an early gap could narrow or widen under the same algorithm.
- **Research practice:** the project demonstrates hypothesis-driven investigation, frozen protocols, critical auditing of its own claims, and evidence-based decisions about when to stop.

## Reproduce the analysis
About three minutes, with no GPU and no model training:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-analysis.txt
python analysis/reproduce.py && python analysis/compute_results.py
python analysis/make_figures.py && python analysis/check_report.py
```

The analysis was re-run from the saved scores in a fresh environment. **The training runs have not been independently reproduced.** Details are in [REPRODUCE.md](REPRODUCE.md).

## Repository contents
| Folder or file | Contents |
|---|---|
| [`report/`](report/) | The report in Markdown and PDF |
| [`figures/`](figures/) | Figures as PNG and SVG |
| [`analysis/`](analysis/) | Readable estimators, reproduction scripts and automatic checks |
| [`results/`](results/) | Main results as CSV |
| [`experiments/`](experiments/) | Original scripts, raw scores and logs; [commands and seeds](EXPERIMENTS.md) |
| [`protocols/`](protocols/README.md) | Frozen protocols, amendments, audit and decisions, as written |

## Research leadership
**Joseph Nawar** led the project: setting the research question, hypotheses to be tested and evidence standards; commissioning the replication, audit and confirmatory experiments; challenging the methodology; and evaluating the findings through to the decision to close. Implementation, analysis and drafting were carried out using an AI system (Claude Code) under the author's direction; see the [contributions statement](report/report.md#14-contributions-and-acknowledgement).

## Citation and licence
Use the "Cite this repository" button or [CITATION.cff](CITATION.cff). Code is under [MIT](LICENSE). The report, figures and data are under [CC BY 4.0](LICENSE-DOCS). See also [third-party software](THIRD_PARTY.md).
