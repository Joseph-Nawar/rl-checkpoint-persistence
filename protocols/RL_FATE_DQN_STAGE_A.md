# DQN Stage A: qualification rules

Fixed 30 December 2026, before any qualification run. Criteria are those of the draft; only the numbers are filled in.

- **Setting used:** the highest median score with 2% exploration across 8 development runs. Ties go to the lower learning rate. Greedy score, spread and predictability play no part.
- **References:** untrained networks from development runs; PPO's mean from its 120 ordinary runs at the same budget.

| Game | Untrained | PPO mean | Median needed (halfway) |
|---|---|---|---|
| Breakout | 0.37 | 11.20 | 5.79 |
| Snake | 0.05 | 2.12 | 1.09 |
| Seaquest | 0.08 | 2.22 | 1.15 |

- **Runs:** 16 per game, new seeds (6105, 6102, 6103), **once**. No second attempt, no change of setting, no replacement game.
- **All five must hold:** (1) median at or above the value above; (2) at least 14 of 16 runs above the 95th percentile of their own 16 untrained networks; (3) training return in the last sixth above the second sixth, paired 95% bootstrap interval above 0; (4) under 5% of exploration-enabled games at the step limit; (5) standard deviation between runs at least twice the evaluation standard error.
- Fewer than two qualifying games means **Stage B does not run**.
