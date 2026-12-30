# Audit of the estimators and replication protocol

## Check fixed before running (30 December): does "hidden" shrink with more training runs?
Snake and Breakout, 480 extra ordinary PPO runs each from new seeds, giving 600 curves to learn from instead of 120. Same parents, copies, features, models and selection. No original verdict changes.
- **Material problem:** with 600 runs, the task would no longer meet the original criteria, or H falls by more than one third.
- **Not material:** neither happens. H still remains an upper bound.
