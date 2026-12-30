# DQN Stage A results

30 December 2026. [Rules](RL_FATE_DQN_STAGE_A.md) were fixed before the qualification runs. **One of three games qualified, so Stage B was not run.**

## Tuning (8 development runs per setting; median score with 2% exploration)
| Learning rate, gradient steps | Breakout | Snake | Seaquest |
|---|---|---|---|
| 1e-4, 1 | 3.30 | 0.16 | 0.59 |
| 2.5e-4, 1 | 5.18 | 0.20 | 0.77 |
| 5e-4, 1 | 7.13 | 0.24 | 1.17 |
| 1e-3, 1 | 7.98 | 0.21 | 0.86 |
| 1e-4, 2 | 4.02 | 0.18 | 0.63 |
| 2.5e-4, 2 | 6.90 | 0.25 | 1.72 |
| 5e-4, 2 | 8.39 | 0.30 | **2.32** |
| 1e-3, 2 | **10.14** | **0.33** | 1.05 |

The best Breakout and Snake settings are at the edge of the grid, so better ones may exist.

## Qualification (16 fresh runs, once)
| Requirement | Breakout | Snake | Seaquest |
|---|---|---|---|
| Median score (needed) | 10.03 (5.78) yes | 0.28 (1.08) **no** | 2.10 (1.15) yes |
| Runs above untrained | 16/16 yes | 16/16 yes | 16/16 yes |
| Still improving | yes | **no** | yes |
| Games at step limit | 0% yes | 20% **no** | 0% yes |
| Spread at least twice evaluation error | 1.05 against 1.14 needed, **no** | **no** | 0.82 against 0.29 needed, yes |
| **Result** | **Does not qualify** | **Does not qualify** | **Qualifies** |
| Greedy median (games at limit) | 11.55 (0%) | 0.14 (99%), not meaningful | 2.30 (0%) |

- **Snake:** DQN does not learn it adequately at this budget and network size with any setting tried.
- **Breakout is a near miss, on a weak criterion of mine.** The agent learns well. The requirement depends on how many evaluation episodes I chose (128), not only on the agent, and the ratio is imprecise (1.84, interval 1.00 to 2.34). With greedy scoring it would have passed (1.51 against 1.14). I noticed both only after the result, so the verdict stands.
- **Seaquest:** qualifies clearly. One game cannot support a claim about DQN.
