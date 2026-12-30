# Experiments, commands and seeds

The scripts in `experiments/` are the ones used in the study, unmodified. They are compact and were written for speed of iteration, not for reading. For a readable version of the statistics, see [analysis/estimators.py](analysis/estimators.py).

Python scripts are run from inside the folder named in each section. Settings are passed as environment variables: `TASK`, `LR` (learning rate), `UPD` (total updates used by the schedule), `SCHED` (`decay` or `const`), `CH` (updates per block) and `LR2F` (rate multiplier after update 40).

## 1. Exploratory stage: `experiments/exploratory`
Arguments are: environment, parents, copies, blocks, updates per block, output, learning rate, entropy, seed.

| Experiment | Command | Seeds |
|---|---|---|
| CartPole, Acrobot | `python ppo.py CartPole-v1 40 8 8 20 f_cart.npz 1e-2` | default (0) |
| Freeway; Space Invaders, Breakout | `python ppo.py Freeway-MinAtar 20 6 6 20 f_free.npz` (the other two use 30 updates per block) | default (0) |
| Small Breakout with part swaps | `TS=4 python swap.py Breakout-MinAtar 24 6 6 30 r_break_100.npz 2.5e-3 0.01 100` | 100, 200 |
| Selected agents, follow-up | `T0=1 python deep.py Breakout-MinAtar 24 6 6 30 x.npz 2.5e-3 0.01 200` | 200 |
| Tuned Breakout | `FT=1,2,3 python big.py Breakout-MinAtar 12 6 6 20 b_300.npz 5e-3 0.01 300` | 300, 400 |
| Mechanism check | `python mech.py Breakout-MinAtar 24 6 6 30 x.npz 2.5e-3 0.01 100` | 100, 200 |
| Repeated actions | `FT=1,2 python sticky.py Breakout-MinAtar 12 5 6 20 k_Breakout-MinAtar_500.npz 5e-3 0.01 500` | Breakout 500, 600; Space Invaders and Asterix 700 (16 parents) |
| Starting weights | `FT=0 python sticky.py Breakout-MinAtar 12 5 6 20 init_500.npz 5e-3 0.01 500` | 500, 600 |
| Longer training | `python timing.py Breakout-MinAtar 12 3 6 20 time_500.npz 5e-3 0.01 500` | 500, 600 |

`dqn.py` was written in this stage and never run.

## 2. Replication and first persistence tests: `experiments/v2`

| Task | `TASK` | `LR` | Replication seed (`run.py`) | Persistence seed (`persist.py`) |
|---|---|---|---|---|
| Lava Crossing | `Navix-LavaCrossingS9N2-v0` | 2.5e-3 | 1101 | 2101 |
| Snake | `Snake-v1` | 5e-3 | 1102 | not run |
| Seaquest | `minatar-seaquest` | 5e-3 | 1103 | 2103 |
| Space Invaders | `minatar-space_invaders` | 5e-3 | 1104 | not run |
| Breakout | `minatar-breakout` | 5e-3 | 1105 | 2105 |

```bash
TASK=Snake-v1 LR=5e-3 python run.py snake.npz 1102
TASK=minatar-breakout LR=5e-3 CH=10 SCHED=const UPD=120 python persist.py pe_breakout_const.npz 2105
TASK=minatar-breakout LR=5e-3 CH=10 SCHED=decay UPD=360 python persist.py pe_breakout_decay.npz 2105
TASK=minatar-breakout LR=5e-3 LR2F=0.25 CH=10 SCHED=const UPD=120 python persist.py pe_breakout_low.npz 2105
TASK=minatar-breakout LR=5e-3 python swap2.py sw_breakout.npz 1105 breakout.npz
TASK=minatar-breakout LR=5e-3 python skill.py sk_breakout 1105 breakout.npz
TASK=minatar-breakout LR=5e-4 python d_run.py dq_breakout.npz 3105
TASK=Snake-v1 LR=5e-4 python d_run_b.py dq_snake.npz 3102
```

- `fate.py` gained one optional setting (`LR2F`) after freezing. The version used for the replication is `fate_frozen.py`; its hash matches `frozen_hashes.txt`.
- The first DQN run on Snake stopped for lack of memory. `d_run_b.py` repeated it with the same seeds, 40 copies at a time.

## 3. Audit: `experiments/audit`
These scripts are run from `experiments/v2`, for example `python ../audit/a1.py`. Those that train need `PYTHONPATH=.`

| Experiment | Script | Seed |
|---|---|---|
| Snake with every key refreshed | `snakekey.py` | 1102 |
| 480 extra runs | `more.py ../audit/more_snake.npz 7102 12` | Snake 7102, Breakout 7105 |

## 4. DQN qualification: `experiments/stageA`

| Game | Tuning seed (8 runs per setting) | Chosen learning rate, gradient steps | Qualification seed (16 runs) |
|---|---|---|---|
| Breakout | 5105 | 1e-3, 2 | 6105 |
| Snake | 5102 | 1e-3, 2 | 6102 |
| Seaquest | 5103 | 5e-4, 2 | 6103 |

```bash
TASK=Snake-v1 LR=1e-3 GR=2 python tune.py qual_snake.npz 6102 16
```

## 5. Confirmatory study: `experiments/persistence`

| Game | Seed |
|---|---|
| Breakout | 9201 |
| Seaquest | 9202 |
| Space Invaders | 9203 |
| Snake | 9204 |

Each game was run with `LR2F=1` and `LR2F=0.25` as shown in [launch.sh](experiments/persistence/launch.sh). Seed 9901 was a code test that was discarded.

## Data format
| File | Main arrays |
|---|---|
| `v2/<task>.npz` | `Y`, `V`: score and its sampling variance, (checkpoint, parent, copy), with checkpoints 1/6 then 1/3. `Lt`, `Lp`: training logs of predictor runs and parents. `Yt`, `Yp`: their final scores |
| `v2/pe_*.npz` | `Y`, `V`: (1x, 2x, 3x budget; parent; copy) |
| `v2/sw_*.npz` | Hybrid scores per part, and the paired donor (`...\|j`) |
| `persistence/conf/*.npz` | `Y`, `V`: (8 scoring times, parent, copy). `Lp`, `Lf`: training returns before and after copying. `parents`: a hash showing that both conditions used identical parents |

The nine training logs are: return, episodes, reward rate, entropy, value loss, KL, gradient norm, mean value, explained variance.
