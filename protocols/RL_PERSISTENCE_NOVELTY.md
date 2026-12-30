# Novelty assessment: when do early RL differences last?

30 December 2026. Written before the confirmatory protocol was run. Papers marked (e) were read through targeted extracts or search summaries, not in full.

| Area | Closest work | Already established | Does it answer our question? |
|---|---|---|---|
| Primacy bias | [Nikishin et al. 2022](https://arxiv.org/abs/2205.07802) (e) | Heavy overtraining on early data can do damage that later training does not repair | Partly. An imposed extreme, not ordinary differences between seeds |
| Critical periods | [Achille et al.](https://arxiv.org/abs/1711.08856) (e) | Early *imposed* deficits can be permanent or wash out, depending on the deficit | Partly. Supervised |
| Plasticity loss | [Survey](https://arxiv.org/abs/2411.04832) (e), [Grieco et al. 2026](https://arxiv.org/abs/2610.36309) (e) | Networks can lose the ability to learn; step size matters in PPO | No. About average ability, not whether differences between runs last |
| Learning rate in PPO | [Stagnation in PPO, 2026](https://arxiv.org/abs/2603.06009) (e) | Large steps cause plateaus; lower rates avoid them but learn slowly | No. Averages only |
| Optimisation dynamics | [Frankle et al. 2020](https://arxiv.org/abs/1912.05671) (e) | Copies trained from an early checkpoint with different noise reach connected solutions | Partly. Same branching idea; supervised |
| Initialization memory | [2605.29152](https://arxiv.org/abs/2605.29152) (e) | **Accumulated learning rate and noise set how long the starting scale is remembered** | **Makes "a lower rate preserves differences" expected** |
| Pretraining lottery | [2611.28777](https://arxiv.org/abs/2611.28777) (e) | Equal-looking models have different futures; same kind of variance share | Partly. No time course or control of persistence |
| RL learning dynamics | [Ray interference, 2019](https://arxiv.org/abs/1904.11455) (e) | An agent's behaviour shapes its own data, giving winner-take-all plateaus | Gives a *reason* for lasting leads in RL; does not measure them |
| Seed variability | [Bjorck et al. 2022](https://arxiv.org/abs/2110.11222), [behaviour-consistent RL, 2026](https://arxiv.org/abs/2605.21214) (e) | Seeds differ widely; policies can keep diverging | No measurement of whether leads last |

## What we would add
1. A measurement of whether ordinary early advantages in RL are erased, kept or reinforced, with chance separated by repeated copies.
2. Evidence on whether that depends on the **game** when the algorithm, learning rate and training length are identical.
3. A test of whether a lower learning rate keeps more difference **at equal progress**, not just by learning more slowly.

I found no paper doing these, which is not proof that none exists.

## What would not be enough
- "A lower learning rate preserves differences" is expected from supervised work. **Confirming point 3 alone is incremental.**
- "Games differ" without a factor that controls persistence is descriptive. **Confirming point 2 alone is also incremental.**

Both together would show a controllable factor and a dependence on the game that the learning rate cannot explain. That justifies one bounded test, and nothing more until it is in.
