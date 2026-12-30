# Limitations and lessons learned

## What this work does not show
- **Not a general law of reinforcement learning.** Small games, small networks and one algorithm with positive results.
- **Not an estimate of how common the effect is.** Games were chosen because their runs differ measurably.
- **Not evidence that outcomes are unpredictable.** The prediction gap depends on the predictors, their inputs and their training data.
- **Not a mechanism.** We know that the actor's weights carry the outcome in two games, not what in them matters.
- **Not a DQN result.** DQN did not qualify in enough games.
- **Not peer reviewed or independently reproduced.** Only the analysis has been re-run in a fresh environment.

## Mistakes made, and what they taught
| What went wrong | Consequence | Lesson |
|---|---|---|
| "Hidden" was used for whatever a predictor missed | The gap was overstated as a property of the agent; wording was corrected | Name a measure after what it measures, not after what you hope it means |
| We said predictions had levelled off at 60 to 120 training runs | Wrong for Snake; 600 runs with logs changed the verdict | Test whether a baseline has enough data before relying on its failure |
| DQN settings were checked on Breakout but used on Snake | The Snake test was invalid | Check that an agent learns in every environment before measuring anything else |
| Snake's copies shared the simulator's own random key | Broke the protocol; a rerun gave the same verdict | Look for hidden random state when claiming "fresh randomness" |
| DQN was first scored without exploration | Nearly all Snake games got stuck in loops | Watch how episodes end, not just the score |
| A qualification rule depended on the number of evaluation episodes | Breakout narrowly failed for a partly artificial reason | Define rules in terms of the agent, not of the measuring effort |
| Copying 200 DQN agents at once needed about 29 GB | The run stopped and was repeated in batches | Estimate memory before launching |
| The primary learning-rate comparison was at equal score, not at equal accumulated rate | A positive result was partly expected from earlier work | Choose the comparison that the strongest rival explanation predicts will be zero |
| The decision rule had no margin for borderline results | "Develop" rested on a limit of 0.0003 that changes sign with the bootstrap seed | Require a margin, or check seed sensitivity as part of the rule |

## What worked
- **Fixing rules and hashing files before running** made it possible to report "the rule said develop" and "we chose to stop" as two separate facts.
- **Copying agents** separates luck before and after a point in training, which learning curves cannot do.
- **Testing the estimators on simulated data with a known answer** showed both that they were sound and where the rule could be fooled.
- **Writing down in advance what would *not* be enough** made the closing decision easier to defend.
- **Trying to break the result** through the audit improved it more than extra runs would have.

## If someone continues
Measure a candidate factor first, predict which *unseen* games will keep early advantages, and only then test it. Use equal accumulated learning rate as the primary comparison. Include a second algorithm that has been shown to learn in every game.
