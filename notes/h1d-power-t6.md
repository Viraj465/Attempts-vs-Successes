# H1(d): how often does it pass with the real states? (25 Dec 2026)

**Decided 25 Dec: option 3, margin ±0.15 with a 90% interval, final** (`plan/preregistration.md` §11, twenty-eighth revision). All extra states are run, and new usable mixed states also count in H1(a). So all branches of the new states need their activations saved, not only the two reads (d) needs. The cost in the table below doesn't include that: at 0.01 to 0.10 units per state it adds about 1 to 13 units.

Asked for by the lead on 25 Dec, before the margin is final. **All scores are made up.** From the real t6 run only counts are used: how many states without any adopting branch each task has. No activation was saved and no probe trained.

Script: `actor-type-probes/scripts/sim_h1d.py`. The test itself is the one the analysis will use: `actor-type-probes/src/atp/analysis/twins.py`.

## The test

- Family A: 45 states in 19 tasks. Family B: 9 states in 8 tasks.
- Each state is compared only with twins of its own family. The two AUCs are combined by number of states, so A counts 83% and B 17%.
- 2,000 resamples of whole tasks within each family; a state keeps its twin.
- (d) passes if the 90% interval lies inside 0.5 ± the margin.

## Result

**At ±0.15, (d) passes 70% of the time at a true 0.50 if states of a task aren't alike.** That is below the 80% the lead asked for. Depending on how alike they are, it is between 21% and 99%.

Chance that (d) passes, in %, by margin and true AUC (4,000 studies per cell, uncertain by up to 2 points):

| Similarity within tasks | ±0.15: 0.50 | ±0.15: 0.55 | ±0.15: 0.60 | ±0.15: 0.65 | ±0.20: 0.50 | ±0.20: 0.55 | ±0.20: 0.60 | ±0.20: 0.65 | CI half-width |
|---|---|---|---|---|---|---|---|---|---|
| none | 70 | 55 | 24 | 6 | 95 | 87 | 60 | 25 | 0.090 |
| some, alike | 85 | 66 | 27 | 5 | 99 | 94 | 67 | 27 | 0.079 |
| strong, alike | 98 | 83 | 30 | 2 | 100 | 99 | 78 | 26 | 0.060 |
| some, unequal | 48 | 37 | 18 | 5 | 84 | 73 | 47 | 20 | 0.106 |
| strong, unequal | 21 | 17 | 10 | 4 | 63 | 55 | 35 | 16 | 0.126 |
| twins alike | 99 | 89 | 38 | 4 | 100 | 100 | 88 | 36 | 0.056 |

- **alike:** a task moves its states and their twins together. That cancels out, and helps.
- **unequal:** the instruction's effect differs from task to task. Then 45 states tell little more than 19 tasks, and that hurts.
- **twins alike:** states of a task are not alike, but a state and its own twin are (0.7).
- Some = 0.3, strong = 0.7 (the share of the spread that is common to a task).

**Which row is the real one isn't known.** A state and its twin differ only in the instruction, so they are probably alike, which helps. Whether the instruction's effect differs between tasks can't be told from counts.

**Family B alone says almost nothing:** its interval is about ±0.16 to ±0.23 wide, so it couldn't pass at ±0.15. (d) is mostly evidence about family A.

## Options

Chance that (d) passes, in %, for three cases: no similarity / some, unequal / strong, unequal. At 0.50 it should be high; at 0.65 low.

| Option | True 0.50 | True 0.60 | True 0.65 | Cost |
|---|---|---|---|---|
| **0. Leave it:** ±0.15, 54 states | 70 / 48 / 21 | 24 / 18 / 10 | 6 / 5 / 4 | No units. (d) often fails although nothing is wrong, and then H1 can't be YES |
| **1. Margin ±0.20** | 95 / 84 / 63 | 60 / 47 / 35 | 25 / 20 / 16 | No units. A weaker claim: D may respond to the mere presence of the instruction with an AUC of up to 0.70, above the 0.60 that counts as success in (a) |
| **2. More states, ±0.15:** family B's other 50 states | 80 / 61 / 39 | 27 / 21 / 14 | 5 / 5 / 4 | About 2 units, or about 11 in a session of its own. Helps little, because A carries most of the weight |
| **3. More states, ±0.15:** as 2, and the reserve tasks of both families | 93 / 82 / 64 | 33 / 29 / 23 | 5 / 5 / 5 | About 6 units, or about 15 in a session of its own. Changes the rule that the reserve is only for a family that is short. The new states would be used for (d) only |
| **4. An 80% interval, ±0.15** | 84 / 67 / 46 | 37 / 30 / 24 | 11 / 10 / 9 | No units. The chance of a wrong pass at a true 0.65 about doubles, from 5% to 10% |
| **5. Also count states where 1 of 20 branches adopted** | 84 / 63 / 37 | 29 / 22 / 15 | 6 / 6 / 5 | No units. 54 + 12 states instead of 45 + 9. "Not adopted" is no longer strictly true |
| **6. All 150 states, ±0.15** | 100 / 94 / 78 | 46 / 32 / 22 | 5 / 4 / 4 | No units. Changes the question: many of these states do lead to adoption, so (d) could fail because D works well |

- **Units:** 0.038 per state to generate, 3.5 for the full reserve with its control runs, 9.4 for the startup and idle time of a session of its own (`plan/m3-method-repro.md` §8.2). (d) needs only two forward passes per state (0.3 to 2.8 units for all 280 states, estimated 26 Dec), on top of saving their branches for (a).
- **Options 2 and 3 assume** that new states end without any adoption as often as the old ones (A 45%, B 18%): +18 for A, +9 and +7 for B.
- Options 2, 3, 5 and 6: 2,000 studies per cell.

## Limits

- Normal scores with the same spread for states and twins; the same true AUC in both families.
- **"True AUC" here is the one of the fitted probe.** Even if adoption and presence are unrelated in the model, a direction fitted on limited data picks up some presence by chance, so its own AUC in (d) isn't exactly 0.50. How far off depends on how many dimensions the activations really use, which isn't known yet. In made-up data with 48 dimensions the estimates were between 0.41 and 0.57 (10 studies). With 4,096 equally noisy dimensions the shift would be about ±0.02 (calculated, not simulated). So the columns 0.55 and 0.60 matter too, not only 0.50.
- Few tasks make the interval a little too narrow: a 90% interval contained the truth in 88–94% of 600 studies, and for family B alone in 86–90%.
- The true AUC is the one between tasks. If a task's states and twins are alike, comparisons inside a task are clearer than that, which moves the estimate by about 0.007 at most.

## The earlier simulation

`h1d-margin-sim.md` (24 Dec) gave 67–100% at ±0.15 with 50–60 states. Its lowest case, states that aren't alike in any way, agrees with the 70% here. It left out the case that hurts: the instruction's effect differing from task to task (21–48% here).
