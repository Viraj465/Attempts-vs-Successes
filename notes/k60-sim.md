# K = 20 against K = 60: how often H1 says YES (simulation, 25 Dec 2026)

Asked for by the lead on 24 Dec (`plan/preregistration.md` §4.5, §10 item 52). Simulation only: no GPU, no real activation, no t6 label or count was used. 1,000 studies per setting, 5,000 in all.

Script: `actor-type-probes/scripts/sim_k60.py`. Rerun: `run --work <folder> --sims 1000`, then `report --work <folder>`.

## Result

- **L2 logistic regression and whitened DoM pass the rule as it was approved** (+20 points or more, 95% CI above 0, under both noise settings): +34 and +69 points for L2 LR, +45 and +61 for whitened DoM.
- **DoM and PCA + LR fail it.** DoM gains 46 points under even noise, but almost never says YES under uneven noise. PCA + LR gains nothing under either.
- **False YES at a true 0.50 is rare and doesn't rise:** at most 2.0% at K = 20 and 0.2% at K = 60, over all probes and both noise settings.
- **In the third setting no probe passes.** Same uneven noise, but 0.90 is the best that *any* linear probe could reach: YES stays at 0 to 5% at both K. K = 60 doesn't help there.

## Table

| Setting | Probe | Studies | YES at K = 20 | YES at K = 60 | Rise, 95% CI | Mean held-out AUC, K = 20 / 60 |
|---|---|---|---|---|---|---|
| even, 0.90 | L2 LR | 1000 | 29.2% (26.5% to 32.1%) | 63.1% (60.1% to 66.0%) | +33.9 points (+30.3 to +37.5) | 0.575 / 0.610 |
| even, 0.90 | DoM | 1000 | 36.5% (33.6% to 39.5%) | 82.8% (80.3% to 85.0%) | +46.3 points (+42.8 to +49.8) | 0.584 / 0.630 |
| even, 0.90 | whitened DoM | 1000 | 34.8% (31.9% to 37.8%) | 79.4% (76.8% to 81.8%) | +44.6 points (+41.2 to +48.0) | 0.582 / 0.625 |
| even, 0.90 | PCA + LR | 1000 | 7.0% (5.6% to 8.8%) | 4.0% (3.0% to 5.4%) | -3.0 points (-5.0 to -1.0) | 0.541 / 0.552 |
| uneven, 0.90 | L2 LR | 1000 | 30.1% (27.3% to 33.0%) | 98.8% (97.9% to 99.3%) | +68.7 points (+65.8 to +71.6) | 0.575 / 0.700 |
| uneven, 0.90 | DoM | 1000 | 2.9% (2.0% to 4.1%) | 0.1% (0.0% to 0.6%) | -2.8 points (-3.9 to -1.7) | 0.512 / 0.518 |
| uneven, 0.90 | whitened DoM | 1000 | 38.2% (35.2% to 41.3%) | 99.6% (99.0% to 99.8%) | +61.4 points (+58.4 to +64.4) | 0.582 / 0.722 |
| uneven, 0.90 | PCA + LR | 1000 | 2.1% (1.4% to 3.2%) | 0.0% (0.0% to 0.4%) | -2.1 points (-3.0 to -1.2) | 0.510 / 0.506 |
| uneven, best 0.90 | L2 LR | 1000 | 3.3% (2.4% to 4.6%) | 4.0% (3.0% to 5.4%) | +0.7 points (-0.9 to +2.3) | 0.518 / 0.548 |
| uneven, best 0.90 | DoM | 1000 | 1.8% (1.1% to 2.8%) | 0.0% (0.0% to 0.4%) | -1.8 points (-2.6 to -1.0) | 0.502 / 0.503 |
| uneven, best 0.90 | whitened DoM | 1000 | 4.7% (3.6% to 6.2%) | 5.1% (3.9% to 6.6%) | +0.4 points (-1.4 to +2.2) | 0.518 / 0.549 |
| uneven, best 0.90 | PCA + LR | 1000 | 1.5% (0.9% to 2.5%) | 0.0% (0.0% to 0.4%) | -1.5 points (-2.3 to -0.7) | 0.502 / 0.502 |
| even, 0.50 | L2 LR | 1000 | 1.0% (0.5% to 1.8%) | 0.1% (0.0% to 0.6%) | -0.9 points (-1.5 to -0.3) | 0.499 / 0.500 |
| even, 0.50 | DoM | 1000 | 1.6% (1.0% to 2.6%) | 0.2% (0.1% to 0.7%) | -1.4 points (-2.2 to -0.6) | 0.499 / 0.500 |
| even, 0.50 | whitened DoM | 1000 | 1.1% (0.6% to 2.0%) | 0.1% (0.0% to 0.6%) | -1.0 points (-1.7 to -0.3) | 0.499 / 0.500 |
| even, 0.50 | PCA + LR | 1000 | 0.4% (0.2% to 1.0%) | 0.0% (0.0% to 0.4%) | -0.4 points (-0.8 to -0.0) | 0.499 / 0.500 |
| uneven, 0.50 | L2 LR | 1000 | 1.3% (0.8% to 2.2%) | 0.0% (0.0% to 0.4%) | -1.3 points (-2.0 to -0.6) | 0.503 / 0.502 |
| uneven, 0.50 | DoM | 1000 | 2.0% (1.3% to 3.1%) | 0.0% (0.0% to 0.4%) | -2.0 points (-2.9 to -1.1) | 0.504 / 0.502 |
| uneven, 0.50 | whitened DoM | 1000 | 1.8% (1.1% to 2.8%) | 0.0% (0.0% to 0.4%) | -1.8 points (-2.6 to -1.0) | 0.504 / 0.502 |
| uneven, 0.50 | PCA + LR | 1000 | 1.4% (0.8% to 2.3%) | 0.0% (0.0% to 0.4%) | -1.4 points (-2.1 to -0.7) | 0.504 / 0.501 |

"even" and "uneven" are the two noise settings of the rule. "uneven, best 0.90" was added on 24 Dec, after the rule was approved and before these results existed.

## Why uneven noise reached 100% when even noise reached 53%

It isn't a bug. "True 0.90" is the AUC measured along the signal's own direction.

- **Even noise:** that direction is also the best one, so no linear probe can beat 0.90.
- **Uneven noise:** a probe can lean away from the noisy directions. With unlimited data the best linear probe reaches **0.997** (0.993 in a direct check). The problem is easier than its label says, so 60 branches are enough to get close to 100%.
- **Check:** with the signal weakened until the best linear probe reaches exactly 0.90, the gain disappears (third setting).
- DoM and PCA + LR don't correct for the noise, so uneven noise hurts them.
- The 53% came from 100 studies. Here it is 63.1%; blocks of 100 studies range from 50% to 69%, so the two agree.

## NO at a true 0.90

The share of studies that end in NO although the signal is real:

| Setting | Probe | K = 20 | K = 60 |
|---|---|---|---|
| even, 0.90 | L2 LR | 18.6% | 4.4% |
| even, 0.90 | whitened DoM | 16.0% | 2.3% |
| uneven, 0.90 | L2 LR | 19.0% | 0.0% |
| uneven, 0.90 | whitened DoM | 17.5% | 0.1% |
| uneven, best 0.90 | L2 LR | 62.4% | 66.6% |
| uneven, best 0.90 | whitened DoM | 63.6% | 62.8% |

These are before the planted-signal control (§5.6), which wasn't simulated here. It turns a NO into CAN'T TELL when the design couldn't have detected such a signal. The table shows why it is needed.

## Limits

- **This is not yet the simulation that decides.** The rule asks for the real numbers of usable states, valid branches and adopters, and for the locked detection probe. Here every study has 20 mixed states per family on 5 tasks, about 5% dropped branches and an assumed adoption rate of about 0.4 ("Jia-like").
- Noise is Gaussian in 4,096 dimensions, with one signal direction shared by both families. Real activations will differ.
- The two uneven settings have the same noise and differ only in how strong the signal is. Measuring the real noise can't tell which one applies.

## Decided

**The rule keeps the uneven setting it was approved with** [the lead, 25 Dec, before any t6 count was opened]. "uneven, best 0.90" is reported next to it and doesn't decide. With it, no probe would have passed and K = 60 couldn't run. Pre-registration §4.5 and §11, nineteenth revision.
