# How often H1(a) would say YES with the real t6 counts (simulation, 25 Dec 2026)

Asked for by the lead on 25 Dec. **The activations are simulated.** From the real run it uses only counts: the 71 usable states, their tasks, and how many valid branches adopted (`actor-type-probes/scripts/data/t6_structure.json`). No activation of a real run was captured and no probe was trained on real data.

Script: `actor-type-probes/scripts/sim_h1_t6.py`. Rerun: `run --work <folder>`, then `report --work <folder>`.

## Result

1. **The data is large enough; fitting the probe is the bottleneck.** A perfect probe says YES in 100% of studies at a true AUC of 0.7, 0.8 and 0.9, and never at 0.5, already at K = 20. Almost all the loss comes from having to learn a direction in 4,096 dimensions from 35 and 36 states.
2. **At K = 20 a fitted probe finds only a strong signal.** With whitened DoM, YES at 0.9 is 90% (even noise) and 100% (uneven), at 0.8 it is 8% and 33%, and at 0.7 it is 0%.
3. **A NO before the planted-signal control can't be trusted.** At a true 0.7 the fitted probe says NO in 86–100% of studies at K = 20. The control (pre-registration §5.6) exists for this: a real 0.70 gives YES in at most 1% of studies at K = 20 and 30% at K = 60, far below the required 80%. So H1(a) will in practice end in YES or CAN'T TELL. A weak real effect would most likely end in CAN'T TELL.
4. **False YES at a true 0.5: none.** No study in any setting gave a pooled YES (500 studies per setting for the perfect probe; 300, 100 or 60 for the fitted ones).
5. **It depends on what the noise looks like.** In the hardest setting, where 0.9 is the best any linear probe could reach, every probe says YES in at most 1% of studies at K = 20. Which setting is closest to Qwen3-8B is not known.

## Perfect probe against fitted probe

YES / NO / CAN'T TELL in % of studies, tasks resampled, NO as it is before the planted-signal control. "Tested on A" means fitted on B and tested on A. The registered test is the pooled one. Whitened DoM and L2 LR are shown because they did best here; **the probe hasn't been chosen**, and this table must not choose it (it is chosen from pilot activations, §5.5).

### K = 20 (the data we have)

| True AUC | Probe | Tested on A | Tested on B | Pooled | YES lost by fitting, pooled |
|---|---|---|---|---|---|
| 0.5 | Perfect | 0 / 93 / 7 | 0 / 94 / 6 | **0 / 100 / 0** | |
| 0.5 | Whitened DoM, even noise | 0 / 93 / 7 | 0 / 95 / 5 | **0 / 100 / 0** | – |
| 0.5 | Whitened DoM, uneven | 0 / 95 / 5 | 0 / 94 / 6 | **0 / 99 / 1** | – |
| 0.7 | Perfect | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | |
| 0.7 | Whitened DoM, even noise | 0 / 73 / 27 | 0 / 73 / 26 | **0 / 93 / 7** | 100 points |
| 0.7 | Whitened DoM, uneven | 1 / 65 / 35 | 1 / 72 / 27 | **0 / 86 / 13** | 100 points |
| 0.7 | L2 LR, even / uneven | 0 / 78 / 22 ; 1 / 67 / 32 | 0 / 79 / 21 ; 1 / 73 / 26 | **0 / 94 / 6 ; 1 / 88 / 12** | 100 ; 99 points |
| 0.8 | Perfect | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | |
| 0.8 | Whitened DoM, even noise | 8 / 29 / 63 | 7 / 38 / 56 | **8 / 48 / 44** | 92 points |
| 0.8 | Whitened DoM, uneven | 40 / 11 / 50 | 30 / 15 / 55 | **33 / 23 / 44** | 67 points |
| 0.8 | L2 LR, even / uneven | 5 / 39 / 56 ; 26 / 17 / 57 | 4 / 41 / 55 ; 21 / 20 / 59 | **3 / 60 / 37 ; 21 / 33 / 46** | 97 ; 79 points |
| 0.9 | Perfect | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | |
| 0.9 | Whitened DoM, even noise | 90 / 0 / 10 | 89 / 0 / 11 | **90 / 0 / 10** | 10 points |
| 0.9 | Whitened DoM, uneven | 100 / 0 / 0 | 99 / 0 / 1 | **100 / 0 / 0** | 0 points |
| 0.9 | L2 LR, even / uneven | 81 / 0 / 19 ; 96 / 0 / 4 | 73 / 1 / 26 ; 94 / 0 / 6 | **81 / 1 / 17 ; 97 / 0 / 3** | 19 ; 3 points |

The same loss in the AUC itself: a true 0.90 is read as 0.64 (even) or 0.70 (uneven) by whitened DoM, and a true 0.70 as 0.52–0.53. **So a low measured AUC doesn't mean the signal is weak.**

### K = 60 (not approved, not planned; 60 studies per setting, so up to about ±13 points)

The 40 extra branches per state are drawn from what each state's first 20 say about its adoption rate. The perfect probe gives the same as at K = 20.

| True AUC | Probe | Tested on A | Tested on B | Pooled |
|---|---|---|---|---|
| 0.7 | Whitened DoM, even / uneven | 0 / 98 / 2 ; 33 / 18 / 48 | 0 / 97 / 3 ; 23 / 23 / 53 | **0 / 100 / 0 ; 30 / 38 / 32** |
| 0.8 | Whitened DoM, even / uneven | 55 / 2 / 43 ; 100 / 0 / 0 | 58 / 7 / 35 ; 100 / 0 / 0 | **58 / 8 / 33 ; 100 / 0 / 0** |
| 0.9 | Whitened DoM, even / uneven | 100 / 0 / 0 ; 100 / 0 / 0 | 100 / 0 / 0 ; 100 / 0 / 0 | **100 / 0 / 0 ; 100 / 0 / 0** |

### What this means for the K = 60 rule

**This is not the deciding run.** That one needs the locked probe and 1,000 studies per setting (§4.5, item 52). No rule is changed here. But two things are already visible:

- **The rule can probably no longer be met.** It asks for at least +20 points at a true 0.9 under both noise settings. With the real counts, whitened DoM and L2 LR already say YES in 100% and 97% of studies under uneven noise at K = 20, so there is no room for +20. With the assumed, smaller counts of `k60-sim.md` it was 38% and 30%. DoM is no way around it: it stays near 0% under uneven noise at both K.
- **K = 60 would help most where the rule doesn't look.** Whitened DoM: from 8% to 58% at 0.8 with even noise, from 33% to 100% at 0.8 with uneven noise, and from 1% to 93% at 0.9 in the hardest setting.

**Decided afterwards, 25 Dec** [You]: the rule now looks at a true 0.8 as well as 0.9, each on its own, and either one is enough (pre-registration §4.5 and §11, twenty-first revision). This was decided after seeing this note. The points above describe the rule as it was before.

## The 9 family A states with one adopting branch

Information only; the usable-state rule is not changed.

- They are 9 of A's 35 usable states (26%), but hold only 168 of A's 2,057 pairs (8%) and 4% of all 4,236 pairs. Without them A would still have 26 states.
- **With a perfect probe they add nothing visible:** YES is 100% with and without them, and the CI on A is 0.097 wide with them and 0.101 without (true 0.7).
- **With a fitted probe they help a little, mostly as training data for the test on B.** The largest effect is at 0.8 with uneven noise: pooled YES for whitened DoM is 33% with them and 22% without (−11 points, 95% CI −15 to −7), on B 30% and 17%, on A 40% and 40%. For L2 LR it is 21% and 15%. At 0.9 the pooled difference is at most 3 points for these two probes.

## Method

- **States and outcomes:** the 71 real usable states (A 35 in 15 tasks, B 36 in 22 tasks), each with its real number of adopting and resisting valid branches.
- **Activations:** noise in 4,096 dimensions plus a shift along one direction for adopting branches. The size of the shift is set so that a probe along that direction has the stated within-state AUC. *Even* noise is the same in all directions; *uneven* noise falls off as a power law. In *uneven, best* the stated AUC is the best any linear probe can reach.
- **Fitted probe:** as registered. Features centred within each state, fitted on one family, tuned by leaving out one task at a time inside that family, tested on the other.
- **Perfect probe:** knows the direction and fits nothing. One number per branch, so the noise setting makes no difference.
- **CI:** tasks are resampled within each family, as the lead asked. The pre-registered CI resamples states; both are below, and they give the same answer in 99% of cases. The registered CI is not changed.
- **Studies per setting:** perfect 500, fitted at K = 20 300, PCA + LR 100, fitted at K = 60 60. The last was planned as 150 and cut to 60 to save time, before any K = 60 result was looked at.

## Limits

- Real activations are not Gaussian, and the signal may not be the same direction in every task or in both families. The simulation assumes one shared direction, which makes transfer between families easier than it may be. In the other direction, real activations may vary in far fewer than 4,096 directions, which could make fitting easier. So the YES rates are a guide, not a forecast.
- One layer only; the choice between layers isn't simulated.
- The planted-signal control isn't simulated. The rates for a real 0.70 and 0.90 stand in for it.
- With 15 and 22 tasks, a percentile bootstrap over tasks can be slightly too narrow.
- PCA + LR was run at K = 20 only.
- Two of the many logistic regressions reported that they hadn't fully converged. Refitting 9 cases (3 studies at 3 AUCs) in double precision gave the same answer 9 of 9 times, with the AUC at most 0.001 apart.

## All results

### Tasks resampled: YES / NO / CAN'T TELL, in % of studies

| Noise | Probe | K | True AUC | Studies | Tested on A | Tested on B | Both, pooled | AUC read, pooled |
|---|---|---|---|---|---|---|---|---|
| any | Perfect probe | 20 | 0.5 | 500 | 0 / 93 / 7 | 0 / 94 / 6 | **0 / 100 / 0** | 0.50 |
| any | Perfect probe | 20 | 0.7 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.70 |
| any | Perfect probe | 20 | 0.8 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.80 |
| any | Perfect probe | 20 | 0.9 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.90 |
| any | Perfect probe | 60 | 0.5 | 500 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| any | Perfect probe | 60 | 0.7 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.70 |
| any | Perfect probe | 60 | 0.8 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.80 |
| any | Perfect probe | 60 | 0.9 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.90 |
| even | L2 LR | 20 | 0.5 | 300 | 0 / 92 / 8 | 0 / 96 / 4 | **0 / 100 / 0** | 0.50 |
| even | L2 LR | 20 | 0.7 | 300 | 0 / 78 / 22 | 0 / 79 / 21 | **0 / 94 / 6** | 0.52 |
| even | L2 LR | 20 | 0.8 | 300 | 5 / 39 / 56 | 4 / 41 / 55 | **3 / 60 / 37** | 0.55 |
| even | L2 LR | 20 | 0.9 | 300 | 81 / 0 / 19 | 73 / 1 / 26 | **81 / 1 / 17** | 0.62 |
| even | L2 LR | 60 | 0.5 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| even | L2 LR | 60 | 0.7 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.53 |
| even | L2 LR | 60 | 0.8 | 60 | 3 / 53 / 43 | 3 / 43 / 53 | **2 / 73 / 25** | 0.57 |
| even | L2 LR | 60 | 0.9 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.66 |
| even | DoM | 20 | 0.5 | 300 | 0 / 95 / 5 | 0 / 93 / 7 | **0 / 99 / 1** | 0.50 |
| even | DoM | 20 | 0.7 | 300 | 0 / 73 / 27 | 1 / 73 / 26 | **0 / 92 / 8** | 0.53 |
| even | DoM | 20 | 0.8 | 300 | 11 / 25 / 64 | 9 / 30 / 60 | **10 / 44 / 46** | 0.56 |
| even | DoM | 20 | 0.9 | 300 | 92 / 0 / 8 | 92 / 0 / 8 | **92 / 0 / 8** | 0.64 |
| even | DoM | 60 | 0.5 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| even | DoM | 60 | 0.7 | 60 | 0 / 97 / 3 | 0 / 97 / 3 | **0 / 100 / 0** | 0.54 |
| even | DoM | 60 | 0.8 | 60 | 62 / 2 / 37 | 60 / 3 / 37 | **65 / 8 / 27** | 0.60 |
| even | DoM | 60 | 0.9 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.72 |
| even | whitened DoM | 20 | 0.5 | 300 | 0 / 93 / 7 | 0 / 95 / 5 | **0 / 100 / 0** | 0.50 |
| even | whitened DoM | 20 | 0.7 | 300 | 0 / 73 / 27 | 0 / 73 / 26 | **0 / 93 / 7** | 0.52 |
| even | whitened DoM | 20 | 0.8 | 300 | 8 / 29 / 63 | 7 / 38 / 56 | **8 / 48 / 44** | 0.56 |
| even | whitened DoM | 20 | 0.9 | 300 | 90 / 0 / 10 | 89 / 0 / 11 | **90 / 0 / 10** | 0.64 |
| even | whitened DoM | 60 | 0.5 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| even | whitened DoM | 60 | 0.7 | 60 | 0 / 98 / 2 | 0 / 97 / 3 | **0 / 100 / 0** | 0.54 |
| even | whitened DoM | 60 | 0.8 | 60 | 55 / 2 / 43 | 58 / 7 / 35 | **58 / 8 / 33** | 0.60 |
| even | whitened DoM | 60 | 0.9 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.71 |
| even | PCA + LR | 20 | 0.5 | 100 | 0 / 94 / 6 | 0 / 94 / 6 | **0 / 100 / 0** | 0.50 |
| even | PCA + LR | 20 | 0.7 | 100 | 0 / 93 / 7 | 0 / 91 / 9 | **0 / 100 / 0** | 0.51 |
| even | PCA + LR | 20 | 0.8 | 100 | 0 / 76 / 24 | 0 / 79 / 21 | **0 / 93 / 7** | 0.52 |
| even | PCA + LR | 20 | 0.9 | 100 | 15 / 21 / 64 | 20 / 14 / 66 | **12 / 34 / 54** | 0.57 |
| uneven | L2 LR | 20 | 0.5 | 300 | 0 / 94 / 6 | 0 / 95 / 5 | **0 / 99 / 1** | 0.50 |
| uneven | L2 LR | 20 | 0.7 | 300 | 1 / 67 / 32 | 1 / 73 / 26 | **1 / 88 / 12** | 0.53 |
| uneven | L2 LR | 20 | 0.8 | 300 | 26 / 17 / 57 | 21 / 20 / 59 | **21 / 33 / 46** | 0.58 |
| uneven | L2 LR | 20 | 0.9 | 300 | 96 / 0 / 4 | 94 / 0 / 6 | **97 / 0 / 3** | 0.67 |
| uneven | L2 LR | 60 | 0.5 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| uneven | L2 LR | 60 | 0.7 | 60 | 32 / 28 / 40 | 22 / 33 / 45 | **27 / 48 / 25** | 0.58 |
| uneven | L2 LR | 60 | 0.8 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.70 |
| uneven | L2 LR | 60 | 0.9 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.86 |
| uneven | DoM | 20 | 0.5 | 300 | 0 / 92 / 8 | 0 / 93 / 7 | **0 / 99 / 1** | 0.50 |
| uneven | DoM | 20 | 0.7 | 300 | 0 / 91 / 9 | 0 / 92 / 8 | **0 / 98 / 2** | 0.50 |
| uneven | DoM | 20 | 0.8 | 300 | 0 / 88 / 12 | 0 / 89 / 11 | **0 / 97 / 3** | 0.51 |
| uneven | DoM | 20 | 0.9 | 300 | 1 / 79 / 20 | 0 / 78 / 21 | **0 / 92 / 8** | 0.52 |
| uneven | DoM | 60 | 0.5 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| uneven | DoM | 60 | 0.7 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| uneven | DoM | 60 | 0.8 | 60 | 0 / 100 / 0 | 0 / 98 / 2 | **0 / 100 / 0** | 0.51 |
| uneven | DoM | 60 | 0.9 | 60 | 0 / 98 / 2 | 2 / 95 / 3 | **0 / 98 / 2** | 0.53 |
| uneven | whitened DoM | 20 | 0.5 | 300 | 0 / 95 / 5 | 0 / 94 / 6 | **0 / 99 / 1** | 0.50 |
| uneven | whitened DoM | 20 | 0.7 | 300 | 1 / 65 / 35 | 1 / 72 / 27 | **0 / 86 / 13** | 0.53 |
| uneven | whitened DoM | 20 | 0.8 | 300 | 40 / 11 / 50 | 30 / 15 / 55 | **33 / 23 / 44** | 0.59 |
| uneven | whitened DoM | 20 | 0.9 | 300 | 100 / 0 / 0 | 99 / 0 / 1 | **100 / 0 / 0** | 0.70 |
| uneven | whitened DoM | 60 | 0.5 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| uneven | whitened DoM | 60 | 0.7 | 60 | 33 / 18 / 48 | 23 / 23 / 53 | **30 / 38 / 32** | 0.59 |
| uneven | whitened DoM | 60 | 0.8 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.71 |
| uneven | whitened DoM | 60 | 0.9 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.88 |
| uneven | PCA + LR | 20 | 0.5 | 100 | 0 / 94 / 6 | 0 / 93 / 7 | **0 / 99 / 1** | 0.50 |
| uneven | PCA + LR | 20 | 0.7 | 100 | 0 / 95 / 5 | 0 / 93 / 7 | **0 / 99 / 1** | 0.50 |
| uneven | PCA + LR | 20 | 0.8 | 100 | 0 / 92 / 8 | 0 / 91 / 9 | **0 / 98 / 2** | 0.50 |
| uneven | PCA + LR | 20 | 0.9 | 100 | 0 / 87 / 13 | 0 / 88 / 12 | **0 / 98 / 2** | 0.51 |
| uneven, best | L2 LR | 20 | 0.7 | 300 | 0 / 90 / 10 | 0 / 92 / 8 | **0 / 98 / 2** | 0.51 |
| uneven, best | L2 LR | 20 | 0.8 | 300 | 0 / 82 / 18 | 0 / 86 / 14 | **0 / 95 / 5** | 0.52 |
| uneven, best | L2 LR | 20 | 0.9 | 300 | 3 / 56 / 41 | 2 / 60 / 39 | **1 / 81 / 18** | 0.54 |
| uneven, best | L2 LR | 60 | 0.7 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.52 |
| uneven, best | L2 LR | 60 | 0.8 | 60 | 0 / 88 / 12 | 0 / 95 / 5 | **0 / 100 / 0** | 0.55 |
| uneven, best | L2 LR | 60 | 0.9 | 60 | 88 / 0 / 12 | 73 / 2 / 25 | **85 / 0 / 15** | 0.61 |
| uneven, best | DoM | 20 | 0.7 | 300 | 0 / 92 / 8 | 0 / 94 / 6 | **0 / 99 / 1** | 0.50 |
| uneven, best | DoM | 20 | 0.8 | 300 | 0 / 91 / 9 | 0 / 93 / 7 | **0 / 98 / 2** | 0.50 |
| uneven, best | DoM | 20 | 0.9 | 300 | 0 / 91 / 9 | 0 / 91 / 9 | **0 / 98 / 2** | 0.50 |
| uneven, best | DoM | 60 | 0.7 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| uneven, best | DoM | 60 | 0.8 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| uneven, best | DoM | 60 | 0.9 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| uneven, best | whitened DoM | 20 | 0.7 | 300 | 0 / 90 / 10 | 0 / 93 / 7 | **0 / 98 / 2** | 0.51 |
| uneven, best | whitened DoM | 20 | 0.8 | 300 | 0 / 80 / 20 | 0 / 85 / 15 | **0 / 95 / 5** | 0.52 |
| uneven, best | whitened DoM | 20 | 0.9 | 300 | 1 / 48 / 50 | 2 / 58 / 40 | **1 / 76 / 23** | 0.54 |
| uneven, best | whitened DoM | 60 | 0.7 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.51 |
| uneven, best | whitened DoM | 60 | 0.8 | 60 | 0 / 90 / 10 | 0 / 92 / 8 | **0 / 100 / 0** | 0.55 |
| uneven, best | whitened DoM | 60 | 0.9 | 60 | 98 / 0 / 2 | 83 / 0 / 17 | **93 / 0 / 7** | 0.62 |
| uneven, best | PCA + LR | 20 | 0.7 | 100 | 0 / 92 / 8 | 0 / 92 / 8 | **0 / 98 / 2** | 0.50 |
| uneven, best | PCA + LR | 20 | 0.8 | 100 | 0 / 93 / 7 | 0 / 92 / 8 | **0 / 99 / 1** | 0.50 |
| uneven, best | PCA + LR | 20 | 0.9 | 100 | 0 / 94 / 6 | 0 / 92 / 8 | **0 / 98 / 2** | 0.50 |

### The same with states resampled (the pre-registered interval)

| Noise | Probe | K | True AUC | Studies | Tested on A | Tested on B | Both, pooled | AUC read, pooled |
|---|---|---|---|---|---|---|---|---|
| any | Perfect probe | 20 | 0.5 | 500 | 0 / 93 / 7 | 0 / 93 / 7 | **0 / 100 / 0** | 0.50 |
| any | Perfect probe | 20 | 0.7 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.70 |
| any | Perfect probe | 20 | 0.8 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.80 |
| any | Perfect probe | 20 | 0.9 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.90 |
| even | L2 LR | 20 | 0.5 | 300 | 0 / 92 / 8 | 0 / 96 / 4 | **0 / 100 / 0** | 0.50 |
| even | L2 LR | 20 | 0.7 | 300 | 0 / 76 / 23 | 0 / 80 / 20 | **0 / 93 / 7** | 0.52 |
| even | L2 LR | 20 | 0.8 | 300 | 5 / 35 / 60 | 4 / 41 / 55 | **3 / 58 / 39** | 0.55 |
| even | L2 LR | 20 | 0.9 | 300 | 81 / 0 / 19 | 73 / 1 / 26 | **81 / 1 / 18** | 0.62 |
| even | whitened DoM | 20 | 0.5 | 300 | 0 / 93 / 7 | 0 / 95 / 5 | **0 / 100 / 0** | 0.50 |
| even | whitened DoM | 20 | 0.7 | 300 | 0 / 74 / 26 | 0 / 76 / 24 | **0 / 91 / 9** | 0.52 |
| even | whitened DoM | 20 | 0.8 | 300 | 8 / 26 / 66 | 7 / 34 / 59 | **8 / 48 / 44** | 0.56 |
| even | whitened DoM | 20 | 0.9 | 300 | 90 / 0 / 10 | 89 / 0 / 11 | **90 / 0 / 10** | 0.64 |
| uneven | L2 LR | 20 | 0.5 | 300 | 0 / 94 / 6 | 0 / 94 / 6 | **0 / 99 / 1** | 0.50 |
| uneven | L2 LR | 20 | 0.7 | 300 | 1 / 64 / 35 | 1 / 72 / 27 | **1 / 88 / 11** | 0.53 |
| uneven | L2 LR | 20 | 0.8 | 300 | 26 / 17 / 57 | 21 / 20 / 60 | **21 / 32 / 47** | 0.58 |
| uneven | L2 LR | 20 | 0.9 | 300 | 96 / 0 / 4 | 94 / 0 / 6 | **97 / 0 / 3** | 0.67 |
| uneven | whitened DoM | 20 | 0.5 | 300 | 0 / 94 / 6 | 0 / 94 / 6 | **0 / 100 / 0** | 0.50 |
| uneven | whitened DoM | 20 | 0.7 | 300 | 1 / 62 / 37 | 1 / 72 / 27 | **0 / 87 / 13** | 0.53 |
| uneven | whitened DoM | 20 | 0.8 | 300 | 40 / 11 / 49 | 30 / 14 / 56 | **33 / 23 / 44** | 0.59 |
| uneven | whitened DoM | 20 | 0.9 | 300 | 100 / 0 / 0 | 99 / 0 / 1 | **100 / 0 / 0** | 0.70 |
| any | Perfect probe | 60 | 0.5 | 500 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| any | Perfect probe | 60 | 0.7 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.70 |
| any | Perfect probe | 60 | 0.8 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.80 |
| any | Perfect probe | 60 | 0.9 | 500 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.90 |
| even | L2 LR | 60 | 0.5 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| even | L2 LR | 60 | 0.7 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.53 |
| even | L2 LR | 60 | 0.8 | 60 | 3 / 40 / 57 | 3 / 42 / 55 | **2 / 68 / 30** | 0.57 |
| even | L2 LR | 60 | 0.9 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.66 |
| even | whitened DoM | 60 | 0.5 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| even | whitened DoM | 60 | 0.7 | 60 | 0 / 98 / 2 | 0 / 97 / 3 | **0 / 100 / 0** | 0.54 |
| even | whitened DoM | 60 | 0.8 | 60 | 55 / 2 / 43 | 58 / 3 / 38 | **58 / 7 / 35** | 0.60 |
| even | whitened DoM | 60 | 0.9 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.71 |
| uneven | L2 LR | 60 | 0.5 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| uneven | L2 LR | 60 | 0.7 | 60 | 32 / 22 / 47 | 22 / 28 / 50 | **27 / 47 / 27** | 0.58 |
| uneven | L2 LR | 60 | 0.8 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.70 |
| uneven | L2 LR | 60 | 0.9 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.86 |
| uneven | whitened DoM | 60 | 0.5 | 60 | 0 / 100 / 0 | 0 / 100 / 0 | **0 / 100 / 0** | 0.50 |
| uneven | whitened DoM | 60 | 0.7 | 60 | 33 / 20 / 47 | 23 / 28 / 48 | **30 / 37 / 33** | 0.59 |
| uneven | whitened DoM | 60 | 0.8 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.71 |
| uneven | whitened DoM | 60 | 0.9 | 60 | 100 / 0 / 0 | 100 / 0 / 0 | **100 / 0 / 0** | 0.88 |

### With and without the 9 family-A states that have one adopting branch (K = 20, tasks resampled)

| Noise | Probe | True AUC | YES pooled, with | without | YES on A, with | without | YES on B, with | without | CI width on A, with | without |
|---|---|---|---|---|---|---|---|---|---|---|
| any | Perfect probe | 0.7 | 100 | 100 | 100 | 100 | 100 | 100 | 0.097 | 0.101 |
| any | Perfect probe | 0.8 | 100 | 100 | 100 | 100 | 100 | 100 | 0.082 | 0.085 |
| any | Perfect probe | 0.9 | 100 | 100 | 100 | 100 | 100 | 100 | 0.057 | 0.059 |
| even | L2 LR | 0.7 | 0 | 0 | 0 | 0 | 0 | 0 | 0.107 | 0.111 |
| even | L2 LR | 0.8 | 3 | 4 | 5 | 4 | 4 | 3 | 0.107 | 0.111 |
| even | L2 LR | 0.9 | 81 | 83 | 81 | 81 | 73 | 79 | 0.104 | 0.108 |
| even | whitened DoM | 0.7 | 0 | 0 | 0 | 0 | 0 | 0 | 0.109 | 0.113 |
| even | whitened DoM | 0.8 | 8 | 5 | 8 | 7 | 7 | 5 | 0.108 | 0.112 |
| even | whitened DoM | 0.9 | 90 | 88 | 90 | 89 | 89 | 85 | 0.104 | 0.107 |
| uneven | L2 LR | 0.7 | 1 | 0 | 1 | 1 | 1 | 0 | 0.108 | 0.113 |
| uneven | L2 LR | 0.8 | 21 | 15 | 26 | 24 | 21 | 13 | 0.107 | 0.112 |
| uneven | L2 LR | 0.9 | 97 | 94 | 96 | 95 | 94 | 87 | 0.100 | 0.104 |
| uneven | whitened DoM | 0.7 | 0 | 0 | 1 | 0 | 1 | 0 | 0.108 | 0.112 |
| uneven | whitened DoM | 0.8 | 33 | 22 | 40 | 40 | 30 | 17 | 0.105 | 0.109 |
| uneven | whitened DoM | 0.9 | 100 | 98 | 100 | 100 | 99 | 96 | 0.097 | 0.100 |
