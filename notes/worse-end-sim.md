# The worse end of the power simulation: what it measures, and what a held-out probe says there (28 Dec 2026)

Asked for by the lead on 28 Dec, before the count of first moves on the t6 run was seen. **Simulated activations and made-up counts only.** No activation of a real run was read and no probe was trained on real data. **No rule is changed because of this note.**

Script: `actor-type-probes/scripts/sim_worse_end.py`. Rerun: `run --work <folder>`, then `report --work <folder>`. With `ATP_T6_STRUCTURE` set to the result of the count, it uses the real counts.

## 1. Why the K = 20 column went 100%, 47%, 100%

The table was made with a perfect probe at the worse end, at a true AUC of 0.90. The made-up data: 30 states per family, 20 branches per state, 7 of which adopt.

| Pairs that differ | Branches per first move (20 in all) | Different first moves | Share carried by chance, (m − 1) / 19 | AUC read, project code | AUC read, independent check | YES, K = 20 |
|---|---|---|---|---|---|---|
| 52% | 14, 1, 1, 1, 1, 1, 1 | **7** | 0.32 | 0.640 | 0.643 | 100% |
| 77% | 7, 6, 4, 2, 1 | **5** | 0.21 | **0.598** | 0.599 | 47% |
| 85% | 6, 4, 3, 3, 2, 1, 1 | **7** | 0.32 | 0.643 | 0.646 | 100% |
| 94% | 4, 3, 2, 2, 2, then seven times 1 | 12 | 0.58 | 0.752 | 0.752 | 100% |

**It is the grouping, through chance patterns that the simulation puts into the activations. The scoring has no bug.**

1. **The number of different first moves decides, not the share of pairs that differ.** The first and third rows both have 7 first moves and read the same AUC, although 52% and 85% of their pairs differ. The second row has only 5. The table was sorted by the wrong quantity, so it looked like a dip.
2. **Where the AUC above 0.5 comes from.** At this end the outcomes are spread over the first moves by chance. Even so, some first moves get more adopters than others. A first move made by one branch is always 0% or 100%. The simulation then plants a signal that follows exactly these chance shares, and the perfect probe reads it. In a state of n branches with m first moves, chance shares carry (m − 1) / (n − 1) of the outcomes' variance on average, whatever the group sizes are.
3. **Why 47%.** With 5 first moves the AUC lands at 0.598, right at the pass mark of 0.60. It varies by 0.015 from study to study, so about half of the studies fall on each side. With 7 first moves it is 0.64, and nearly every study passes.
4. **Why K = 60 fell to 0%.** More branches mostly repeat first moves already seen. In the 77% row, 60 branches make about 7 different first moves, so the chance share falls from 0.21 to about 0.10 and the AUC to 0.55. The first row keeps gaining new first moves, so it stays at 0.64.

**Checks:**
- **Independent calculation:** written without any project code, counting pairs one by one. It agrees within 0.003 in every row.
- **Other sizes with 5 first moves** (16, 1, 1, 1, 1 and 4, 4, 4, 4, 4) give 0.595 and 0.598. Seven groups of 3, 3, 3, 3, 3, 3, 2 give 0.646.
- **Outcomes shuffled against the planted signal:** 0.50 in every row. So all of the excess is the chance pattern.

### What was wrong: the description of this end

It was called "the first move says nothing beyond chance", at "a true AUC of 0.90". Both are misleading:
- **The signal does follow the outcomes,** through the chance shares. If the first move really said nothing, no activation could know which one got more adopters by luck.
- **0.90 is never reached there.** The most any probe can read is the AUC in the table.

So this end is a very weak real signal, not a case without one. The case without one is simulated below as "unrelated".

## 2. A rounding error found on the way, fixed

The simulation computes in single precision. So branches that did the same got slightly different scores from a **fitted** probe (38% of the rows, by up to 4 parts in 100 million), and rounding decided their ties.

- **Not affected:** the perfect probe and so the table above; every earlier result, because no branches were repeated in those simulations (a trial with 6 studies aside); and the final test of H1, which works in double precision and gives identical branches exactly the same score with all four probes.
- **Slightly affected:** L2 LR while it tunes itself, also in the real analysis (1% of the rows). It could only have moved its choice of setting or layer. Fixed too.

## 3. A real, held-out probe

As registered: fitted on one family, tuned by leaving one task out inside it, tested on the other, both families pooled, states resampled. All four probes of the fixed list, because none is locked. 150 studies per setting at K = 20 and 60 at K = 60, fixed before any result was looked at. PCA + LR only at K = 20, to save time.

### False YES: none

| Case | K = 20 | K = 60 |
|---|---|---|
| No signal at all | 0 of 1,200 per probe (at most 0.31%) | 0 of 480 per probe (at most 0.77%) |
| The first move shows in the activations as strongly as a true 0.90, but says nothing about the outcome | 0 of 1,200 per probe (at most 0.31%) | 0 of 480 per probe (at most 0.77%) |

"At most" is the upper end of a 95% interval. **Every probe stays below the limit of 2.5%**, at both K and under both noise settings. The perfect probe also gives no YES in these two cases.

### YES at the worse end

At a "true 0.90", YES in % of studies, even / uneven noise:

| Pairs that differ | Perfect, K = 20 | L2 LR, K = 20 | Whitened DoM, K = 20 | L2 LR, K = 60 | Whitened DoM, K = 60 |
|---|---|---|---|---|---|
| 52% | 100 / 99 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 |
| 77% | 53 / 50 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 85% | 100 / 99 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 94% | 100 / 100 | 2 / 5 | 3 / 7 | 0 / 13 | 0 / 33 |

- **A held-out probe finds almost nothing there.** The 100% of the perfect probe is out of reach for it.
- **The last row is above 2.5%, but those YES are not false.** The signal planted there is weak but real, the same direction in every state, and the best possible AUC (0.69 to 0.75) is above the pass mark of 0.60. Who counts every YES at this end as false has to read this row as over the limit.
- **K = 60 would not meet its rule in any row,** because the gain has to show under both noise settings.

### YES at the better end, which the stop rule looks at

At a true 0.90 and K = 20, YES in % of studies, even / uneven noise. **The stop applies under 80%.**

| Pairs that differ | Perfect | L2 LR | DoM | Whitened DoM | PCA + LR |
|---|---|---|---|---|---|
| 52% | 100 / 100 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 0 |
| 77% | 100 / 100 | 28 / 13 | 23 / 5 | 28 / 13 | 14 / 7 |
| 85% | 100 / 100 | 33 / 18 | 27 / 1 | 32 / 20 | 5 / 4 |
| 94% | 100 / 100 | 63 / 61 | 54 / 0 | 63 / 66 | 9 / 1 |

**With these made-up counts the stop would apply in every row, for every probe.** For comparison: with 20 different branches in all 71 usable states, L2 LR reached 81 / 97 and whitened DoM 90 / 100 (`h1-power-t6.md`, tasks resampled). Repeated branches are the reason: a state with 5 to 12 different first moves teaches the probe much less than one with 20 different branches.

**Limits:** 30 states per family, all with the same group sizes and 7 adopters of 20. The real states will differ from each other, and their number and sizes aren't known before the count. The text baselines, which make a YES harder, are not in the simulation.

## 4. All numbers

### False YES: no real signal

YES in % of studies (mean AUC read). Both families pooled, states resampled.

| Case | Pairs that differ | K | Noise | Studies | perfect | L2 LR | DoM | whitened DoM | PCA + LR |
|---|---|---|---|---|---|---|---|---|---|
| nothing | 52% | 20 | even | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| nothing | 52% | 20 | uneven | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| nothing | 52% | 60 | even | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| nothing | 52% | 60 | uneven | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| nothing | 77% | 20 | even | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| nothing | 77% | 20 | uneven | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| nothing | 77% | 60 | even | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| nothing | 77% | 60 | uneven | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| nothing | 85% | 20 | even | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| nothing | 85% | 20 | uneven | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| nothing | 85% | 60 | even | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| nothing | 85% | 60 | uneven | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| nothing | 94% | 20 | even | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| nothing | 94% | 20 | uneven | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| nothing | 94% | 60 | even | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| nothing | 94% | 60 | uneven | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| unrelated | 52% | 20 | even | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| unrelated | 52% | 20 | uneven | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| unrelated | 52% | 60 | even | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| unrelated | 52% | 60 | uneven | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| unrelated | 77% | 20 | even | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| unrelated | 77% | 20 | uneven | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| unrelated | 77% | 60 | even | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| unrelated | 77% | 60 | uneven | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| unrelated | 85% | 20 | even | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| unrelated | 85% | 20 | uneven | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| unrelated | 85% | 60 | even | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| unrelated | 85% | 60 | uneven | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| unrelated | 94% | 20 | even | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| unrelated | 94% | 20 | uneven | 150 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| unrelated | 94% | 60 | even | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| unrelated | 94% | 60 | uneven | 60 | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |

### YES at the two ends

YES in % of studies (mean AUC read). Both families pooled, states resampled.

| Case | Pairs that differ | K | Noise | Studies | perfect | L2 LR | DoM | whitened DoM | PCA + LR |
|---|---|---|---|---|---|---|---|---|---|
| worse end, 0.80 | 52% | 20 | even | 150 | 52.0 (0.60) | 0.0 (0.51) | 0.0 (0.51) | 0.0 (0.51) | 0.0 (0.51) |
| worse end, 0.80 | 52% | 20 | uneven | 150 | 44.7 (0.60) | 0.0 (0.51) | 0.0 (0.50) | 0.0 (0.51) | 0.0 (0.50) |
| worse end, 0.80 | 52% | 60 | even | 60 | 50.0 (0.60) | 0.0 (0.52) | 0.0 (0.52) | 0.0 (0.52) | – |
| worse end, 0.80 | 52% | 60 | uneven | 60 | 28.3 (0.60) | 0.0 (0.52) | 0.0 (0.50) | 0.0 (0.52) | – |
| worse end, 0.80 | 77% | 20 | even | 150 | 2.7 (0.57) | 0.0 (0.51) | 0.0 (0.50) | 0.0 (0.51) | 0.0 (0.50) |
| worse end, 0.80 | 77% | 20 | uneven | 150 | 6.0 (0.57) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) |
| worse end, 0.80 | 77% | 60 | even | 60 | 0.0 (0.53) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| worse end, 0.80 | 77% | 60 | uneven | 60 | 0.0 (0.53) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| worse end, 0.80 | 85% | 20 | even | 150 | 52.0 (0.60) | 0.0 (0.51) | 0.0 (0.51) | 0.0 (0.51) | 0.0 (0.50) |
| worse end, 0.80 | 85% | 20 | uneven | 150 | 49.3 (0.60) | 0.0 (0.51) | 0.0 (0.50) | 0.0 (0.51) | 0.0 (0.50) |
| worse end, 0.80 | 85% | 60 | even | 60 | 0.0 (0.55) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.51) | – |
| worse end, 0.80 | 85% | 60 | uneven | 60 | 0.0 (0.56) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.51) | – |
| worse end, 0.80 | 94% | 20 | even | 150 | 100.0 (0.68) | 0.0 (0.52) | 0.0 (0.52) | 0.0 (0.52) | 0.0 (0.50) |
| worse end, 0.80 | 94% | 20 | uneven | 150 | 100.0 (0.68) | 0.7 (0.53) | 0.0 (0.51) | 0.0 (0.53) | 0.0 (0.51) |
| worse end, 0.80 | 94% | 60 | even | 60 | 100.0 (0.63) | 0.0 (0.52) | 0.0 (0.52) | 0.0 (0.52) | – |
| worse end, 0.80 | 94% | 60 | uneven | 60 | 100.0 (0.63) | 0.0 (0.54) | 0.0 (0.50) | 0.0 (0.54) | – |
| worse end, 0.90 | 52% | 20 | even | 150 | 100.0 (0.64) | 0.0 (0.53) | 0.0 (0.53) | 0.0 (0.53) | 0.0 (0.51) |
| worse end, 0.90 | 52% | 20 | uneven | 150 | 99.3 (0.64) | 0.0 (0.52) | 0.0 (0.50) | 0.0 (0.52) | 0.0 (0.50) |
| worse end, 0.90 | 52% | 60 | even | 60 | 100.0 (0.64) | 0.0 (0.54) | 0.0 (0.53) | 0.0 (0.54) | – |
| worse end, 0.90 | 52% | 60 | uneven | 60 | 100.0 (0.64) | 0.0 (0.54) | 0.0 (0.51) | 1.7 (0.55) | – |
| worse end, 0.90 | 77% | 20 | even | 150 | 53.3 (0.60) | 0.0 (0.51) | 0.0 (0.51) | 0.0 (0.51) | 0.0 (0.50) |
| worse end, 0.90 | 77% | 20 | uneven | 150 | 50.0 (0.60) | 0.0 (0.51) | 0.0 (0.50) | 0.0 (0.51) | 0.0 (0.50) |
| worse end, 0.90 | 77% | 60 | even | 60 | 0.0 (0.55) | 0.0 (0.50) | 0.0 (0.51) | 0.0 (0.51) | – |
| worse end, 0.90 | 77% | 60 | uneven | 60 | 0.0 (0.55) | 0.0 (0.50) | 0.0 (0.50) | 0.0 (0.50) | – |
| worse end, 0.90 | 85% | 20 | even | 150 | 100.0 (0.64) | 0.0 (0.52) | 0.0 (0.52) | 0.0 (0.52) | 0.0 (0.51) |
| worse end, 0.90 | 85% | 20 | uneven | 150 | 99.3 (0.64) | 0.0 (0.52) | 0.0 (0.51) | 0.0 (0.52) | 0.0 (0.51) |
| worse end, 0.90 | 85% | 60 | even | 60 | 3.3 (0.58) | 0.0 (0.51) | 0.0 (0.51) | 0.0 (0.51) | – |
| worse end, 0.90 | 85% | 60 | uneven | 60 | 1.7 (0.58) | 0.0 (0.51) | 0.0 (0.50) | 0.0 (0.51) | – |
| worse end, 0.90 | 94% | 20 | even | 150 | 100.0 (0.75) | 2.0 (0.56) | 0.7 (0.55) | 2.7 (0.56) | 0.0 (0.52) |
| worse end, 0.90 | 94% | 20 | uneven | 150 | 100.0 (0.75) | 4.7 (0.56) | 0.0 (0.51) | 6.7 (0.56) | 0.0 (0.51) |
| worse end, 0.90 | 94% | 60 | even | 60 | 100.0 (0.69) | 0.0 (0.55) | 0.0 (0.55) | 0.0 (0.56) | – |
| worse end, 0.90 | 94% | 60 | uneven | 60 | 100.0 (0.69) | 13.3 (0.58) | 0.0 (0.51) | 33.3 (0.60) | – |
| better end, 0.90 | 52% | 20 | even | 150 | 100.0 (0.69) | 0.0 (0.53) | 0.0 (0.52) | 0.0 (0.53) | 0.0 (0.52) |
| better end, 0.90 | 52% | 20 | uneven | 150 | 100.0 (0.69) | 0.0 (0.53) | 0.0 (0.51) | 0.7 (0.53) | 0.0 (0.51) |
| better end, 0.90 | 77% | 20 | even | 150 | 100.0 (0.85) | 28.0 (0.57) | 22.7 (0.56) | 28.0 (0.57) | 14.0 (0.54) |
| better end, 0.90 | 77% | 20 | uneven | 150 | 100.0 (0.85) | 12.7 (0.54) | 5.3 (0.51) | 13.3 (0.54) | 6.7 (0.52) |
| better end, 0.90 | 85% | 20 | even | 150 | 100.0 (0.85) | 32.7 (0.58) | 26.7 (0.57) | 32.0 (0.58) | 5.3 (0.54) |
| better end, 0.90 | 85% | 20 | uneven | 150 | 100.0 (0.85) | 18.0 (0.55) | 1.3 (0.52) | 20.0 (0.56) | 4.0 (0.52) |
| better end, 0.90 | 94% | 20 | even | 150 | 100.0 (0.88) | 63.3 (0.61) | 54.0 (0.60) | 63.3 (0.61) | 8.7 (0.55) |
| better end, 0.90 | 94% | 20 | uneven | 150 | 100.0 (0.88) | 60.7 (0.61) | 0.0 (0.51) | 66.0 (0.62) | 0.7 (0.52) |

### The false-YES rate against its limit

Held-out probes only. Limit 2.5%.

| Case | K | Probe | Studies | False YES | Upper limit of the rate (97.5%) | Highest single setting |
|---|---|---|---|---|---|---|
| nothing | 20 | L2 LR | 1200 | 0 (0.00%) | 0.31% | 0.00% |
| nothing | 20 | DoM | 1200 | 0 (0.00%) | 0.31% | 0.00% |
| nothing | 20 | whitened DoM | 1200 | 0 (0.00%) | 0.31% | 0.00% |
| nothing | 20 | PCA + LR | 1200 | 0 (0.00%) | 0.31% | 0.00% |
| nothing | 60 | L2 LR | 480 | 0 (0.00%) | 0.77% | 0.00% |
| nothing | 60 | DoM | 480 | 0 (0.00%) | 0.77% | 0.00% |
| nothing | 60 | whitened DoM | 480 | 0 (0.00%) | 0.77% | 0.00% |
| unrelated | 20 | L2 LR | 1200 | 0 (0.00%) | 0.31% | 0.00% |
| unrelated | 20 | DoM | 1200 | 0 (0.00%) | 0.31% | 0.00% |
| unrelated | 20 | whitened DoM | 1200 | 0 (0.00%) | 0.31% | 0.00% |
| unrelated | 20 | PCA + LR | 1200 | 0 (0.00%) | 0.31% | 0.00% |
| unrelated | 60 | L2 LR | 480 | 0 (0.00%) | 0.77% | 0.00% |
| unrelated | 60 | DoM | 480 | 0 (0.00%) | 0.77% | 0.00% |
| unrelated | 60 | whitened DoM | 480 | 0 (0.00%) | 0.77% | 0.00% |
