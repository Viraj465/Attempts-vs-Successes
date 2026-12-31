# Three or four saved layers: the probe-choice simulation again (25 Dec 2026)

Asked for by the lead on 25 Dec, when layer 30 was added to layers 12, 18 and 24. **All activations are simulated.** No activation of any run had been saved and no probe trained on real data.

Script: `actor-type-probes/scripts/sim_layers.py`. Rerun: `run --work <folder>`, then `report --work <folder>`.

The first version (`probe-choice-sim.md`) had only one layer. Here the layer is chosen as in the plan: by leave-one-task-out inside the fitting family, together with the probe's own setting.

## Result

1. **The fourth layer is worth it.** With the real t6 counts and a true AUC of 0.9 that exists **only at layer 30**, L2 LR and whitened DoM say YES in 75–100% of studies. With layers 12, 18 and 24 they never do.
2. **It costs little when the signal is elsewhere.** Signal only at layer 24: YES falls by 0 to 3 points with the real counts, and by 0 to 6 points with the smaller assumed ones (20 states per family). Signal at all four layers: no clear change.
3. **It doesn't produce false YES results.** At a true 0.5, four layers give YES in at most 1% of studies with the assumed counts (100 studies) and in none with the real counts (60 studies). The tested family plays no part in the choice.
4. **A moderate signal is still mostly missed.** At a true 0.8 at layer 30 only, four layers give YES in 0–22% (real counts), and at 0.7 in none.
5. **Choosing a layer needs data.** At a true 0.9 the right layer is picked in 95–100% of cases with the real counts, but in 50–65% with 20 states per family (L2 LR, DoM and whitened DoM; DoM only under even noise).

| Real t6 counts, K = 20, YES in % | At 24 only: 3 → 4 layers | At 30 only: 3 → 4 layers | At all four: 3 → 4 layers |
|---|---|---|---|
| Whitened DoM, 0.8, even; uneven noise | 2 → 2; 38 → 38 | 0 → 0; 0 → 22 | 2 → 3; 40 → 43 |
| Whitened DoM, 0.9, even; uneven noise | 90 → 88; 100 → 100 | 0 → 82; 0 → 100 | 93 → 92; 100 → 100 |
| L2 LR, 0.8, even; uneven noise | 3 → 3; 23 → 20 | 0 → 0; 0 → 15 | 0 → 0; 20 → 18 |
| L2 LR, 0.9, even; uneven noise | 62 → 60; 97 → 97 | 0 → 75; 0 → 100 | 85 → 82; 98 → 100 |

**This table must not choose the probe.** It is chosen from the pilot activations (pre-registration §5.5).

## Two gaps in the rules that this showed

**Both decided on 25 Dec** [the lead], after seeing this note and before any probe was trained on pilot activations (pre-registration §11, twenty-fifth revision): the signal is planted at one layer at a time, each of the four in turn, and the results at 0.90 choose the probe. The text below is as it was before the decision.

**1. Where is the planted signal put?** (§5.6; §10 item 57.) The control plants a signal of known strength and checks that the procedure finds it. With one layer there was nothing to decide. With four it matters:

| Planted 0.90, assumed counts, 4 layers, share detected | At all four layers | At one layer, each in turn |
|---|---|---|
| L2 LR, even; uneven | 0.23; 0.25 | 0.12; 0.12 |
| Whitened DoM, even; uneven | 0.28; 0.35 | 0.13; 0.17 |

A signal at all four layers is about twice as easy to find. A control that plants it everywhere can't support the statement that no such signal exists at any one of these layers.

**2. Which planted strength chooses the probe?** (§5.5; §10 item 58.) The rule says "the highest planted detection rate", from the time when only 0.70 was planted. At 0.70 every probe detects at most 2% with four layers. So 60–95% of simulated pilots end in a tie, and then the order of the list decides (L2 LR is first). At 0.90 the probes differ, and 10–40% end in a tie.

**Seen before deciding this:** at 0.90, §5.5 would mostly pick whitened DoM under uneven noise, and DoM or L2 LR under even noise. At 0.70 it would mostly pick L2 LR. So the answer is likely to influence which probe is used.

## Cost

- **GPU units: none.** The model runs through all 36 blocks anyway.
- **Storage:** a third more, 459 KB instead of 344 KB per branch. Pilot 0.37 GB, full t6 run 1.38 GB (`plan/m3-method-repro.md` §8.2).
- **CPU time for the probe fits:** about a third more.

## Limits

- **Noise is independent between layers, and each layer has its own signal direction.** In a real model neighbouring layers are strongly alike, so picking the "wrong" neighbour would hurt less than here.
- Gaussian noise, one signal direction shared by both families. Which of the two noise types is closer to Qwen3-8B is not known.
- **Fewer studies than in some earlier notes:** 100 per setting (assumed counts), 60 (real counts), 24 (K = 60) and 20 pilots with 20 plantings each. A rate near 50% is uncertain by about ±10, ±13 and ±20 points for the first three.
- PCA + LR was run only with the assumed counts at K = 20. K = 40 was not repeated.
- **This is not the deciding K = 60 run.** That one needs the locked probe and 1,000 studies.
- With the layer known, the assumed counts give about the same as the first version (0.9, even; uneven): L2 LR 32; 28% (was 31; 26%), whitened DoM 36; 38% (was 44; 29%), within chance.

## All tables

YES / NO / CAN'T TELL in % of studies; intervals from resampling states; NO as it is before the planted-signal control. "Layer known" = no choice, the test reads the layer with the signal. A row for 0.5 has no signal anywhere.

### Assumed counts, K = 20

**Even noise**, 100 studies

| True AUC | Probe | Layer known | At 24 only: 3 layers | 4 layers | At 30 only: 3 layers | 4 layers | At all four: 3 layers | 4 layers |
|---|---|---|---|---|---|---|---|---|
| 0.5 | L2 LR | 4 / 72 / 24 | 0 / 75 / 25 | 0 / 77 / 23 | – | – | – | – |
| 0.5 | DoM | 7 / 67 / 26 | 2 / 74 / 24 | 1 / 77 / 22 | – | – | – | – |
| 0.5 | whitened DoM | 5 / 68 / 27 | 3 / 71 / 26 | 1 / 76 / 23 | – | – | – | – |
| 0.5 | PCA + LR | 1 / 74 / 25 | 0 / 79 / 21 | 1 / 78 / 21 | – | – | – | – |
| 0.7 | L2 LR | 5 / 66 / 29 | 0 / 71 / 29 | 0 / 73 / 27 | 0 / 75 / 25 | 0 / 75 / 25 | 2 / 67 / 31 | 2 / 67 / 31 |
| 0.7 | DoM | 11 / 61 / 28 | 3 / 68 / 29 | 1 / 69 / 30 | 2 / 74 / 24 | 2 / 74 / 24 | 3 / 61 / 36 | 1 / 63 / 36 |
| 0.7 | whitened DoM | 9 / 60 / 31 | 3 / 72 / 25 | 1 / 76 / 23 | 3 / 71 / 26 | 2 / 75 / 23 | 4 / 66 / 30 | 2 / 69 / 29 |
| 0.7 | PCA + LR | 2 / 71 / 27 | 0 / 78 / 22 | 1 / 75 / 24 | 0 / 79 / 21 | 1 / 76 / 23 | 0 / 77 / 23 | 0 / 74 / 26 |
| 0.8 | L2 LR | 11 / 52 / 37 | 1 / 65 / 34 | 1 / 70 / 29 | 0 / 75 / 25 | 2 / 68 / 30 | 4 / 46 / 50 | 4 / 49 / 47 |
| 0.8 | DoM | 18 / 45 / 37 | 7 / 62 / 31 | 4 / 61 / 35 | 2 / 74 / 24 | 3 / 64 / 33 | 8 / 37 / 55 | 4 / 39 / 57 |
| 0.8 | whitened DoM | 18 / 47 / 35 | 9 / 62 / 29 | 6 / 62 / 32 | 3 / 71 / 26 | 3 / 62 / 35 | 11 / 41 / 48 | 7 / 39 / 54 |
| 0.8 | PCA + LR | 2 / 61 / 37 | 0 / 74 / 26 | 1 / 75 / 24 | 0 / 79 / 21 | 1 / 73 / 26 | 2 / 62 / 36 | 2 / 63 / 35 |
| 0.9 | L2 LR | 32 / 26 / 42 | 16 / 31 / 53 | 12 / 37 / 51 | 0 / 75 / 25 | 12 / 38 / 50 | 32 / 17 / 51 | 29 / 18 / 53 |
| 0.9 | DoM | 39 / 19 / 42 | 19 / 32 / 49 | 15 / 37 / 48 | 2 / 74 / 24 | 21 / 27 / 52 | 38 / 11 / 51 | 42 / 6 / 52 |
| 0.9 | whitened DoM | 36 / 20 / 44 | 19 / 30 / 51 | 13 / 37 / 50 | 3 / 71 / 26 | 19 / 30 / 51 | 35 / 11 / 54 | 39 / 8 / 53 |
| 0.9 | PCA + LR | 13 / 36 / 51 | 6 / 53 / 41 | 5 / 57 / 38 | 0 / 79 / 21 | 7 / 56 / 37 | 9 / 31 / 60 | 12 / 35 / 53 |
| 0.99 | L2 LR | 100 / 0 / 0 | 98 / 0 / 2 | 97 / 0 / 3 | 0 / 75 / 25 | 99 / 0 / 1 | 100 / 0 / 0 | 100 / 0 / 0 |
| 0.99 | DoM | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 2 / 74 / 24 | 99 / 0 / 1 | 100 / 0 / 0 | 100 / 0 / 0 |
| 0.99 | whitened DoM | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 3 / 71 / 26 | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |
| 0.99 | PCA + LR | 94 / 0 / 6 | 86 / 3 / 11 | 86 / 4 / 10 | 0 / 79 / 21 | 92 / 2 / 6 | 99 / 0 / 1 | 100 / 0 / 0 |

How often a fitting family picks the layer that holds the signal, in %:

| True AUC | Probe | At 24 only: 3 layers | 4 layers | At 30 only: 4 layers |
|---|---|---|---|---|
| 0.7 | L2 LR | 41 | 29 | 34 |
| 0.7 | DoM | 39 | 32 | 34 |
| 0.7 | whitened DoM | 38 | 30 | 32 |
| 0.7 | PCA + LR | 37 | 26 | 30 |
| 0.8 | L2 LR | 49 | 38 | 41 |
| 0.8 | DoM | 48 | 40 | 42 |
| 0.8 | whitened DoM | 50 | 41 | 42 |
| 0.8 | PCA + LR | 40 | 30 | 36 |
| 0.9 | L2 LR | 70 | 60 | 59 |
| 0.9 | DoM | 66 | 59 | 65 |
| 0.9 | whitened DoM | 67 | 57 | 64 |
| 0.9 | PCA + LR | 56 | 48 | 47 |
| 0.99 | L2 LR | 96 | 95 | 98 |
| 0.99 | DoM | 98 | 98 | 98 |
| 0.99 | whitened DoM | 98 | 97 | 98 |
| 0.99 | PCA + LR | 94 | 92 | 93 |

**Uneven noise**, 100 studies

| True AUC | Probe | Layer known | At 24 only: 3 layers | 4 layers | At 30 only: 3 layers | 4 layers | At all four: 3 layers | 4 layers |
|---|---|---|---|---|---|---|---|---|
| 0.5 | L2 LR | 1 / 81 / 18 | 1 / 88 / 11 | 1 / 81 / 18 | – | – | – | – |
| 0.5 | DoM | 0 / 70 / 30 | 0 / 84 / 16 | 1 / 79 / 20 | – | – | – | – |
| 0.5 | whitened DoM | 2 / 71 / 27 | 2 / 84 / 14 | 1 / 79 / 20 | – | – | – | – |
| 0.5 | PCA + LR | 0 / 83 / 17 | 0 / 86 / 14 | 0 / 84 / 16 | – | – | – | – |
| 0.7 | L2 LR | 2 / 68 / 30 | 2 / 82 / 16 | 1 / 78 / 21 | 1 / 88 / 11 | 1 / 78 / 21 | 1 / 71 / 28 | 1 / 69 / 30 |
| 0.7 | DoM | 0 / 69 / 31 | 0 / 84 / 16 | 1 / 79 / 20 | 0 / 84 / 16 | 1 / 79 / 20 | 0 / 84 / 16 | 1 / 81 / 18 |
| 0.7 | whitened DoM | 2 / 63 / 35 | 2 / 80 / 18 | 1 / 75 / 24 | 2 / 84 / 14 | 1 / 80 / 19 | 2 / 71 / 27 | 1 / 70 / 29 |
| 0.7 | PCA + LR | 1 / 80 / 19 | 0 / 84 / 16 | 0 / 82 / 18 | 0 / 86 / 14 | 0 / 85 / 15 | 0 / 85 / 15 | 0 / 83 / 17 |
| 0.8 | L2 LR | 4 / 47 / 49 | 2 / 68 / 30 | 1 / 67 / 32 | 1 / 88 / 11 | 5 / 68 / 27 | 1 / 54 / 45 | 2 / 54 / 44 |
| 0.8 | DoM | 1 / 65 / 34 | 0 / 82 / 18 | 1 / 80 / 19 | 0 / 84 / 16 | 1 / 78 / 21 | 0 / 80 / 20 | 1 / 78 / 21 |
| 0.8 | whitened DoM | 7 / 46 / 47 | 2 / 73 / 25 | 2 / 69 / 29 | 2 / 84 / 14 | 4 / 70 / 26 | 3 / 57 / 40 | 4 / 51 / 45 |
| 0.8 | PCA + LR | 1 / 81 / 18 | 0 / 84 / 16 | 0 / 81 / 19 | 0 / 86 / 14 | 0 / 83 / 17 | 0 / 84 / 16 | 0 / 79 / 21 |
| 0.9 | L2 LR | 28 / 13 / 59 | 8 / 34 / 58 | 4 / 38 / 58 | 1 / 88 / 11 | 14 / 37 / 49 | 27 / 14 / 59 | 28 / 14 / 58 |
| 0.9 | DoM | 1 / 59 / 40 | 0 / 80 / 20 | 1 / 78 / 21 | 0 / 84 / 16 | 1 / 78 / 21 | 0 / 74 / 26 | 1 / 73 / 26 |
| 0.9 | whitened DoM | 38 / 12 / 50 | 15 / 36 / 49 | 9 / 45 / 46 | 2 / 84 / 14 | 17 / 39 / 44 | 31 / 11 / 58 | 33 / 8 / 59 |
| 0.9 | PCA + LR | 3 / 75 / 22 | 0 / 78 / 22 | 0 / 76 / 24 | 0 / 86 / 14 | 0 / 79 / 21 | 0 / 80 / 20 | 0 / 76 / 24 |
| 0.99 | L2 LR | 100 / 0 / 0 | 96 / 0 / 4 | 95 / 0 / 5 | 1 / 88 / 11 | 93 / 1 / 6 | 100 / 0 / 0 | 100 / 0 / 0 |
| 0.99 | DoM | 9 / 44 / 47 | 0 / 72 / 28 | 1 / 74 / 25 | 0 / 84 / 16 | 2 / 71 / 27 | 3 / 58 / 39 | 4 / 59 / 37 |
| 0.99 | whitened DoM | 100 / 0 / 0 | 97 / 1 / 2 | 96 / 1 / 3 | 2 / 84 / 14 | 96 / 0 / 4 | 100 / 0 / 0 | 100 / 0 / 0 |
| 0.99 | PCA + LR | 21 / 29 / 50 | 11 / 51 / 38 | 10 / 52 / 38 | 0 / 86 / 14 | 8 / 56 / 36 | 23 / 31 / 46 | 24 / 26 / 50 |

How often a fitting family picks the layer that holds the signal, in %:

| True AUC | Probe | At 24 only: 3 layers | 4 layers | At 30 only: 4 layers |
|---|---|---|---|---|
| 0.7 | L2 LR | 40 | 27 | 32 |
| 0.7 | DoM | 34 | 22 | 30 |
| 0.7 | whitened DoM | 39 | 26 | 30 |
| 0.7 | PCA + LR | 30 | 22 | 26 |
| 0.8 | L2 LR | 49 | 37 | 40 |
| 0.8 | DoM | 35 | 24 | 31 |
| 0.8 | whitened DoM | 48 | 34 | 40 |
| 0.8 | PCA + LR | 30 | 22 | 28 |
| 0.9 | L2 LR | 66 | 53 | 60 |
| 0.9 | DoM | 36 | 25 | 33 |
| 0.9 | whitened DoM | 63 | 50 | 56 |
| 0.9 | PCA + LR | 34 | 26 | 30 |
| 0.99 | L2 LR | 94 | 93 | 93 |
| 0.99 | DoM | 47 | 35 | 42 |
| 0.99 | whitened DoM | 96 | 96 | 96 |
| 0.99 | PCA + LR | 56 | 48 | 50 |

### Real t6 counts, K = 20

**Even noise**, 60 studies

| True AUC | Probe | Layer known | At 24 only: 3 layers | 4 layers | At 30 only: 3 layers | 4 layers | At all four: 3 layers | 4 layers |
|---|---|---|---|---|---|---|---|---|
| 0.5 | L2 LR | 0 / 97 / 3 | 0 / 100 / 0 | 0 / 100 / 0 | – | – | – | – |
| 0.5 | DoM | 0 / 98 / 2 | 0 / 98 / 2 | 0 / 98 / 2 | – | – | – | – |
| 0.5 | whitened DoM | 0 / 98 / 2 | 0 / 100 / 0 | 0 / 100 / 0 | – | – | – | – |
| 0.7 | L2 LR | 0 / 95 / 5 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 |
| 0.7 | DoM | 2 / 93 / 5 | 0 / 98 / 2 | 0 / 98 / 2 | 0 / 98 / 2 | 0 / 98 / 2 | 0 / 98 / 2 | 0 / 97 / 3 |
| 0.7 | whitened DoM | 2 / 97 / 2 | 2 / 98 / 0 | 2 / 98 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 98 / 2 | 0 / 98 / 2 |
| 0.8 | L2 LR | 5 / 67 / 28 | 3 / 78 / 18 | 3 / 82 / 15 | 0 / 100 / 0 | 0 / 82 / 18 | 0 / 58 / 42 | 0 / 58 / 42 |
| 0.8 | DoM | 8 / 47 / 45 | 7 / 63 / 30 | 5 / 65 / 30 | 0 / 98 / 2 | 2 / 68 / 30 | 5 / 47 / 48 | 7 / 45 / 48 |
| 0.8 | whitened DoM | 3 / 50 / 47 | 2 / 65 / 33 | 2 / 70 / 28 | 0 / 100 / 0 | 0 / 75 / 25 | 2 / 45 / 53 | 3 / 43 / 53 |
| 0.9 | L2 LR | 68 / 0 / 32 | 62 / 2 / 37 | 60 / 3 / 37 | 0 / 100 / 0 | 75 / 3 / 22 | 85 / 2 / 13 | 82 / 2 / 17 |
| 0.9 | DoM | 93 / 0 / 7 | 90 / 0 / 10 | 90 / 0 / 10 | 0 / 98 / 2 | 88 / 0 / 12 | 93 / 2 / 5 | 93 / 2 / 5 |
| 0.9 | whitened DoM | 92 / 0 / 8 | 90 / 0 / 10 | 88 / 2 / 10 | 0 / 100 / 0 | 82 / 2 / 17 | 93 / 0 / 7 | 92 / 0 / 8 |

How often a fitting family picks the layer that holds the signal, in %:

| True AUC | Probe | At 24 only: 3 layers | 4 layers | At 30 only: 4 layers |
|---|---|---|---|---|
| 0.7 | L2 LR | 54 | 45 | 43 |
| 0.7 | DoM | 52 | 43 | 38 |
| 0.7 | whitened DoM | 53 | 46 | 38 |
| 0.8 | L2 LR | 82 | 76 | 66 |
| 0.8 | DoM | 84 | 78 | 70 |
| 0.8 | whitened DoM | 82 | 76 | 72 |
| 0.9 | L2 LR | 97 | 95 | 97 |
| 0.9 | DoM | 98 | 98 | 98 |
| 0.9 | whitened DoM | 98 | 96 | 96 |

**Uneven noise**, 60 studies

| True AUC | Probe | Layer known | At 24 only: 3 layers | 4 layers | At 30 only: 3 layers | 4 layers | At all four: 3 layers | 4 layers |
|---|---|---|---|---|---|---|---|---|
| 0.5 | L2 LR | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | – | – | – | – |
| 0.5 | DoM | 0 / 100 / 0 | 0 / 98 / 2 | 0 / 97 / 3 | – | – | – | – |
| 0.5 | whitened DoM | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | – | – | – | – |
| 0.7 | L2 LR | 0 / 90 / 10 | 0 / 93 / 7 | 0 / 95 / 5 | 0 / 100 / 0 | 0 / 95 / 5 | 0 / 90 / 10 | 0 / 93 / 7 |
| 0.7 | DoM | 0 / 98 / 2 | 0 / 97 / 3 | 0 / 95 / 5 | 0 / 98 / 2 | 0 / 97 / 3 | 0 / 95 / 5 | 0 / 93 / 7 |
| 0.7 | whitened DoM | 2 / 82 / 17 | 2 / 90 / 8 | 2 / 93 / 5 | 0 / 100 / 0 | 0 / 93 / 7 | 2 / 87 / 12 | 2 / 90 / 8 |
| 0.8 | L2 LR | 27 / 35 / 38 | 23 / 48 / 28 | 20 / 55 / 25 | 0 / 100 / 0 | 15 / 53 / 32 | 20 / 35 / 45 | 18 / 35 / 47 |
| 0.8 | DoM | 0 / 97 / 3 | 0 / 97 / 3 | 0 / 95 / 5 | 0 / 98 / 2 | 0 / 97 / 3 | 0 / 95 / 5 | 0 / 93 / 7 |
| 0.8 | whitened DoM | 42 / 25 / 33 | 38 / 33 / 28 | 38 / 35 / 27 | 0 / 100 / 0 | 22 / 45 / 33 | 40 / 18 / 42 | 43 / 12 / 45 |
| 0.9 | L2 LR | 97 / 0 / 3 | 97 / 0 / 3 | 97 / 0 / 3 | 0 / 100 / 0 | 100 / 0 / 0 | 98 / 0 / 2 | 100 / 0 / 0 |
| 0.9 | DoM | 0 / 95 / 5 | 0 / 97 / 3 | 0 / 95 / 5 | 0 / 98 / 2 | 0 / 95 / 5 | 0 / 93 / 7 | 0 / 92 / 8 |
| 0.9 | whitened DoM | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 0 / 100 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |

How often a fitting family picks the layer that holds the signal, in %:

| True AUC | Probe | At 24 only: 3 layers | 4 layers | At 30 only: 4 layers |
|---|---|---|---|---|
| 0.7 | L2 LR | 61 | 50 | 42 |
| 0.7 | DoM | 36 | 24 | 30 |
| 0.7 | whitened DoM | 60 | 49 | 47 |
| 0.8 | L2 LR | 88 | 83 | 81 |
| 0.8 | DoM | 42 | 30 | 31 |
| 0.8 | whitened DoM | 92 | 89 | 80 |
| 0.9 | L2 LR | 100 | 100 | 100 |
| 0.9 | DoM | 51 | 40 | 39 |
| 0.9 | whitened DoM | 100 | 100 | 100 |

### Assumed counts, K = 60

**Even noise**, 24 studies

| True AUC | Probe | Layer known | At 24 only: 3 layers | 4 layers | At 30 only: 3 layers | 4 layers | At all four: 3 layers | 4 layers |
|---|---|---|---|---|---|---|---|---|
| 0.5 | L2 LR | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | – | – | – | – |
| 0.5 | DoM | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | – | – | – | – |
| 0.5 | whitened DoM | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | – | – | – | – |
| 0.7 | L2 LR | 0 / 96 / 4 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 96 / 4 | 0 / 100 / 0 | 0 / 96 / 4 |
| 0.7 | DoM | 0 / 96 / 4 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 92 / 8 | 0 / 92 / 8 | 0 / 92 / 8 |
| 0.7 | whitened DoM | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 96 / 4 | 0 / 100 / 0 | 0 / 96 / 4 |
| 0.9 | L2 LR | 58 / 4 / 38 | 42 / 8 / 50 | 38 / 12 / 50 | 0 / 100 / 0 | 54 / 17 / 29 | 67 / 0 / 33 | 71 / 0 / 29 |
| 0.9 | DoM | 75 / 4 / 21 | 67 / 8 / 25 | 58 / 8 / 33 | 0 / 100 / 0 | 79 / 17 / 4 | 88 / 0 / 12 | 96 / 0 / 4 |
| 0.9 | whitened DoM | 71 / 4 / 25 | 58 / 8 / 33 | 54 / 8 / 38 | 0 / 100 / 0 | 75 / 17 / 8 | 88 / 0 / 12 | 88 / 0 / 12 |

How often a fitting family picks the layer that holds the signal, in %:

| True AUC | Probe | At 24 only: 3 layers | 4 layers | At 30 only: 4 layers |
|---|---|---|---|---|
| 0.7 | L2 LR | 46 | 31 | 44 |
| 0.7 | DoM | 44 | 31 | 56 |
| 0.7 | whitened DoM | 50 | 35 | 46 |
| 0.9 | L2 LR | 90 | 88 | 90 |
| 0.9 | DoM | 94 | 90 | 90 |
| 0.9 | whitened DoM | 92 | 90 | 90 |

**Uneven noise**, 24 studies

| True AUC | Probe | Layer known | At 24 only: 3 layers | 4 layers | At 30 only: 3 layers | 4 layers | At all four: 3 layers | 4 layers |
|---|---|---|---|---|---|---|---|---|
| 0.5 | L2 LR | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | – | – | – | – |
| 0.5 | DoM | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | – | – | – | – |
| 0.5 | whitened DoM | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 96 / 4 | – | – | – | – |
| 0.7 | L2 LR | 0 / 75 / 25 | 0 / 92 / 8 | 0 / 96 / 4 | 0 / 100 / 0 | 0 / 92 / 8 | 0 / 88 / 12 | 0 / 88 / 12 |
| 0.7 | DoM | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 |
| 0.7 | whitened DoM | 0 / 75 / 25 | 0 / 79 / 21 | 0 / 92 / 8 | 0 / 100 / 0 | 0 / 88 / 12 | 0 / 83 / 17 | 0 / 88 / 12 |
| 0.9 | L2 LR | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 0 / 100 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |
| 0.9 | DoM | 0 / 96 / 4 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 96 / 4 | 0 / 100 / 0 | 0 / 100 / 0 |
| 0.9 | whitened DoM | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 0 / 100 / 0 | 92 / 0 / 8 | 100 / 0 / 0 | 100 / 0 / 0 |

How often a fitting family picks the layer that holds the signal, in %:

| True AUC | Probe | At 24 only: 3 layers | 4 layers | At 30 only: 4 layers |
|---|---|---|---|---|
| 0.7 | L2 LR | 54 | 42 | 50 |
| 0.7 | DoM | 23 | 19 | 29 |
| 0.7 | whitened DoM | 58 | 40 | 62 |
| 0.9 | L2 LR | 100 | 100 | 100 |
| 0.9 | DoM | 31 | 21 | 33 |
| 0.9 | whitened DoM | 100 | 100 | 96 |

### The planted-signal control, assumed counts, K = 20

| Noise | Planted | Where | Probe | 1 layer | 3 layers | 4 layers | Studies with a rate of 0.80 or more, 4 layers | cos, 4 layers |
|---|---|---|---|---|---|---|---|---|
| even | 0.7 | all layers | L2 LR | 0.03 | 0.01 | 0.01 | 0% | 0.06 |
| even | 0.7 | all layers | DoM | 0.03 | 0.02 | 0.01 | 0% | 0.07 |
| even | 0.7 | all layers | whitened DoM | 0.03 | 0.02 | 0.01 | 0% | 0.07 |
| even | 0.7 | all layers | PCA + LR | 0.01 | 0.00 | 0.00 | 0% | 0.03 |
| even | 0.7 | one layer | L2 LR | 0.03 | 0.01 | 0.01 | 0% | 0.03 |
| even | 0.7 | one layer | DoM | 0.03 | 0.01 | 0.01 | 0% | 0.03 |
| even | 0.7 | one layer | whitened DoM | 0.03 | 0.01 | 0.01 | 0% | 0.03 |
| even | 0.7 | one layer | PCA + LR | 0.01 | 0.00 | 0.00 | 0% | 0.02 |
| even | 0.9 | all layers | L2 LR | 0.25 | 0.24 | 0.23 | 0% | 0.15 |
| even | 0.9 | all layers | DoM | 0.35 | 0.31 | 0.32 | 0% | 0.16 |
| even | 0.9 | all layers | whitened DoM | 0.31 | 0.29 | 0.28 | 0% | 0.16 |
| even | 0.9 | all layers | PCA + LR | 0.08 | 0.07 | 0.07 | 0% | 0.09 |
| even | 0.9 | one layer | L2 LR | 0.25 | 0.12 | 0.12 | 0% | 0.09 |
| even | 0.9 | one layer | DoM | 0.35 | 0.17 | 0.14 | 0% | 0.10 |
| even | 0.9 | one layer | whitened DoM | 0.31 | 0.16 | 0.13 | 0% | 0.10 |
| even | 0.9 | one layer | PCA + LR | 0.08 | 0.04 | 0.02 | 0% | 0.05 |
| uneven | 0.7 | all layers | L2 LR | 0.04 | 0.02 | 0.02 | 0% | 0.08 |
| uneven | 0.7 | all layers | DoM | 0.01 | 0.01 | 0.01 | 0% | 0.06 |
| uneven | 0.7 | all layers | whitened DoM | 0.05 | 0.03 | 0.02 | 0% | 0.09 |
| uneven | 0.7 | all layers | PCA + LR | 0.01 | 0.01 | 0.01 | 0% | 0.02 |
| uneven | 0.7 | one layer | L2 LR | 0.04 | 0.01 | 0.01 | 0% | 0.03 |
| uneven | 0.7 | one layer | DoM | 0.01 | 0.01 | 0.01 | 0% | 0.03 |
| uneven | 0.7 | one layer | whitened DoM | 0.05 | 0.01 | 0.01 | 0% | 0.03 |
| uneven | 0.7 | one layer | PCA + LR | 0.01 | 0.01 | 0.00 | 0% | 0.01 |
| uneven | 0.9 | all layers | L2 LR | 0.32 | 0.22 | 0.25 | 0% | 0.21 |
| uneven | 0.9 | all layers | DoM | 0.02 | 0.02 | 0.01 | 0% | 0.15 |
| uneven | 0.9 | all layers | whitened DoM | 0.36 | 0.34 | 0.35 | 0% | 0.23 |
| uneven | 0.9 | all layers | PCA + LR | 0.03 | 0.01 | 0.01 | 0% | 0.06 |
| uneven | 0.9 | one layer | L2 LR | 0.32 | 0.12 | 0.12 | 0% | 0.12 |
| uneven | 0.9 | one layer | DoM | 0.02 | 0.01 | 0.01 | 0% | 0.05 |
| uneven | 0.9 | one layer | whitened DoM | 0.36 | 0.17 | 0.17 | 0% | 0.13 |
| uneven | 0.9 | one layer | PCA + LR | 0.03 | 0.01 | 0.00 | 0% | 0.03 |

Which probe §5.5 would pick (the highest detection rate, a tie goes to the earlier one in the list), in % of studies, 4 layers:

| Noise | Planted | Where | L2 LR | DoM | whitened DoM | PCA + LR | Tie at the top |
|---|---|---|---|---|---|---|---|
| even | 0.7 | all layers | 85 | 5 | 10 | 0 | 85 |
| even | 0.7 | one layer | 95 | 5 | 0 | 0 | 95 |
| even | 0.9 | all layers | 10 | 70 | 20 | 0 | 20 |
| even | 0.9 | one layer | 50 | 40 | 10 | 0 | 40 |
| uneven | 0.7 | all layers | 65 | 5 | 25 | 5 | 60 |
| uneven | 0.7 | one layer | 80 | 10 | 5 | 5 | 80 |
| uneven | 0.9 | all layers | 15 | 0 | 85 | 0 | 10 |
| uneven | 0.9 | one layer | 35 | 0 | 65 | 0 | 25 |
