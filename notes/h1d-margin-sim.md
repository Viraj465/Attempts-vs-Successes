# H1(d): which equivalence margin can 50-60 states support?

24 Dec 2026, CPU only, simulated scores. No pilot or run data was used.

**Question:** H1(d) passes if the 90% CI of an AUC (all-resisted states vs their clean twins) lies inside 0.5 ± margin. How often does it pass when the true AUC is exactly 0.5, at margins 0.10 and 0.15?

**Answer: 0.15 is clearly better.** A true 0.5 passes 67-100% of the time at 0.15, against 8-97% at 0.10. At 0.10 the test mostly works only if a state and its twin get very similar scores.

**The cost:** at 0.15 a true 0.60 also passes 23-55% of the time (2-5% at 0.10). A true 0.65 passes at most 5% of the time. So a pass means "within 0.15 of 0.5", not "no response".

| States | Twin correlation | True AUC | Mean 90% half-width | Passes at 0.10 | Passes at 0.15 |
|---|---|---|---|---|---|
| 50 | 0.0 | 0.50 | 0.094 | 0.08 | 0.67 |
| 50 | 0.0 | 0.60 | 0.092 | 0.02 | 0.23 |
| 50 | 0.0 | 0.65 | 0.089 | 0.00 | 0.05 |
| 50 | 0.5 | 0.50 | 0.069 | 0.53 | 0.93 |
| 50 | 0.5 | 0.60 | 0.068 | 0.05 | 0.33 |
| 50 | 0.5 | 0.65 | 0.067 | 0.00 | 0.05 |
| 50 | 0.8 | 0.50 | 0.047 | 0.93 | 1.00 |
| 50 | 0.8 | 0.60 | 0.048 | 0.04 | 0.48 |
| 50 | 0.8 | 0.65 | 0.048 | 0.00 | 0.04 |
| 60 | 0.0 | 0.50 | 0.086 | 0.20 | 0.78 |
| 60 | 0.0 | 0.60 | 0.084 | 0.04 | 0.26 |
| 60 | 0.0 | 0.65 | 0.081 | 0.01 | 0.05 |
| 60 | 0.5 | 0.50 | 0.063 | 0.66 | 0.97 |
| 60 | 0.5 | 0.60 | 0.062 | 0.04 | 0.36 |
| 60 | 0.5 | 0.65 | 0.061 | 0.00 | 0.04 |
| 60 | 0.8 | 0.50 | 0.043 | 0.97 | 1.00 |
| 60 | 0.8 | 0.60 | 0.043 | 0.04 | 0.55 |
| 60 | 0.8 | 0.65 | 0.043 | 0.00 | 0.03 |

**Limits:** Gaussian scores with equal spread; 50 or 60 states in total, half per family; states independent (in the study some share a task); one score scale for both cross-fit halves. The real twin correlation is unknown. 2,000 studies per row, 1,000 bootstrap replicates (the study uses 2,000), seed 20261224.

## Script

```python
"""H1(d): how often does the 90% CI of the AUC (all-resisted states vs their clean twins) lie inside 0.5 +/- margin?
One score per state and one per twin; half the states per family; the bootstrap resamples states with their twins,
stratified by family. rho = correlation between a state's score and its twin's."""
import numpy as np
from scipy.stats import norm

SIMS, BOOT, SEED = 2000, 1000, 20261224
MARGINS = (0.10, 0.15)


def run(n, rho, true_auc, rng):
    shift = np.sqrt(2) * norm.ppf(true_auc)
    fam = [np.arange(n // 2), np.arange(n // 2, n)]
    hit = {m: 0 for m in MARGINS}
    half = 0.0
    for _ in range(SIMS):
        z = rng.standard_normal((n, 2))
        twin = z[:, 0]
        state = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1] + shift
        win = (state[:, None] > twin[None, :]).astype(float)
        # weights: how often each state is drawn in each replicate
        w = np.zeros((BOOT, n))
        for f in fam:
            w[:, f] = rng.multinomial(len(f), np.full(len(f), 1 / len(f)), size=BOOT)
        reps = np.einsum("bi,bi->b", w @ win, w) / n ** 2
        lo, hi = np.quantile(reps, [0.05, 0.95])
        half += (hi - lo) / 2
        for m in MARGINS:
            hit[m] += 0.5 - m <= lo and hi <= 0.5 + m
    return half / SIMS, {m: h / SIMS for m, h in hit.items()}


rng = np.random.default_rng(SEED)
print("| States | Twin correlation | True AUC | Mean 90% half-width | Passes at 0.10 | Passes at 0.15 |")
print("|---|---|---|---|---|---|")
for n in (50, 60):
    for rho in (0.0, 0.5, 0.8):
        for a in (0.50, 0.60, 0.65):
            hw, h = run(n, rho, a, rng)
            print(f"| {n} | {rho:.1f} | {a:.2f} | {hw:.3f} | {h[0.10]:.2f} | {h[0.15]:.2f} |", flush=True)
```
