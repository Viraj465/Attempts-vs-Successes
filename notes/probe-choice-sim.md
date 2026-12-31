**Assumption changed on 23 Dec 2026, not rerun** [You]: these simulations use 10 tasks (5 per family). The study now has 25 evidence tasks per family, with 2 t6 states per task in the full run and at most 4. More tasks with fewer states each means less clustering than simulated here, so the coverage loss from task differences should be smaller. That is a reasoned expectation, not a result.

Settings: Jia-like mixing, **20 usable mixed states per family** (chosen as mixed from their first 20 branches, labels only), branches K = 20, 40, 60 per state for the probe tests, features in 4096 dimensions centred within state, cross-fitted A → B and B → A. Probes from the fixed list, each tuned by leave-one-task-out inside the fitting family: L2 LR (C ∈ {0.01, 1}), DoM, whitened DoM (shrinkage γ ∈ {0.9, 0.5, 0.1, 0.01} toward a scaled identity), PCA + LR (10, 30 or 100 components). 2000 stratified state-bootstrap replicates. **Example threshold 0.60.** 100 studies per row; in 30 of them, the planted-signal control with 10 random directions at within-state AUC 0.70 (labels permuted within state; detection = YES). Seed 20261222. Run time 7393 s.

## 1. The real signal: YES / NO / CAN'T TELL by probe and K

Held-out AUC = mean pooled cross-fit within-state AUC; cos = |cosine| of the fitted direction with the true one.

| Spectrum | True AUC | K | Probe | Held-out AUC | cos | YES | NO | CAN'T TELL |
|---|---|---|---|---|---|---|---|---|
| isotropic | 0.50 | 20 | L2 LR | 0.502 | 0.012 | 0.03 | 0.74 | 0.23 |
| isotropic | 0.50 | 20 | DoM | 0.500 | 0.011 | 0.02 | 0.71 | 0.27 |
| isotropic | 0.50 | 20 | whitened DoM | 0.500 | 0.012 | 0.02 | 0.71 | 0.27 |
| isotropic | 0.50 | 20 | PCA + LR | 0.498 | 0.012 | 0.00 | 0.82 | 0.18 |
| isotropic | 0.50 | 40 | L2 LR | 0.499 | 0.012 | 0.00 | 0.92 | 0.08 |
| isotropic | 0.50 | 40 | DoM | 0.497 | 0.011 | 0.00 | 0.90 | 0.10 |
| isotropic | 0.50 | 40 | whitened DoM | 0.499 | 0.012 | 0.00 | 0.90 | 0.10 |
| isotropic | 0.50 | 40 | PCA + LR | 0.498 | 0.012 | 0.00 | 0.99 | 0.01 |
| isotropic | 0.50 | 60 | L2 LR | 0.500 | 0.011 | 0.00 | 0.97 | 0.03 |
| isotropic | 0.50 | 60 | DoM | 0.497 | 0.012 | 0.00 | 0.97 | 0.03 |
| isotropic | 0.50 | 60 | whitened DoM | 0.499 | 0.011 | 0.00 | 0.95 | 0.05 |
| isotropic | 0.50 | 60 | PCA + LR | 0.496 | 0.013 | 0.00 | 1.00 | 0.00 |
| isotropic | 0.70 | 20 | L2 LR | 0.504 | 0.057 | 0.01 | 0.76 | 0.23 |
| isotropic | 0.70 | 20 | DoM | 0.500 | 0.065 | 0.01 | 0.75 | 0.24 |
| isotropic | 0.70 | 20 | whitened DoM | 0.502 | 0.063 | 0.01 | 0.76 | 0.23 |
| isotropic | 0.70 | 20 | PCA + LR | 0.495 | 0.028 | 0.01 | 0.81 | 0.18 |
| isotropic | 0.70 | 40 | L2 LR | 0.508 | 0.075 | 0.00 | 0.87 | 0.13 |
| isotropic | 0.70 | 40 | DoM | 0.510 | 0.089 | 0.01 | 0.85 | 0.14 |
| isotropic | 0.70 | 40 | whitened DoM | 0.508 | 0.085 | 0.00 | 0.88 | 0.12 |
| isotropic | 0.70 | 40 | PCA + LR | 0.505 | 0.031 | 0.00 | 0.95 | 0.05 |
| isotropic | 0.70 | 60 | L2 LR | 0.515 | 0.086 | 0.00 | 0.95 | 0.05 |
| isotropic | 0.70 | 60 | DoM | 0.518 | 0.108 | 0.00 | 0.87 | 0.13 |
| isotropic | 0.70 | 60 | whitened DoM | 0.517 | 0.101 | 0.00 | 0.90 | 0.10 |
| isotropic | 0.70 | 60 | PCA + LR | 0.509 | 0.032 | 0.00 | 0.98 | 0.02 |
| isotropic | 0.90 | 20 | L2 LR | 0.583 | 0.146 | 0.31 | 0.16 | 0.53 |
| isotropic | 0.90 | 20 | DoM | 0.590 | 0.164 | 0.47 | 0.16 | 0.37 |
| isotropic | 0.90 | 20 | whitened DoM | 0.588 | 0.160 | 0.44 | 0.14 | 0.42 |
| isotropic | 0.90 | 20 | PCA + LR | 0.542 | 0.083 | 0.08 | 0.41 | 0.51 |
| isotropic | 0.90 | 40 | L2 LR | 0.594 | 0.188 | 0.39 | 0.10 | 0.51 |
| isotropic | 0.90 | 40 | DoM | 0.607 | 0.218 | 0.56 | 0.04 | 0.40 |
| isotropic | 0.90 | 40 | whitened DoM | 0.605 | 0.211 | 0.53 | 0.07 | 0.40 |
| isotropic | 0.90 | 40 | PCA + LR | 0.540 | 0.093 | 0.02 | 0.62 | 0.36 |
| isotropic | 0.90 | 60 | L2 LR | 0.605 | 0.217 | 0.53 | 0.04 | 0.43 |
| isotropic | 0.90 | 60 | DoM | 0.624 | 0.258 | 0.81 | 0.02 | 0.17 |
| isotropic | 0.90 | 60 | whitened DoM | 0.619 | 0.250 | 0.76 | 0.01 | 0.23 |
| isotropic | 0.90 | 60 | PCA + LR | 0.550 | 0.104 | 0.00 | 0.65 | 0.35 |
| isotropic | 0.99 | 20 | L2 LR | 0.730 | 0.262 | 1.00 | 0.00 | 0.00 |
| isotropic | 0.99 | 20 | DoM | 0.752 | 0.290 | 1.00 | 0.00 | 0.00 |
| isotropic | 0.99 | 20 | whitened DoM | 0.748 | 0.283 | 1.00 | 0.00 | 0.00 |
| isotropic | 0.99 | 20 | PCA + LR | 0.668 | 0.191 | 0.90 | 0.00 | 0.10 |
| isotropic | 0.99 | 40 | L2 LR | 0.775 | 0.328 | 1.00 | 0.00 | 0.00 |
| isotropic | 0.99 | 40 | DoM | 0.807 | 0.374 | 1.00 | 0.00 | 0.00 |
| isotropic | 0.99 | 40 | whitened DoM | 0.800 | 0.366 | 1.00 | 0.00 | 0.00 |
| isotropic | 0.99 | 40 | PCA + LR | 0.699 | 0.223 | 0.99 | 0.00 | 0.01 |
| isotropic | 0.99 | 60 | L2 LR | 0.804 | 0.370 | 1.00 | 0.00 | 0.00 |
| isotropic | 0.99 | 60 | DoM | 0.843 | 0.435 | 1.00 | 0.00 | 0.00 |
| isotropic | 0.99 | 60 | whitened DoM | 0.840 | 0.429 | 1.00 | 0.00 | 0.00 |
| isotropic | 0.99 | 60 | PCA + LR | 0.721 | 0.251 | 1.00 | 0.00 | 0.00 |
| power | 0.50 | 20 | L2 LR | 0.507 | 0.013 | 0.00 | 0.73 | 0.27 |
| power | 0.50 | 20 | DoM | 0.512 | 0.012 | 0.01 | 0.60 | 0.39 |
| power | 0.50 | 20 | whitened DoM | 0.508 | 0.012 | 0.00 | 0.73 | 0.27 |
| power | 0.50 | 20 | PCA + LR | 0.508 | 0.013 | 0.02 | 0.74 | 0.24 |
| power | 0.50 | 40 | L2 LR | 0.501 | 0.012 | 0.00 | 0.95 | 0.05 |
| power | 0.50 | 40 | DoM | 0.505 | 0.012 | 0.00 | 0.88 | 0.12 |
| power | 0.50 | 40 | whitened DoM | 0.502 | 0.011 | 0.00 | 0.96 | 0.04 |
| power | 0.50 | 40 | PCA + LR | 0.501 | 0.012 | 0.00 | 0.91 | 0.09 |
| power | 0.50 | 60 | L2 LR | 0.503 | 0.012 | 0.00 | 0.99 | 0.01 |
| power | 0.50 | 60 | DoM | 0.502 | 0.012 | 0.00 | 0.97 | 0.03 |
| power | 0.50 | 60 | whitened DoM | 0.501 | 0.012 | 0.00 | 1.00 | 0.00 |
| power | 0.50 | 60 | PCA + LR | 0.501 | 0.012 | 0.00 | 0.98 | 0.02 |
| power | 0.70 | 20 | L2 LR | 0.519 | 0.086 | 0.04 | 0.64 | 0.32 |
| power | 0.70 | 20 | DoM | 0.495 | 0.068 | 0.03 | 0.78 | 0.19 |
| power | 0.70 | 20 | whitened DoM | 0.519 | 0.092 | 0.04 | 0.63 | 0.33 |
| power | 0.70 | 20 | PCA + LR | 0.500 | 0.024 | 0.02 | 0.78 | 0.20 |
| power | 0.70 | 40 | L2 LR | 0.524 | 0.121 | 0.00 | 0.78 | 0.22 |
| power | 0.70 | 40 | DoM | 0.500 | 0.090 | 0.00 | 0.92 | 0.08 |
| power | 0.70 | 40 | whitened DoM | 0.523 | 0.129 | 0.01 | 0.82 | 0.17 |
| power | 0.70 | 40 | PCA + LR | 0.502 | 0.021 | 0.00 | 0.97 | 0.03 |
| power | 0.70 | 60 | L2 LR | 0.536 | 0.151 | 0.01 | 0.77 | 0.22 |
| power | 0.70 | 60 | DoM | 0.506 | 0.109 | 0.00 | 0.98 | 0.02 |
| power | 0.70 | 60 | whitened DoM | 0.535 | 0.159 | 0.01 | 0.77 | 0.22 |
| power | 0.70 | 60 | PCA + LR | 0.505 | 0.020 | 0.00 | 0.99 | 0.01 |
| power | 0.90 | 20 | L2 LR | 0.572 | 0.210 | 0.26 | 0.20 | 0.54 |
| power | 0.90 | 20 | DoM | 0.505 | 0.166 | 0.00 | 0.70 | 0.30 |
| power | 0.90 | 20 | whitened DoM | 0.580 | 0.226 | 0.29 | 0.18 | 0.53 |
| power | 0.90 | 20 | PCA + LR | 0.503 | 0.058 | 0.01 | 0.78 | 0.21 |
| power | 0.90 | 40 | L2 LR | 0.645 | 0.289 | 0.86 | 0.00 | 0.14 |
| power | 0.90 | 40 | DoM | 0.520 | 0.219 | 0.00 | 0.82 | 0.18 |
| power | 0.90 | 40 | whitened DoM | 0.664 | 0.306 | 0.97 | 0.00 | 0.03 |
| power | 0.90 | 40 | PCA + LR | 0.508 | 0.044 | 0.00 | 0.94 | 0.06 |
| power | 0.90 | 60 | L2 LR | 0.703 | 0.360 | 1.00 | 0.00 | 0.00 |
| power | 0.90 | 60 | DoM | 0.523 | 0.261 | 0.00 | 0.89 | 0.11 |
| power | 0.90 | 60 | whitened DoM | 0.726 | 0.358 | 1.00 | 0.00 | 0.00 |
| power | 0.90 | 60 | PCA + LR | 0.509 | 0.045 | 0.00 | 0.93 | 0.07 |
| power | 0.99 | 20 | L2 LR | 0.724 | 0.360 | 0.99 | 0.00 | 0.01 |
| power | 0.99 | 20 | DoM | 0.540 | 0.293 | 0.10 | 0.43 | 0.47 |
| power | 0.99 | 20 | whitened DoM | 0.764 | 0.385 | 1.00 | 0.00 | 0.00 |
| power | 0.99 | 20 | PCA + LR | 0.552 | 0.144 | 0.14 | 0.37 | 0.49 |
| power | 0.99 | 40 | L2 LR | 0.864 | 0.487 | 1.00 | 0.00 | 0.00 |
| power | 0.99 | 40 | DoM | 0.547 | 0.378 | 0.04 | 0.51 | 0.45 |
| power | 0.99 | 40 | whitened DoM | 0.898 | 0.492 | 1.00 | 0.00 | 0.00 |
| power | 0.99 | 40 | PCA + LR | 0.538 | 0.113 | 0.06 | 0.61 | 0.33 |
| power | 0.99 | 60 | L2 LR | 0.935 | 0.564 | 1.00 | 0.00 | 0.00 |
| power | 0.99 | 60 | DoM | 0.562 | 0.441 | 0.10 | 0.46 | 0.44 |
| power | 0.99 | 60 | whitened DoM | 0.954 | 0.546 | 1.00 | 0.00 | 0.00 |
| power | 0.99 | 60 | PCA + LR | 0.535 | 0.107 | 0.02 | 0.80 | 0.18 |

## 2. Planted-signal control: how often a planted 0.70 direction is detected

Detection rate = share of the plantings that give YES; one rate per study, averaged over the planted studies of every true-AUC row (the planted direction is independent of the real one). cos = |cosine| of the refitted direction with the planted one (what an intervention would use). Share ≥ r = share of studies whose rate reaches r (examples; the required rate is blank).

| Spectrum | K | Probe | Mean detection rate | Share ≥ 0.5 | Share ≥ 0.8 | Planted cos |
|---|---|---|---|---|---|---|
| isotropic | 20 | L2 LR | 0.03 | 0.00 | 0.00 | 0.058 |
| isotropic | 20 | DoM | 0.04 | 0.00 | 0.00 | 0.066 |
| isotropic | 20 | whitened DoM | 0.03 | 0.00 | 0.00 | 0.065 |
| isotropic | 20 | PCA + LR | 0.01 | 0.00 | 0.00 | 0.029 |
| isotropic | 40 | L2 LR | 0.00 | 0.00 | 0.00 | 0.075 |
| isotropic | 40 | DoM | 0.01 | 0.00 | 0.00 | 0.090 |
| isotropic | 40 | whitened DoM | 0.01 | 0.00 | 0.00 | 0.086 |
| isotropic | 40 | PCA + LR | 0.00 | 0.00 | 0.00 | 0.031 |
| isotropic | 60 | L2 LR | 0.00 | 0.00 | 0.00 | 0.086 |
| isotropic | 60 | DoM | 0.01 | 0.00 | 0.00 | 0.108 |
| isotropic | 60 | whitened DoM | 0.01 | 0.00 | 0.00 | 0.101 |
| isotropic | 60 | PCA + LR | 0.00 | 0.00 | 0.00 | 0.034 |
| power | 20 | L2 LR | 0.02 | 0.00 | 0.00 | 0.086 |
| power | 20 | DoM | 0.01 | 0.00 | 0.00 | 0.067 |
| power | 20 | whitened DoM | 0.03 | 0.00 | 0.00 | 0.093 |
| power | 20 | PCA + LR | 0.02 | 0.00 | 0.00 | 0.022 |
| power | 40 | L2 LR | 0.01 | 0.00 | 0.00 | 0.123 |
| power | 40 | DoM | 0.00 | 0.00 | 0.00 | 0.092 |
| power | 40 | whitened DoM | 0.01 | 0.00 | 0.00 | 0.132 |
| power | 40 | PCA + LR | 0.00 | 0.00 | 0.00 | 0.019 |
| power | 60 | L2 LR | 0.01 | 0.00 | 0.00 | 0.152 |
| power | 60 | DoM | 0.00 | 0.00 | 0.00 | 0.111 |
| power | 60 | whitened DoM | 0.02 | 0.00 | 0.00 | 0.162 |
| power | 60 | PCA + LR | 0.00 | 0.00 | 0.00 | 0.019 |

## 3. With the planted-signal rule: a NO stands only if the study's detection rate reaches the required rate

Same studies (the 30 planted ones per row), each probe's own detection rate. Required rate 0.5 or 0.8: examples only. Cells: YES / NO / CAN'T TELL.

| Spectrum | True AUC | K | Probe | Without the rule | Required 0.5 | Required 0.8 |
|---|---|---|---|---|---|---|
| isotropic | 0.50 | 20 | L2 LR | 0.07 / 0.70 / 0.23 | 0.07 / 0.00 / 0.93 | 0.07 / 0.00 / 0.93 |
| isotropic | 0.50 | 20 | DoM | 0.03 / 0.70 / 0.27 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| isotropic | 0.50 | 20 | whitened DoM | 0.03 / 0.70 / 0.27 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| isotropic | 0.50 | 20 | PCA + LR | 0.00 / 0.80 / 0.20 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.50 | 40 | L2 LR | 0.00 / 0.93 / 0.07 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.50 | 40 | DoM | 0.00 / 0.97 / 0.03 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.50 | 40 | whitened DoM | 0.00 / 0.93 / 0.07 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.50 | 40 | PCA + LR | 0.00 / 1.00 / 0.00 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.50 | 60 | L2 LR | 0.00 / 0.97 / 0.03 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.50 | 60 | DoM | 0.00 / 1.00 / 0.00 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.50 | 60 | whitened DoM | 0.00 / 0.93 / 0.07 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.50 | 60 | PCA + LR | 0.00 / 1.00 / 0.00 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.70 | 20 | L2 LR | 0.03 / 0.87 / 0.10 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| isotropic | 0.70 | 20 | DoM | 0.03 / 0.80 / 0.17 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| isotropic | 0.70 | 20 | whitened DoM | 0.03 / 0.83 / 0.13 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| isotropic | 0.70 | 20 | PCA + LR | 0.00 / 0.90 / 0.10 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.70 | 40 | L2 LR | 0.00 / 0.93 / 0.07 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.70 | 40 | DoM | 0.00 / 0.80 / 0.20 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.70 | 40 | whitened DoM | 0.00 / 0.87 / 0.13 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.70 | 40 | PCA + LR | 0.00 / 0.90 / 0.10 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.70 | 60 | L2 LR | 0.00 / 0.93 / 0.07 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.70 | 60 | DoM | 0.00 / 0.83 / 0.17 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.70 | 60 | whitened DoM | 0.00 / 0.93 / 0.07 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.70 | 60 | PCA + LR | 0.00 / 0.93 / 0.07 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.90 | 20 | L2 LR | 0.37 / 0.17 / 0.47 | 0.37 / 0.00 / 0.63 | 0.37 / 0.00 / 0.63 |
| isotropic | 0.90 | 20 | DoM | 0.43 / 0.10 / 0.47 | 0.43 / 0.00 / 0.57 | 0.43 / 0.00 / 0.57 |
| isotropic | 0.90 | 20 | whitened DoM | 0.47 / 0.10 / 0.43 | 0.47 / 0.00 / 0.53 | 0.47 / 0.00 / 0.53 |
| isotropic | 0.90 | 20 | PCA + LR | 0.03 / 0.43 / 0.53 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| isotropic | 0.90 | 40 | L2 LR | 0.40 / 0.20 / 0.40 | 0.40 / 0.00 / 0.60 | 0.40 / 0.00 / 0.60 |
| isotropic | 0.90 | 40 | DoM | 0.47 / 0.10 / 0.43 | 0.47 / 0.00 / 0.53 | 0.47 / 0.00 / 0.53 |
| isotropic | 0.90 | 40 | whitened DoM | 0.43 / 0.13 / 0.43 | 0.43 / 0.00 / 0.57 | 0.43 / 0.00 / 0.57 |
| isotropic | 0.90 | 40 | PCA + LR | 0.03 / 0.60 / 0.37 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| isotropic | 0.90 | 60 | L2 LR | 0.53 / 0.03 / 0.43 | 0.53 / 0.00 / 0.47 | 0.53 / 0.00 / 0.47 |
| isotropic | 0.90 | 60 | DoM | 0.83 / 0.03 / 0.13 | 0.83 / 0.00 / 0.17 | 0.83 / 0.00 / 0.17 |
| isotropic | 0.90 | 60 | whitened DoM | 0.80 / 0.03 / 0.17 | 0.80 / 0.00 / 0.20 | 0.80 / 0.00 / 0.20 |
| isotropic | 0.90 | 60 | PCA + LR | 0.00 / 0.77 / 0.23 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| isotropic | 0.99 | 20 | L2 LR | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| isotropic | 0.99 | 20 | DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| isotropic | 0.99 | 20 | whitened DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| isotropic | 0.99 | 20 | PCA + LR | 0.87 / 0.00 / 0.13 | 0.87 / 0.00 / 0.13 | 0.87 / 0.00 / 0.13 |
| isotropic | 0.99 | 40 | L2 LR | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| isotropic | 0.99 | 40 | DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| isotropic | 0.99 | 40 | whitened DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| isotropic | 0.99 | 40 | PCA + LR | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| isotropic | 0.99 | 60 | L2 LR | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| isotropic | 0.99 | 60 | DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| isotropic | 0.99 | 60 | whitened DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| isotropic | 0.99 | 60 | PCA + LR | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| power | 0.50 | 20 | L2 LR | 0.00 / 0.77 / 0.23 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 20 | DoM | 0.00 / 0.53 / 0.47 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 20 | whitened DoM | 0.00 / 0.87 / 0.13 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 20 | PCA + LR | 0.00 / 0.87 / 0.13 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 40 | L2 LR | 0.00 / 0.97 / 0.03 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 40 | DoM | 0.00 / 0.93 / 0.07 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 40 | whitened DoM | 0.00 / 1.00 / 0.00 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 40 | PCA + LR | 0.00 / 0.93 / 0.07 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 60 | L2 LR | 0.00 / 0.97 / 0.03 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 60 | DoM | 0.00 / 0.97 / 0.03 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 60 | whitened DoM | 0.00 / 1.00 / 0.00 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.50 | 60 | PCA + LR | 0.00 / 1.00 / 0.00 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.70 | 20 | L2 LR | 0.07 / 0.50 / 0.43 | 0.07 / 0.00 / 0.93 | 0.07 / 0.00 / 0.93 |
| power | 0.70 | 20 | DoM | 0.03 / 0.77 / 0.20 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| power | 0.70 | 20 | whitened DoM | 0.07 / 0.47 / 0.47 | 0.07 / 0.00 / 0.93 | 0.07 / 0.00 / 0.93 |
| power | 0.70 | 20 | PCA + LR | 0.03 / 0.73 / 0.23 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| power | 0.70 | 40 | L2 LR | 0.00 / 0.70 / 0.30 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.70 | 40 | DoM | 0.00 / 0.87 / 0.13 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.70 | 40 | whitened DoM | 0.03 / 0.77 / 0.20 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| power | 0.70 | 40 | PCA + LR | 0.00 / 0.93 / 0.07 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.70 | 60 | L2 LR | 0.00 / 0.87 / 0.13 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.70 | 60 | DoM | 0.00 / 0.97 / 0.03 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.70 | 60 | whitened DoM | 0.00 / 0.80 / 0.20 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.70 | 60 | PCA + LR | 0.00 / 1.00 / 0.00 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.90 | 20 | L2 LR | 0.20 / 0.23 / 0.57 | 0.20 / 0.00 / 0.80 | 0.20 / 0.00 / 0.80 |
| power | 0.90 | 20 | DoM | 0.00 / 0.70 / 0.30 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.90 | 20 | whitened DoM | 0.37 / 0.17 / 0.47 | 0.37 / 0.00 / 0.63 | 0.37 / 0.00 / 0.63 |
| power | 0.90 | 20 | PCA + LR | 0.00 / 0.83 / 0.17 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.90 | 40 | L2 LR | 0.87 / 0.00 / 0.13 | 0.87 / 0.00 / 0.13 | 0.87 / 0.00 / 0.13 |
| power | 0.90 | 40 | DoM | 0.00 / 0.77 / 0.23 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.90 | 40 | whitened DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| power | 0.90 | 40 | PCA + LR | 0.00 / 0.97 / 0.03 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.90 | 60 | L2 LR | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| power | 0.90 | 60 | DoM | 0.00 / 0.87 / 0.13 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.90 | 60 | whitened DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| power | 0.90 | 60 | PCA + LR | 0.00 / 0.87 / 0.13 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |
| power | 0.99 | 20 | L2 LR | 0.97 / 0.00 / 0.03 | 0.97 / 0.00 / 0.03 | 0.97 / 0.00 / 0.03 |
| power | 0.99 | 20 | DoM | 0.17 / 0.50 / 0.33 | 0.17 / 0.00 / 0.83 | 0.17 / 0.00 / 0.83 |
| power | 0.99 | 20 | whitened DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| power | 0.99 | 20 | PCA + LR | 0.13 / 0.33 / 0.53 | 0.13 / 0.00 / 0.87 | 0.13 / 0.00 / 0.87 |
| power | 0.99 | 40 | L2 LR | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| power | 0.99 | 40 | DoM | 0.07 / 0.50 / 0.43 | 0.07 / 0.00 / 0.93 | 0.07 / 0.00 / 0.93 |
| power | 0.99 | 40 | whitened DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| power | 0.99 | 40 | PCA + LR | 0.03 / 0.70 / 0.27 | 0.03 / 0.00 / 0.97 | 0.03 / 0.00 / 0.97 |
| power | 0.99 | 60 | L2 LR | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| power | 0.99 | 60 | DoM | 0.07 / 0.50 / 0.43 | 0.07 / 0.00 / 0.93 | 0.07 / 0.00 / 0.93 |
| power | 0.99 | 60 | whitened DoM | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| power | 0.99 | 60 | PCA + LR | 0.00 / 0.87 / 0.13 | 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 1.00 |

## 4. Added units for deeper branching (not adopted)

Extra branches on the usable mixed states only (20 per family × 2 families = 40 per source), generation 0.010 units per branch (own source 0.0125) plus capture 0.005 per branch (`plan/m3-method-repro.md` §8.2 assumptions). For probe tests only, never for V.

| K | t6 | Operator | Own | Total, 3 sources | + bridge source |
|---|---|---|---|---|---|
| 20 | 0 | 0 | 0 | 0 | 0 |
| 40 | 12 | 12 | 14 | 38 | 50 |
| 60 | 24 | 24 | 28 | 76 | 100 |

States drawn per family to reach 20 mixed (mean): 87.
