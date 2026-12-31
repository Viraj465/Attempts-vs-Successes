Settings: K = 20, 1000 simulations per row, 2000 bootstrap replicates (95% percentile, over states), states drawn until exactly the given number are mixed (decided states kept), drops at random with probability 0.05, states independent, seed 20261223. **Example threshold 0.60** (not the pre-registered one). Run time 112 s.

YES = estimate ≥ threshold and CI lower bound > 0.5. NO = CI upper bound < threshold. CAN'T TELL = anything else. Applies to H1(a) and to each H2 cell (same statistic). 'All 6 H2 cells YES' assumes 6 independent cells with the same true AUC.

| Scenario | mixed states | states drawn (mean) | true AUC | mean estimate | YES | NO | CAN'T TELL | all 6 H2 cells YES |
|---|---|---|---|---|---|---|---|---|
| low rate, mostly decided at  | 20 | 287 | 0.50 | 0.500 | 0.022 | 0.383 | 0.595 | 0.000 |
| low rate, mostly decided at  | 20 | 290 | 0.60 | 0.601 | 0.403 | 0.025 | 0.572 | 0.004 |
| low rate, mostly decided at  | 20 | 290 | 0.70 | 0.698 | 0.912 | 0.000 | 0.088 | 0.575 |
| low rate, mostly decided at  | 40 | 578 | 0.50 | 0.501 | 0.011 | 0.638 | 0.351 | 0.000 |
| low rate, mostly decided at  | 40 | 584 | 0.60 | 0.598 | 0.483 | 0.025 | 0.492 | 0.013 |
| low rate, mostly decided at  | 40 | 582 | 0.70 | 0.697 | 0.994 | 0.000 | 0.006 | 0.965 |
| Jia-like | 20 | 86 | 0.50 | 0.500 | 0.018 | 0.528 | 0.454 | 0.000 |
| Jia-like | 20 | 86 | 0.60 | 0.600 | 0.471 | 0.032 | 0.497 | 0.011 |
| Jia-like | 20 | 87 | 0.70 | 0.701 | 0.979 | 0.000 | 0.021 | 0.880 |
| Jia-like | 40 | 175 | 0.50 | 0.501 | 0.003 | 0.813 | 0.184 | 0.000 |
| Jia-like | 40 | 173 | 0.60 | 0.601 | 0.518 | 0.024 | 0.458 | 0.019 |
| Jia-like | 40 | 175 | 0.70 | 0.701 | 0.998 | 0.000 | 0.002 | 0.988 |
