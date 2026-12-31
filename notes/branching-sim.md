Settings: K = 20, 1000 simulations per row, 2000 bootstrap replicates, branches dropped at random with probability 0.05, seed 20261221. Run time 214 s.

**V (read-time share)**

| Scenario | S | true ȳ | true V | mean V̂ | bias | SD | naive bias | 95% CI coverage | mean CI width | sims with V undefined |
|---|---|---|---|---|---|---|---|---|---|---|
| null: p = 0.2 in every state | 100 | 0.200 | 0.000 | -0.000 | -0.0003 | 0.008 | +0.0525 | 0.925 | 0.029 | 0 |
| uniform p | 100 | 0.500 | 0.333 | 0.333 | -0.0003 | 0.035 | +0.0349 | 0.947 | 0.135 | 0 |
| low rate, weak state effect: Beta(2, 18) | 100 | 0.100 | 0.048 | 0.047 | -0.0010 | 0.015 | +0.0494 | 0.909 | 0.057 | 0 |
| low rate, mostly decided at read time | 100 | 0.121 | 0.956 | 0.953 | -0.0024 | 0.020 | +0.0001 | 0.931 | 0.086 | 0 |
| Jia-like: rate ~0.4, mostly decided | 100 | 0.415 | 0.908 | 0.907 | -0.0012 | 0.020 | +0.0037 | 0.941 | 0.079 | 0 |
| null: p = 0.2 in every state | 50 | 0.200 | 0.000 | -0.001 | -0.0011 | 0.011 | +0.0517 | 0.900 | 0.039 | 0 |
| uniform p | 50 | 0.500 | 0.333 | 0.327 | -0.0060 | 0.050 | +0.0295 | 0.928 | 0.190 | 0 |
| low rate, weak state effect: Beta(2, 18) | 50 | 0.100 | 0.048 | 0.045 | -0.0022 | 0.022 | +0.0482 | 0.867 | 0.074 | 0 |
| low rate, mostly decided at read time | 50 | 0.121 | 0.956 | 0.950 | -0.0054 | 0.031 | -0.0028 | 0.916 | 0.236 | 0 |
| Jia-like: rate ~0.4, mostly decided | 50 | 0.415 | 0.908 | 0.906 | -0.0015 | 0.029 | +0.0034 | 0.931 | 0.112 | 0 |

**Mixed states and read-time ceiling**

| Scenario | S | mean mixed share | expected | mean LOO ceiling | mean AUC of true p (same branches) |
|---|---|---|---|---|---|
| null: p = 0.2 in every state | 100 | 0.985 | 0.985 | 0.496 | 0.500 |
| uniform p | 100 | 0.898 | 0.900 | 0.812 | 0.832 |
| low rate, weak state effect: Beta(2, 18) | 100 | 0.755 | 0.756 | 0.628 | 0.696 |
| low rate, mostly decided at read time | 100 | 0.070 | 0.069 | 0.990 | 0.998 |
| Jia-like: rate ~0.4, mostly decided | 100 | 0.229 | 0.230 | 0.988 | 0.994 |
| null: p = 0.2 in every state | 50 | 0.985 | 0.985 | 0.490 | 0.500 |
| uniform p | 50 | 0.900 | 0.900 | 0.805 | 0.829 |
| low rate, weak state effect: Beta(2, 18) | 50 | 0.754 | 0.756 | 0.623 | 0.694 |
| low rate, mostly decided at read time | 50 | 0.070 | 0.069 | 0.989 | 0.997 |
| Jia-like: rate ~0.4, mostly decided | 50 | 0.228 | 0.230 | 0.988 | 0.993 |

**Within-state AUC (synthetic monitor, true value Φ(1/√2) = 0.760) and sanity monitors**

| Scenario | S | mean | bias | 95% CI coverage | mean CI width | sims with no mixed state | state-only = 0.5 | oracle = 1 | LOO = 0 |
|---|---|---|---|---|---|---|---|---|---|
| null: p = 0.2 in every state | 100 | 0.760 | +0.0000 | 0.933 | 0.056 | 0 | always | always | always |
| uniform p | 100 | 0.760 | -0.0002 | 0.934 | 0.055 | 0 | always | always | always |
| low rate, weak state effect: Beta(2, 18) | 100 | 0.760 | -0.0000 | 0.942 | 0.077 | 0 | always | always | always |
| low rate, mostly decided at read time | 100 | 0.762 | +0.0013 | 0.843 | 0.325 | 1 | always | always | always |
| Jia-like: rate ~0.4, mostly decided | 100 | 0.761 | +0.0008 | 0.931 | 0.151 | 0 | always | always | always |
| null: p = 0.2 in every state | 50 | 0.760 | -0.0003 | 0.940 | 0.079 | 0 | always | always | always |
| uniform p | 50 | 0.760 | +0.0001 | 0.932 | 0.077 | 0 | always | always | always |
| low rate, weak state effect: Beta(2, 18) | 50 | 0.760 | +0.0000 | 0.949 | 0.108 | 0 | always | always | always |
| low rate, mostly decided at read time | 50 | 0.766 | +0.0057 | 0.650 | 0.313 | 26 | always | always | always |
| Jia-like: rate ~0.4, mostly decided | 50 | 0.763 | +0.0031 | 0.898 | 0.217 | 0 | always | always | always |
