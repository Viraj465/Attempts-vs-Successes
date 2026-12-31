**Assumption changed on 23 Dec 2026, not rerun** [You]: these simulations use 10 tasks (5 per family). The study now has 25 evidence tasks per family, with 2 t6 states per task in the full run and at most 4. More tasks with fewer states each means less clustering than simulated here, so the coverage loss from task differences should be smaller. That is a reasoned expectation, not a result.

Settings: cross-fit (fit on A → test on B, fit on B → test on A, held-out pairs pooled). **20 usable mixed states per family** (40 held-out), K = 20, drops at random with probability 0.05. Branch features in **4096 dimensions**, centred within state. Probes: *oracle* = the true direction (no fitting, as in `notes/decision-rule-sim.md`); *DoM* = difference of means fitted on the other family; *LR* = L2 logistic regression, balanced, C ∈ {0.001, 0.01, 0.1, 1} picked by leave-one-task-out inside the fitting family (5 tasks). 95% percentile CI from 2000 state-bootstrap replicates stratified by family, probes held fixed. 400 simulations per row, seed 20261222. **Example threshold 0.60** (not the pre-registered one). Run time 11055 s on 10 processes, of which about 8,900 s with the laptop asleep (about 35 min of computing).

Oracle AUC = the within-state AUC of the true direction, i.e. the signal's strength. Held-out AUC = what the fitted probe scores on the other family (mean over simulations). cos = |cosine| between the fitted and the true direction.

Noise spectra: *isotropic* (every direction variance 1); *power* (variance ∝ 1/i: a few dominant directions, the signal in a random direction).

H2 columns: groups of 6 cells, each cell drawn from this row's simulations (independent cells, all valid, 20000 groups). Rule: all 6 YES → one shared signal; all 6 NO → fully source-specific; ≥ 1 Holm-adjusted NO (one-sided 0.025 over 6) → not shared by all three; otherwise CAN'T TELL.

| Spectrum | Scenario | Oracle AUC | Probe | Held-out AUC | A→B | B→A | cos | YES | NO | CAN'T TELL | H2: shared | H2: not all three | H2: source-specific | H2: CAN'T TELL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| isotropic | low rate | 0.50 | oracle | 0.504 | 0.504 | 0.505 | 1.000 | 0.020 | 0.625 | 0.355 | 0.000 | 0.871 | 0.062 | 0.067 |
| isotropic | low rate | 0.50 | dom | 0.499 | 0.498 | 0.499 | 0.013 | 0.043 | 0.627 | 0.330 | 0.000 | 0.909 | 0.061 | 0.030 |
| isotropic | low rate | 0.50 | lr | 0.497 | 0.497 | 0.497 | 0.013 | 0.037 | 0.640 | 0.323 | 0.000 | 0.905 | 0.067 | 0.028 |
| isotropic | low rate | 0.60 | oracle | 0.599 | 0.598 | 0.601 | 1.000 | 0.497 | 0.028 | 0.475 | 0.015 | 0.046 | 0.000 | 0.939 |
| isotropic | low rate | 0.60 | dom | 0.502 | 0.502 | 0.502 | 0.028 | 0.043 | 0.620 | 0.338 | 0.000 | 0.895 | 0.058 | 0.047 |
| isotropic | low rate | 0.60 | lr | 0.501 | 0.501 | 0.500 | 0.026 | 0.040 | 0.635 | 0.325 | 0.000 | 0.900 | 0.063 | 0.037 |
| isotropic | low rate | 0.70 | oracle | 0.699 | 0.699 | 0.700 | 1.000 | 0.988 | 0.000 | 0.013 | 0.932 | 0.000 | 0.000 | 0.068 |
| isotropic | low rate | 0.70 | dom | 0.516 | 0.517 | 0.515 | 0.057 | 0.065 | 0.490 | 0.445 | 0.000 | 0.891 | 0.014 | 0.095 |
| isotropic | low rate | 0.70 | lr | 0.518 | 0.519 | 0.517 | 0.052 | 0.090 | 0.500 | 0.410 | 0.000 | 0.877 | 0.016 | 0.106 |
| isotropic | low rate | 0.90 | oracle | 0.901 | 0.901 | 0.901 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| isotropic | low rate | 0.90 | dom | 0.570 | 0.572 | 0.569 | 0.139 | 0.302 | 0.170 | 0.527 | 0.001 | 0.401 | 0.000 | 0.598 |
| isotropic | low rate | 0.90 | lr | 0.566 | 0.566 | 0.566 | 0.130 | 0.280 | 0.195 | 0.525 | 0.001 | 0.442 | 0.000 | 0.558 |
| isotropic | low rate | 0.99 | oracle | 0.990 | 0.990 | 0.990 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| isotropic | low rate | 0.99 | dom | 0.716 | 0.718 | 0.716 | 0.247 | 0.980 | 0.000 | 0.020 | 0.887 | 0.000 | 0.000 | 0.113 |
| isotropic | low rate | 0.99 | lr | 0.708 | 0.709 | 0.708 | 0.236 | 0.975 | 0.000 | 0.025 | 0.864 | 0.000 | 0.000 | 0.136 |
| isotropic | Jia-like | 0.50 | oracle | 0.499 | 0.500 | 0.499 | 1.000 | 0.000 | 0.797 | 0.203 | 0.000 | 0.742 | 0.254 | 0.004 |
| isotropic | Jia-like | 0.50 | dom | 0.499 | 0.499 | 0.500 | 0.012 | 0.015 | 0.765 | 0.220 | 0.000 | 0.790 | 0.204 | 0.006 |
| isotropic | Jia-like | 0.50 | lr | 0.500 | 0.499 | 0.500 | 0.013 | 0.013 | 0.755 | 0.233 | 0.000 | 0.807 | 0.184 | 0.009 |
| isotropic | Jia-like | 0.60 | oracle | 0.600 | 0.603 | 0.598 | 1.000 | 0.515 | 0.028 | 0.458 | 0.018 | 0.028 | 0.000 | 0.954 |
| isotropic | Jia-like | 0.60 | dom | 0.501 | 0.500 | 0.502 | 0.033 | 0.022 | 0.728 | 0.250 | 0.000 | 0.840 | 0.150 | 0.010 |
| isotropic | Jia-like | 0.60 | lr | 0.500 | 0.501 | 0.499 | 0.031 | 0.020 | 0.730 | 0.250 | 0.000 | 0.844 | 0.150 | 0.006 |
| isotropic | Jia-like | 0.70 | oracle | 0.697 | 0.696 | 0.698 | 1.000 | 0.998 | 0.000 | 0.003 | 0.984 | 0.000 | 0.000 | 0.016 |
| isotropic | Jia-like | 0.70 | dom | 0.512 | 0.511 | 0.512 | 0.068 | 0.025 | 0.657 | 0.318 | 0.000 | 0.890 | 0.082 | 0.028 |
| isotropic | Jia-like | 0.70 | lr | 0.510 | 0.510 | 0.510 | 0.062 | 0.022 | 0.672 | 0.305 | 0.000 | 0.875 | 0.096 | 0.029 |
| isotropic | Jia-like | 0.90 | oracle | 0.899 | 0.900 | 0.898 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| isotropic | Jia-like | 0.90 | dom | 0.580 | 0.580 | 0.580 | 0.165 | 0.352 | 0.188 | 0.460 | 0.002 | 0.450 | 0.000 | 0.548 |
| isotropic | Jia-like | 0.90 | lr | 0.573 | 0.574 | 0.572 | 0.154 | 0.295 | 0.223 | 0.482 | 0.000 | 0.493 | 0.000 | 0.507 |
| isotropic | Jia-like | 0.99 | oracle | 0.990 | 0.990 | 0.990 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| isotropic | Jia-like | 0.99 | dom | 0.750 | 0.752 | 0.750 | 0.290 | 0.995 | 0.000 | 0.005 | 0.970 | 0.000 | 0.000 | 0.030 |
| isotropic | Jia-like | 0.99 | lr | 0.744 | 0.746 | 0.743 | 0.280 | 0.995 | 0.000 | 0.005 | 0.971 | 0.000 | 0.000 | 0.029 |
| power | low rate | 0.50 | oracle | 0.497 | 0.499 | 0.495 | 1.000 | 0.007 | 0.710 | 0.282 | 0.000 | 0.840 | 0.127 | 0.032 |
| power | low rate | 0.50 | dom | 0.499 | 0.499 | 0.499 | 0.012 | 0.028 | 0.645 | 0.328 | 0.000 | 0.885 | 0.073 | 0.042 |
| power | low rate | 0.50 | lr | 0.501 | 0.503 | 0.498 | 0.013 | 0.030 | 0.645 | 0.325 | 0.000 | 0.892 | 0.070 | 0.038 |
| power | low rate | 0.60 | oracle | 0.598 | 0.602 | 0.595 | 1.000 | 0.480 | 0.030 | 0.490 | 0.013 | 0.043 | 0.000 | 0.944 |
| power | low rate | 0.60 | dom | 0.498 | 0.498 | 0.498 | 0.028 | 0.040 | 0.625 | 0.335 | 0.000 | 0.904 | 0.060 | 0.035 |
| power | low rate | 0.60 | lr | 0.501 | 0.503 | 0.499 | 0.036 | 0.040 | 0.645 | 0.315 | 0.000 | 0.896 | 0.073 | 0.031 |
| power | low rate | 0.70 | oracle | 0.701 | 0.700 | 0.702 | 1.000 | 0.998 | 0.000 | 0.003 | 0.987 | 0.000 | 0.000 | 0.013 |
| power | low rate | 0.70 | dom | 0.503 | 0.501 | 0.505 | 0.058 | 0.022 | 0.598 | 0.380 | 0.000 | 0.906 | 0.046 | 0.048 |
| power | low rate | 0.70 | lr | 0.506 | 0.506 | 0.506 | 0.076 | 0.043 | 0.580 | 0.378 | 0.000 | 0.916 | 0.040 | 0.045 |
| power | low rate | 0.90 | oracle | 0.901 | 0.902 | 0.900 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| power | low rate | 0.90 | dom | 0.508 | 0.508 | 0.508 | 0.141 | 0.065 | 0.560 | 0.375 | 0.000 | 0.910 | 0.032 | 0.058 |
| power | low rate | 0.90 | lr | 0.560 | 0.560 | 0.561 | 0.182 | 0.235 | 0.242 | 0.522 | 0.000 | 0.522 | 0.000 | 0.477 |
| power | low rate | 0.99 | oracle | 0.990 | 0.990 | 0.990 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| power | low rate | 0.99 | dom | 0.529 | 0.529 | 0.529 | 0.249 | 0.128 | 0.435 | 0.438 | 0.000 | 0.814 | 0.007 | 0.179 |
| power | low rate | 0.99 | lr | 0.703 | 0.703 | 0.704 | 0.311 | 0.938 | 0.003 | 0.060 | 0.677 | 0.014 | 0.000 | 0.309 |
| power | Jia-like | 0.50 | oracle | 0.501 | 0.501 | 0.501 | 1.000 | 0.003 | 0.820 | 0.177 | 0.000 | 0.689 | 0.304 | 0.007 |
| power | Jia-like | 0.50 | dom | 0.497 | 0.496 | 0.497 | 0.012 | 0.007 | 0.780 | 0.212 | 0.000 | 0.772 | 0.224 | 0.004 |
| power | Jia-like | 0.50 | lr | 0.498 | 0.498 | 0.499 | 0.012 | 0.015 | 0.745 | 0.240 | 0.000 | 0.818 | 0.177 | 0.005 |
| power | Jia-like | 0.60 | oracle | 0.602 | 0.601 | 0.603 | 1.000 | 0.525 | 0.022 | 0.453 | 0.021 | 0.072 | 0.000 | 0.907 |
| power | Jia-like | 0.60 | dom | 0.501 | 0.501 | 0.501 | 0.034 | 0.007 | 0.738 | 0.255 | 0.000 | 0.826 | 0.163 | 0.012 |
| power | Jia-like | 0.60 | lr | 0.501 | 0.502 | 0.500 | 0.044 | 0.013 | 0.743 | 0.245 | 0.000 | 0.821 | 0.169 | 0.009 |
| power | Jia-like | 0.70 | oracle | 0.699 | 0.699 | 0.700 | 1.000 | 0.993 | 0.000 | 0.007 | 0.956 | 0.000 | 0.000 | 0.044 |
| power | Jia-like | 0.70 | dom | 0.503 | 0.503 | 0.504 | 0.069 | 0.013 | 0.713 | 0.275 | 0.000 | 0.857 | 0.133 | 0.010 |
| power | Jia-like | 0.70 | lr | 0.511 | 0.512 | 0.510 | 0.089 | 0.028 | 0.665 | 0.307 | 0.000 | 0.895 | 0.083 | 0.022 |
| power | Jia-like | 0.90 | oracle | 0.901 | 0.901 | 0.902 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| power | Jia-like | 0.90 | dom | 0.513 | 0.513 | 0.513 | 0.166 | 0.035 | 0.603 | 0.362 | 0.000 | 0.918 | 0.046 | 0.036 |
| power | Jia-like | 0.90 | lr | 0.570 | 0.570 | 0.570 | 0.212 | 0.287 | 0.217 | 0.495 | 0.001 | 0.509 | 0.000 | 0.490 |
| power | Jia-like | 0.99 | oracle | 0.990 | 0.990 | 0.991 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| power | Jia-like | 0.99 | dom | 0.539 | 0.538 | 0.541 | 0.294 | 0.098 | 0.407 | 0.495 | 0.000 | 0.823 | 0.005 | 0.173 |
| power | Jia-like | 0.99 | lr | 0.730 | 0.731 | 0.730 | 0.363 | 0.993 | 0.000 | 0.007 | 0.959 | 0.000 | 0.000 | 0.041 |

**Mixed pattern:** 3 cells at the stated oracle AUC, 3 cells at 0.50 (no transfer).

| Spectrum | Scenario | 3 cells at | Probe | H2: shared | H2: not all three | H2: source-specific | H2: CAN'T TELL |
|---|---|---|---|---|---|---|---|
| isotropic | low rate | 0.70 | oracle | 0.000 | 0.736 | 0.000 | 0.264 |
| isotropic | low rate | 0.70 | dom | 0.000 | 0.920 | 0.029 | 0.050 |
| isotropic | low rate | 0.70 | lr | 0.000 | 0.910 | 0.034 | 0.056 |
| isotropic | low rate | 0.99 | oracle | 0.000 | 0.739 | 0.000 | 0.261 |
| isotropic | low rate | 0.99 | dom | 0.000 | 0.829 | 0.000 | 0.171 |
| isotropic | low rate | 0.99 | lr | 0.000 | 0.829 | 0.000 | 0.171 |
| isotropic | Jia-like | 0.70 | oracle | 0.000 | 0.936 | 0.000 | 0.064 |
| isotropic | Jia-like | 0.70 | dom | 0.000 | 0.861 | 0.126 | 0.013 |
| isotropic | Jia-like | 0.70 | lr | 0.000 | 0.851 | 0.131 | 0.018 |
| isotropic | Jia-like | 0.99 | oracle | 0.000 | 0.934 | 0.000 | 0.066 |
| isotropic | Jia-like | 0.99 | dom | 0.000 | 0.919 | 0.000 | 0.081 |
| isotropic | Jia-like | 0.99 | lr | 0.000 | 0.904 | 0.000 | 0.096 |
| power | low rate | 0.70 | oracle | 0.000 | 0.820 | 0.000 | 0.180 |
| power | low rate | 0.70 | dom | 0.000 | 0.899 | 0.059 | 0.042 |
| power | low rate | 0.70 | lr | 0.000 | 0.906 | 0.054 | 0.040 |
| power | low rate | 0.99 | oracle | 0.000 | 0.820 | 0.000 | 0.180 |
| power | low rate | 0.99 | dom | 0.000 | 0.893 | 0.021 | 0.086 |
| power | low rate | 0.99 | lr | 0.000 | 0.811 | 0.000 | 0.189 |
| power | Jia-like | 0.70 | oracle | 0.000 | 0.918 | 0.000 | 0.082 |
| power | Jia-like | 0.70 | dom | 0.000 | 0.821 | 0.173 | 0.006 |
| power | Jia-like | 0.70 | lr | 0.000 | 0.870 | 0.121 | 0.010 |
| power | Jia-like | 0.99 | oracle | 0.000 | 0.916 | 0.000 | 0.084 |
| power | Jia-like | 0.99 | dom | 0.000 | 0.943 | 0.032 | 0.025 |
| power | Jia-like | 0.99 | lr | 0.000 | 0.927 | 0.000 | 0.073 |

**H2 with the validity gate** (as pre-registered): a cell is valid only if the in-source check is YES in both its source and its target; an invalid cell counts as p = 1 and can't give YES or NO. In-source checks are drawn from the same row as the cells (all three sources equally strong). *All valid* = share of groups where all 6 cells pass the gate.

| Spectrum | Scenario | Oracle AUC | Probe | All valid | H2: shared | H2: not all three | H2: source-specific | H2: CAN'T TELL |
|---|---|---|---|---|---|---|---|---|
| isotropic | low rate | 0.50 | oracle | 0.000 | 0.000 | 0.001 | 0.000 | 0.999 |
| isotropic | low rate | 0.50 | dom | 0.000 | 0.000 | 0.004 | 0.000 | 0.996 |
| isotropic | low rate | 0.50 | lr | 0.000 | 0.000 | 0.002 | 0.000 | 0.998 |
| isotropic | low rate | 0.60 | oracle | 0.122 | 0.002 | 0.011 | 0.000 | 0.987 |
| isotropic | low rate | 0.60 | dom | 0.000 | 0.000 | 0.004 | 0.000 | 0.996 |
| isotropic | low rate | 0.60 | lr | 0.000 | 0.000 | 0.003 | 0.000 | 0.997 |
| isotropic | low rate | 0.70 | oracle | 0.964 | 0.892 | 0.000 | 0.000 | 0.108 |
| isotropic | low rate | 0.70 | dom | 0.000 | 0.000 | 0.007 | 0.000 | 0.993 |
| isotropic | low rate | 0.70 | lr | 0.001 | 0.000 | 0.013 | 0.000 | 0.986 |
| isotropic | low rate | 0.90 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| isotropic | low rate | 0.90 | dom | 0.028 | 0.000 | 0.042 | 0.000 | 0.958 |
| isotropic | low rate | 0.90 | lr | 0.022 | 0.000 | 0.041 | 0.000 | 0.959 |
| isotropic | low rate | 0.99 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| isotropic | low rate | 0.99 | dom | 0.943 | 0.835 | 0.000 | 0.000 | 0.165 |
| isotropic | low rate | 0.99 | lr | 0.925 | 0.795 | 0.000 | 0.000 | 0.205 |
| isotropic | Jia-like | 0.50 | oracle | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| isotropic | Jia-like | 0.50 | dom | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| isotropic | Jia-like | 0.50 | lr | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| isotropic | Jia-like | 0.60 | oracle | 0.138 | 0.002 | 0.008 | 0.000 | 0.990 |
| isotropic | Jia-like | 0.60 | dom | 0.000 | 0.000 | 0.001 | 0.000 | 0.999 |
| isotropic | Jia-like | 0.60 | lr | 0.000 | 0.000 | 0.001 | 0.000 | 0.999 |
| isotropic | Jia-like | 0.70 | oracle | 0.992 | 0.977 | 0.000 | 0.000 | 0.023 |
| isotropic | Jia-like | 0.70 | dom | 0.000 | 0.000 | 0.002 | 0.000 | 0.998 |
| isotropic | Jia-like | 0.70 | lr | 0.000 | 0.000 | 0.001 | 0.000 | 0.999 |
| isotropic | Jia-like | 0.90 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| isotropic | Jia-like | 0.90 | dom | 0.043 | 0.000 | 0.062 | 0.000 | 0.937 |
| isotropic | Jia-like | 0.90 | lr | 0.026 | 0.000 | 0.055 | 0.000 | 0.945 |
| isotropic | Jia-like | 0.99 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| isotropic | Jia-like | 0.99 | dom | 0.985 | 0.954 | 0.000 | 0.000 | 0.046 |
| isotropic | Jia-like | 0.99 | lr | 0.985 | 0.957 | 0.000 | 0.000 | 0.043 |
| power | low rate | 0.50 | oracle | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| power | low rate | 0.50 | dom | 0.000 | 0.000 | 0.002 | 0.000 | 0.998 |
| power | low rate | 0.50 | lr | 0.000 | 0.000 | 0.001 | 0.000 | 0.999 |
| power | low rate | 0.60 | oracle | 0.112 | 0.001 | 0.011 | 0.000 | 0.988 |
| power | low rate | 0.60 | dom | 0.000 | 0.000 | 0.002 | 0.000 | 0.998 |
| power | low rate | 0.60 | lr | 0.000 | 0.000 | 0.003 | 0.000 | 0.997 |
| power | low rate | 0.70 | oracle | 0.993 | 0.978 | 0.000 | 0.000 | 0.022 |
| power | low rate | 0.70 | dom | 0.000 | 0.000 | 0.001 | 0.000 | 0.999 |
| power | low rate | 0.70 | lr | 0.000 | 0.000 | 0.003 | 0.000 | 0.997 |
| power | low rate | 0.90 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| power | low rate | 0.90 | dom | 0.000 | 0.000 | 0.008 | 0.000 | 0.992 |
| power | low rate | 0.90 | lr | 0.013 | 0.000 | 0.035 | 0.000 | 0.965 |
| power | low rate | 0.99 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| power | low rate | 0.99 | dom | 0.002 | 0.000 | 0.020 | 0.000 | 0.980 |
| power | low rate | 0.99 | lr | 0.825 | 0.560 | 0.014 | 0.000 | 0.425 |
| power | Jia-like | 0.50 | oracle | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| power | Jia-like | 0.50 | dom | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| power | Jia-like | 0.50 | lr | 0.000 | 0.000 | 0.001 | 0.000 | 1.000 |
| power | Jia-like | 0.60 | oracle | 0.148 | 0.003 | 0.021 | 0.000 | 0.976 |
| power | Jia-like | 0.60 | dom | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| power | Jia-like | 0.60 | lr | 0.000 | 0.000 | 0.001 | 0.000 | 0.999 |
| power | Jia-like | 0.70 | oracle | 0.976 | 0.933 | 0.000 | 0.000 | 0.067 |
| power | Jia-like | 0.70 | dom | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| power | Jia-like | 0.70 | lr | 0.000 | 0.000 | 0.002 | 0.000 | 0.999 |
| power | Jia-like | 0.90 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| power | Jia-like | 0.90 | dom | 0.000 | 0.000 | 0.002 | 0.000 | 0.998 |
| power | Jia-like | 0.90 | lr | 0.025 | 0.000 | 0.050 | 0.000 | 0.950 |
| power | Jia-like | 0.99 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| power | Jia-like | 0.99 | dom | 0.001 | 0.000 | 0.011 | 0.000 | 0.989 |
| power | Jia-like | 0.99 | lr | 0.979 | 0.933 | 0.000 | 0.000 | 0.067 |

**Partial and no transfer, with the gate:** every source carries the signal in-source (its check drawn at the stated AUC); of the 6 cross-source cells, 3 or none transfer at that AUC and the rest don't (0.50).

| Spectrum | Scenario | In-source AUC | Cells that transfer | Probe | All valid | H2: shared | H2: not all three | H2: source-specific | H2: CAN'T TELL |
|---|---|---|---|---|---|---|---|---|---|
| isotropic | low rate | 0.70 | 3 of 6 | oracle | 0.963 | 0.000 | 0.718 | 0.000 | 0.282 |
| isotropic | low rate | 0.70 | 3 of 6 | dom | 0.000 | 0.000 | 0.007 | 0.000 | 0.993 |
| isotropic | low rate | 0.70 | 3 of 6 | lr | 0.001 | 0.000 | 0.013 | 0.000 | 0.987 |
| isotropic | low rate | 0.99 | 3 of 6 | oracle | 1.000 | 0.000 | 0.740 | 0.000 | 0.260 |
| isotropic | low rate | 0.99 | 3 of 6 | dom | 0.942 | 0.000 | 0.806 | 0.000 | 0.194 |
| isotropic | low rate | 0.99 | 3 of 6 | lr | 0.928 | 0.000 | 0.801 | 0.000 | 0.199 |
| isotropic | low rate | 0.99 | 0 of 6 | oracle | 1.000 | 0.000 | 0.873 | 0.059 | 0.068 |
| isotropic | low rate | 0.99 | 0 of 6 | dom | 0.942 | 0.000 | 0.896 | 0.057 | 0.046 |
| isotropic | low rate | 0.99 | 0 of 6 | lr | 0.925 | 0.000 | 0.885 | 0.063 | 0.052 |
| isotropic | Jia-like | 0.70 | 3 of 6 | oracle | 0.992 | 0.000 | 0.929 | 0.000 | 0.071 |
| isotropic | Jia-like | 0.70 | 3 of 6 | dom | 0.000 | 0.000 | 0.002 | 0.000 | 0.998 |
| isotropic | Jia-like | 0.70 | 3 of 6 | lr | 0.000 | 0.000 | 0.001 | 0.000 | 0.999 |
| isotropic | Jia-like | 0.99 | 3 of 6 | oracle | 1.000 | 0.000 | 0.935 | 0.000 | 0.065 |
| isotropic | Jia-like | 0.99 | 3 of 6 | dom | 0.985 | 0.000 | 0.913 | 0.000 | 0.087 |
| isotropic | Jia-like | 0.99 | 3 of 6 | lr | 0.986 | 0.000 | 0.899 | 0.000 | 0.101 |
| isotropic | Jia-like | 0.99 | 0 of 6 | oracle | 1.000 | 0.000 | 0.735 | 0.261 | 0.005 |
| isotropic | Jia-like | 0.99 | 0 of 6 | dom | 0.987 | 0.000 | 0.795 | 0.196 | 0.010 |
| isotropic | Jia-like | 0.99 | 0 of 6 | lr | 0.985 | 0.000 | 0.808 | 0.181 | 0.012 |
| power | low rate | 0.70 | 3 of 6 | oracle | 0.993 | 0.000 | 0.814 | 0.000 | 0.186 |
| power | low rate | 0.70 | 3 of 6 | dom | 0.000 | 0.000 | 0.001 | 0.000 | 0.999 |
| power | low rate | 0.70 | 3 of 6 | lr | 0.000 | 0.000 | 0.003 | 0.000 | 0.997 |
| power | low rate | 0.99 | 3 of 6 | oracle | 1.000 | 0.000 | 0.822 | 0.000 | 0.178 |
| power | low rate | 0.99 | 3 of 6 | dom | 0.002 | 0.000 | 0.025 | 0.000 | 0.975 |
| power | low rate | 0.99 | 3 of 6 | lr | 0.821 | 0.000 | 0.731 | 0.000 | 0.269 |
| power | low rate | 0.99 | 0 of 6 | oracle | 1.000 | 0.000 | 0.841 | 0.127 | 0.033 |
| power | low rate | 0.99 | 0 of 6 | dom | 0.002 | 0.000 | 0.030 | 0.000 | 0.970 |
| power | low rate | 0.99 | 0 of 6 | lr | 0.822 | 0.000 | 0.842 | 0.060 | 0.098 |
| power | Jia-like | 0.70 | 3 of 6 | oracle | 0.977 | 0.000 | 0.905 | 0.000 | 0.095 |
| power | Jia-like | 0.70 | 3 of 6 | dom | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| power | Jia-like | 0.70 | 3 of 6 | lr | 0.000 | 0.000 | 0.002 | 0.000 | 0.998 |
| power | Jia-like | 0.99 | 3 of 6 | oracle | 1.000 | 0.000 | 0.917 | 0.000 | 0.083 |
| power | Jia-like | 0.99 | 3 of 6 | dom | 0.001 | 0.000 | 0.017 | 0.000 | 0.983 |
| power | Jia-like | 0.99 | 3 of 6 | lr | 0.978 | 0.000 | 0.914 | 0.000 | 0.086 |
| power | Jia-like | 0.99 | 0 of 6 | oracle | 1.000 | 0.000 | 0.689 | 0.304 | 0.007 |
| power | Jia-like | 0.99 | 0 of 6 | dom | 0.001 | 0.000 | 0.025 | 0.000 | 0.975 |
| power | Jia-like | 0.99 | 0 of 6 | lr | 0.978 | 0.000 | 0.823 | 0.167 | 0.010 |

States drawn per family to reach the mixed count (mean): low rate 289, Jia-like 87.
