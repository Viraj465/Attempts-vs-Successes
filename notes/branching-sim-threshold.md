**Assumption changed on 23 Dec 2026, not rerun** [You]: these simulations use 10 tasks (5 per family). The study now has 25 evidence tasks per family, with 2 t6 states per task in the full run and at most 4. More tasks with fewer states each means less clustering than simulated here, so the coverage loss from task differences should be smaller. That is a reasoned expectation, not a result.

Settings: K = 20, 1000 simulations per row, 2000 bootstrap replicates, 10 tasks (state s in task s mod 10), drops at random with probability 0.05, monitor effect delta = 1 (true within-state AUC 0.760 with no task effect), seed 20261222. Run time 775 s.

Task effects: task t shifts every state's comply logit by u_t ~ N(0, sd) and the monitor effect by N(0, sd). **cond** = coverage of the value for the 10 tasks simulated; **pop** = coverage of the value over new tasks. **SB** = state bootstrap (the plan's method); **TB** = task bootstrap (resample the 10 tasks). Coverage should be 0.95.

**1. Within-state AUC, by target number of mixed states**

| Scenario | Task effects | target mixed | S | mixed: mean (5–95%) | sims with ≥ 20 mixed | SB cond | TB cond | SB pop | TB pop | SB width | TB width | sims with none |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| low rate, mostly decided at  | independent | 12 | 177 | 12.3 (7–18) | 0.03 | 0.913 | 0.873 | 0.913 | 0.873 | 0.250 | 0.235 | 0 |
| low rate, mostly decided at  | independent | 16 | 236 | 16.2 (10–23) | 0.18 | 0.919 | 0.874 | 0.919 | 0.874 | 0.215 | 0.203 | 0 |
| low rate, mostly decided at  | independent | 20 | 295 | 20.3 (14–27) | 0.58 | 0.927 | 0.903 | 0.927 | 0.903 | 0.194 | 0.182 | 0 |
| low rate, mostly decided at  | independent | 40 | 590 | 40.7 (30–51) | 1.00 | 0.938 | 0.902 | 0.938 | 0.902 | 0.135 | 0.126 | 0 |
| low rate, mostly decided at  | moderate | 12 | 169 | 12.4 (7–18) | 0.03 | 0.920 | 0.896 | 0.913 | 0.872 | 0.251 | 0.243 | 0 |
| low rate, mostly decided at  | moderate | 16 | 226 | 16.4 (11–23) | 0.19 | 0.912 | 0.876 | 0.896 | 0.856 | 0.215 | 0.208 | 0 |
| low rate, mostly decided at  | moderate | 20 | 282 | 20.2 (13–28) | 0.55 | 0.933 | 0.904 | 0.920 | 0.896 | 0.195 | 0.191 | 0 |
| low rate, mostly decided at  | moderate | 40 | 564 | 40.4 (30–52) | 1.00 | 0.933 | 0.924 | 0.890 | 0.882 | 0.136 | 0.139 | 0 |
| low rate, mostly decided at  | strong | 12 | 152 | 12.5 (7–18) | 0.03 | 0.908 | 0.908 | 0.874 | 0.876 | 0.255 | 0.265 | 0 |
| low rate, mostly decided at  | strong | 16 | 203 | 16.3 (10–24) | 0.21 | 0.918 | 0.922 | 0.874 | 0.895 | 0.222 | 0.239 | 0 |
| low rate, mostly decided at  | strong | 20 | 253 | 20.1 (13–28) | 0.54 | 0.925 | 0.924 | 0.858 | 0.869 | 0.200 | 0.218 | 0 |
| low rate, mostly decided at  | strong | 40 | 507 | 40.4 (29–52) | 1.00 | 0.948 | 0.967 | 0.831 | 0.886 | 0.141 | 0.175 | 0 |
| Jia-like | independent | 12 | 52 | 11.9 (7–17) | 0.01 | 0.924 | 0.891 | 0.924 | 0.891 | 0.215 | 0.205 | 0 |
| Jia-like | independent | 16 | 69 | 15.9 (10–21) | 0.16 | 0.925 | 0.881 | 0.925 | 0.881 | 0.184 | 0.175 | 0 |
| Jia-like | independent | 20 | 87 | 20.0 (14–27) | 0.53 | 0.931 | 0.901 | 0.931 | 0.901 | 0.165 | 0.155 | 0 |
| Jia-like | independent | 40 | 173 | 40.1 (31–49) | 1.00 | 0.935 | 0.890 | 0.935 | 0.890 | 0.114 | 0.106 | 0 |
| Jia-like | moderate | 12 | 52 | 11.9 (7–17) | 0.01 | 0.900 | 0.873 | 0.897 | 0.875 | 0.216 | 0.211 | 0 |
| Jia-like | moderate | 16 | 69 | 16.0 (10–22) | 0.15 | 0.919 | 0.895 | 0.904 | 0.883 | 0.187 | 0.183 | 0 |
| Jia-like | moderate | 20 | 86 | 19.9 (14–26) | 0.54 | 0.927 | 0.907 | 0.889 | 0.870 | 0.168 | 0.166 | 0 |
| Jia-like | moderate | 40 | 172 | 40.1 (31–49) | 1.00 | 0.935 | 0.933 | 0.892 | 0.879 | 0.117 | 0.122 | 0 |
| Jia-like | strong | 12 | 51 | 12.2 (7–17) | 0.01 | 0.918 | 0.906 | 0.880 | 0.886 | 0.233 | 0.242 | 0 |
| Jia-like | strong | 16 | 67 | 15.9 (11–22) | 0.14 | 0.919 | 0.920 | 0.850 | 0.857 | 0.197 | 0.212 | 0 |
| Jia-like | strong | 20 | 84 | 19.9 (14–26) | 0.51 | 0.940 | 0.944 | 0.862 | 0.885 | 0.181 | 0.200 | 0 |
| Jia-like | strong | 40 | 168 | 39.9 (31–49) | 1.00 | 0.931 | 0.964 | 0.798 | 0.879 | 0.127 | 0.164 | 0 |

**2. Within-state AUC, pooled over the rows above and binned by the mixed count each simulation got.** Cells: coverage (number of simulations). SB against the 10-task value; TB against the new-task value.

| Scenario | Task effects | CI | 0–9 | 10–13 | 14–17 | 18–21 | 22–29 | ≥ 30 |
|---|---|---|---|---|---|---|---|---|
| low rate, mostly decided at  | independent | SB cond | 0.898 (256) | 0.921 (673) | 0.918 (907) | 0.924 (682) | 0.929 (510) | 0.936 (972) |
| low rate, mostly decided at  | independent | TB pop | 0.855 (256) | 0.889 (673) | 0.880 (907) | 0.886 (682) | 0.900 (510) | 0.899 (972) |
| low rate, mostly decided at  | moderate | SB cond | 0.930 (258) | 0.907 (668) | 0.916 (905) | 0.928 (708) | 0.936 (472) | 0.934 (989) |
| low rate, mostly decided at  | moderate | TB pop | 0.884 (258) | 0.861 (668) | 0.864 (905) | 0.881 (708) | 0.896 (472) | 0.884 (989) |
| low rate, mostly decided at  | strong | SB cond | 0.897 (234) | 0.898 (724) | 0.923 (911) | 0.923 (638) | 0.935 (520) | 0.949 (973) |
| low rate, mostly decided at  | strong | TB pop | 0.859 (234) | 0.878 (724) | 0.886 (911) | 0.879 (638) | 0.887 (520) | 0.884 (973) |
| Jia-like | independent | SB cond | 0.903 (267) | 0.932 (735) | 0.923 (921) | 0.928 (696) | 0.934 (394) | 0.937 (987) |
| Jia-like | independent | TB pop | 0.850 (267) | 0.901 (735) | 0.893 (921) | 0.882 (696) | 0.909 (394) | 0.892 (987) |
| Jia-like | moderate | SB cond | 0.865 (245) | 0.902 (728) | 0.923 (948) | 0.929 (678) | 0.934 (423) | 0.933 (978) |
| Jia-like | moderate | TB pop | 0.824 (245) | 0.890 (728) | 0.868 (948) | 0.886 (678) | 0.884 (423) | 0.878 (978) |
| Jia-like | strong | SB cond | 0.881 (226) | 0.913 (728) | 0.929 (970) | 0.941 (679) | 0.941 (410) | 0.930 (987) |
| Jia-like | strong | TB pop | 0.863 (226) | 0.879 (728) | 0.884 (970) | 0.867 (679) | 0.876 (410) | 0.878 (987) |

**3. V at S = 100 (10 states per task)**

| Scenario | Task effects | mixed (mean) | V new tasks | V these tasks (mean) | mean V̂ | SB cond | TB cond | SB pop | TB pop | SB width | TB width |
|---|---|---|---|---|---|---|---|---|---|---|---|
| low rate, mostly decided at  | independent | 6.9 | 0.956 | 0.956 | 0.954 | 0.938 | 0.903 | 0.938 | 0.903 | 0.086 | 0.084 |
| low rate, mostly decided at  | moderate | 7.2 | 0.953 | 0.953 | 0.949 | 0.925 | 0.899 | 0.933 | 0.902 | 0.093 | 0.091 |
| low rate, mostly decided at  | strong | 8.1 | 0.941 | 0.941 | 0.935 | 0.932 | 0.901 | 0.923 | 0.893 | 0.115 | 0.115 |
| Jia-like | independent | 23.1 | 0.908 | 0.908 | 0.906 | 0.939 | 0.897 | 0.939 | 0.897 | 0.079 | 0.073 |
| Jia-like | moderate | 23.1 | 0.904 | 0.904 | 0.903 | 0.943 | 0.903 | 0.950 | 0.899 | 0.083 | 0.078 |
| Jia-like | strong | 23.5 | 0.892 | 0.892 | 0.892 | 0.926 | 0.900 | 0.907 | 0.900 | 0.091 | 0.088 |

Clustering levels: independent; moderate (sd 0.5 logit p, 0.25 delta); strong (sd 1.0 logit p, 0.5 delta).
Reportability threshold in code: MIN_MIXED_STATES = 20.
