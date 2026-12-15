# Phase 7 controlled architecture comparison

The Phase 5 scenario manifest was checked against SHA-256 `9ee926a8d85ca2816b80b31740dcc3c7f568ed8d41aab559007ce6c543b8ecb4`. Each case was regenerated and matched to its input hash. Only the supported policy projection was used for each circuit. The MLP and attention circuit received different representations of identical raw inputs.

| Policy | Dtype | N | Cases | Three-way exact transitions | MLP finals | Terminal agreements | Violating transitions | Valid complete |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4a | float32 | 4 | 250 | 998/998 | 250/250 | 250/250 | 0 | 246/250 |
| 4a | float32 | 8 | 250 | 1961/1961 | 250/250 | 250/250 | 0 | 232/250 |
| 4a | float32 | 16 | 250 | 3726/3726 | 250/250 | 250/250 | 0 | 205/250 |
| 4a | float32 | 32 | 250 | 6683/6683 | 250/250 | 250/250 | 0 | 167/250 |
| 4a | float64 | 4 | 250 | 998/998 | 250/250 | 250/250 | 0 | 246/250 |
| 4a | float64 | 8 | 250 | 1961/1961 | 250/250 | 250/250 | 0 | 232/250 |
| 4a | float64 | 16 | 250 | 3726/3726 | 250/250 | 250/250 | 0 | 205/250 |
| 4a | float64 | 32 | 250 | 6683/6683 | 250/250 | 250/250 | 0 | 167/250 |
| 4b | float32 | 4 | 250 | 977/977 | 250/250 | 250/250 | 0 | 231/250 |
| 4b | float32 | 8 | 250 | 1875/1875 | 250/250 | 250/250 | 0 | 206/250 |
| 4b | float32 | 16 | 250 | 3383/3383 | 250/250 | 250/250 | 0 | 162/250 |
| 4b | float32 | 32 | 250 | 5731/5731 | 250/250 | 250/250 | 0 | 110/250 |
| 4b | float64 | 4 | 250 | 977/977 | 250/250 | 250/250 | 0 | 231/250 |
| 4b | float64 | 8 | 250 | 1875/1875 | 250/250 | 250/250 | 0 | 206/250 |
| 4b | float64 | 16 | 250 | 3383/3383 | 250/250 | 250/250 | 0 | 162/250 |
| 4b | float64 | 32 | 250 | 5731/5731 | 250/250 | 250/250 | 0 | 110/250 |
| 4c | float32 | 4 | 250 | 972/972 | 250/250 | 250/250 | 0 | 221/250 |
| 4c | float32 | 8 | 250 | 1793/1793 | 250/250 | 250/250 | 0 | 175/250 |
| 4c | float32 | 16 | 250 | 3002/3002 | 250/250 | 250/250 | 0 | 123/250 |
| 4c | float32 | 32 | 250 | 4772/4772 | 250/250 | 250/250 | 0 | 86/250 |
| 4c | float64 | 4 | 250 | 972/972 | 250/250 | 250/250 | 0 | 221/250 |
| 4c | float64 | 8 | 250 | 1793/1793 | 250/250 | 250/250 | 0 | 175/250 |
| 4c | float64 | 16 | 250 | 3002/3002 | 250/250 | 250/250 | 0 | 123/250 |
| 4c | float64 | 32 | 250 | 4772/4772 | 250/250 | 250/250 | 0 | 86/250 |

The recorded weighted transition includes both directional subtotals, missing count, full score and rejection for every real host. Given the subtotals, the activation component is score minus both subtotals. The comparison also checks assignments, pointer, resource balances and terminal behavior. There is one forward pass per decision, with no inner loops.

| Experimental MLP precision | Policy | Cases | Exact transitions | Final matches |
|---|---|---:|---:|---:|
| float16 | 4a | 24 | 360/360 | 24/24 |
| float16 | 4b | 24 | 308/308 | 24/24 |
| float16 | 4c | 24 | 308/308 | 24/24 |

The attention float16 component probe reproduces the known rounded priority collision. Its capacity/weighted classes do not support half-precision recurrence. The MLP result is experimental and covers selected A/E cases and targeted unit tests. The MLP compares score differences and never forms the large packed priority.

| Category | Policy | N | Case triplets | Native median ms | Attention median ms | MLP median ms | MLP / attention | Paired bootstrap 95% interval |
|---|---|---:|---:|---:|---:|---:|---:|---|
| A | 4a | 4 | 6 | 0.020 | 1.210 | 1.762 | 1.47× | 1.42–1.54× |
| A | 4a | 8 | 6 | 0.034 | 2.581 | 3.591 | 1.41× | 1.39–1.48× |
| A | 4a | 16 | 6 | 0.066 | 5.976 | 7.370 | 1.24× | 1.19–1.25× |
| A | 4a | 32 | 6 | 0.170 | 18.251 | 15.637 | 0.84× | 0.84–0.86× |
| A | 4b | 4 | 6 | 0.030 | 1.876 | 2.044 | 1.06× | 1.01–1.12× |
| A | 4b | 8 | 6 | 0.054 | 4.045 | 4.198 | 1.01× | 0.99–1.14× |
| A | 4b | 16 | 6 | 0.104 | 8.684 | 7.931 | 0.90× | 0.88–0.93× |
| A | 4b | 32 | 6 | 0.265 | 24.116 | 16.920 | 0.70× | 0.68–0.71× |
| A | 4c | 4 | 6 | 0.124 | 3.382 | 11.643 | 3.44× | 2.73–4.37× |
| A | 4c | 8 | 6 | 0.227 | 6.751 | 25.119 | 3.64× | 3.48–3.84× |
| A | 4c | 16 | 6 | 0.519 | 16.227 | 51.142 | 3.31× | 2.88–3.63× |
| A | 4c | 32 | 6 | 1.464 | 57.986 | 109.660 | 2.02× | 1.75–2.53× |
| D | 4a | 4 | 6 | 0.021 | 1.281 | 1.870 | 1.45× | 1.39–1.49× |
| D | 4a | 8 | 6 | 0.038 | 2.826 | 3.821 | 1.42× | 1.27–1.62× |
| D | 4a | 16 | 6 | 0.068 | 5.840 | 7.027 | 1.22× | 1.14–1.24× |
| D | 4a | 32 | 6 | 0.092 | 9.761 | 7.835 | 0.81× | 0.76–0.84× |
| D | 4b | 4 | 6 | 0.033 | 1.987 | 2.050 | 1.03× | 1.02–1.05× |
| D | 4b | 8 | 6 | 0.069 | 4.140 | 4.378 | 1.01× | 0.93–1.12× |
| D | 4b | 16 | 6 | 0.118 | 8.245 | 7.183 | 0.91× | 0.82–0.92× |
| D | 4b | 32 | 6 | 0.142 | 10.501 | 7.075 | 0.67× | 0.66–0.69× |
| D | 4c | 4 | 6 | 0.120 | 3.217 | 11.886 | 3.72× | 3.40–4.49× |
| D | 4c | 8 | 6 | 0.257 | 7.124 | 21.276 | 2.98× | 2.73–3.16× |
| D | 4c | 16 | 6 | 0.401 | 11.099 | 30.086 | 2.61× | 2.21–2.86× |
| D | 4c | 32 | 6 | 0.335 | 20.332 | 33.145 | 1.61× | 1.54–1.73× |

Median of five warmed, rotated trials per engine on the same float64 case. The IQR in the raw file is within-case dispersion. Intervals resample case-level ratios and are descriptive with six cases. End-to-end includes encoding, all recurrence and decoding. Traced peak includes input preparation and may omit native workspace.

0 recorded trace mismatch cases. Dead ends remain in denominators. Results concern synthetic scenarios only.

Reproduce with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -c "from bp_wsp.mlp_evaluation import run; run()"`.
