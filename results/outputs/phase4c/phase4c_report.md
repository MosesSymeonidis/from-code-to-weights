# Phase 4C results

CPU Intel(R) Core(TM) i7-8665U CPU @ 1.90GHz. Python 3.10.12, NumPy 1.26.4. OPENBLAS_NUM_THREADS=1.
622 fixed coefficients, zero trainable parameters, up from 433 in 4B and 314 in 4A.
Canonical weight SHA-256 `67f379bfb59507958ef920733a032900bc884b9d2c067907a72ca71ea2f06180`. The same values were verified in both dtypes.

| Split | Precision | Workloads | Cases | Exact transitions | Final matches | Valid completions | Dead ends | Violations |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| correctness | float64 | 4 | 24 | 86/86 | 24 | 13 | 11 | 0 |
| correctness | float64 | 6 | 12 | 63/63 | 12 | 7 | 5 | 0 |
| correctness | float64 | 8 | 12 | 82/82 | 12 | 5 | 7 | 0 |
| correctness | float64 | 32 | 1 | 32/32 | 1 | 1 | 0 | 0 |
| correctness | float32 | 4 | 24 | 86/86 | 24 | 13 | 11 | 0 |
| correctness | float32 | 6 | 12 | 63/63 | 12 | 7 | 5 | 0 |
| correctness | float32 | 8 | 12 | 82/82 | 12 | 5 | 7 | 0 |
| correctness | float32 | 32 | 1 | 32/32 | 1 | 1 | 0 | 0 |
| generalization | float64 | 4 | 24 | 94/94 | 24 | 17 | 7 | 0 |
| generalization | float64 | 8 | 24 | 157/157 | 24 | 10 | 14 | 0 |
| generalization | float64 | 16 | 24 | 213/213 | 24 | 2 | 22 | 0 |
| generalization | float64 | 32 | 24 | 223/223 | 24 | 0 | 24 | 0 |
| generalization | float32 | 4 | 24 | 94/94 | 24 | 17 | 7 | 0 |
| generalization | float32 | 8 | 24 | 157/157 | 24 | 10 | 14 | 0 |
| generalization | float32 | 16 | 24 | 213/213 | 24 | 2 | 22 | 0 |
| generalization | float32 | 32 | 24 | 223/223 | 24 | 0 | 24 | 0 |

39 completed greedy placements had an exact objective for comparison. 30 matched the optimum. Mean gap was 15.04%, maximum 200.00%. The gap denominator is max(1, |optimum|). Exact enumeration retains its 100,000 assignment limit.

| Workloads | Python weighted µs | 4C weighted µs | 4B/4A neutral compute | 4C/4B neutral compute | 4C weighted state bytes | Python / 4C peak traced bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 52.2 | 2208.7 | 1.55× | 1.62× | 3744 | 1560 / 21380 |
| 8 | 97.8 | 3753.7 | 1.46× | 1.73× | 15120 | 1736 / 81148 |
| 16 | 134.6 | 5960.2 | 1.47× | 1.72× | 56464 | 1856 / 303244 |
| 32 | 164.9 | 14711.5 | 1.32× | 2.46× | 219024 | 2232 / 1085112 |

Five repeats per measurement and five matched cases per size. Runtime variability is the middle-half range in the CSV. End-to-end includes encoding and decoding. Peak memory is separately traced and may omit native workspace. Persistent token bytes include the static graph, availability and cost banks. Neutral comparisons set demands, capacities, costs and activation to zero and keep the same graph and order across all three circuits. Resource-only runs retain the weighted inputs’ demands, capacities, conflicts and order, while setting costs and activation to zero and allowing all hosts, so 4B and 4C implement the same capacity policy.

CONDITIONAL GO for Phase 5. Synthetic algorithmic evaluation is supported within the bounded domain. The validated empirical weight count is zero. An empirical evaluation needs aligned measurement windows, verifiable benchmark builds and sufficient independent observations.

Reproduce with `OPENBLAS_NUM_THREADS=1 python -m bp_wsp verify-phase4c`.
