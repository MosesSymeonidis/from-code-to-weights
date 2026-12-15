# Phase 4B results

Python 3.10.12, NumPy 1.26.4, x86_64. OPENBLAS_NUM_THREADS=1.
CPU Intel(R) Core(TM) i7-8665U CPU @ 1.90GHz.
float64 has 433 fixed coefficients and zero trainable parameters. Canonical SHA-256 `7aab45fc9f3e791f671690671b222cc2ed3971df92037ac235487bf03bae7971`.
float32 has 433 fixed coefficients and zero trainable parameters. Canonical SHA-256 `7aab45fc9f3e791f671690671b222cc2ed3971df92037ac235487bf03bae7971`.

| Split | Precision | Workloads | Cases | Exact transitions | Final matches | Valid complete | Dead ends | Termination matches | Violating steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| correctness | float64 | 2 | 66 | 108/108 | 66 | 21 | 45 | 66 | 0 |
| correctness | float64 | 4 | 16 | 51/51 | 16 | 11 | 5 | 16 | 0 |
| correctness | float64 | 6 | 16 | 87/87 | 16 | 9 | 7 | 16 | 0 |
| correctness | float64 | 8 | 16 | 98/98 | 16 | 10 | 6 | 16 | 0 |
| correctness | float32 | 2 | 66 | 108/108 | 66 | 21 | 45 | 66 | 0 |
| correctness | float32 | 4 | 16 | 51/51 | 16 | 11 | 5 | 16 | 0 |
| correctness | float32 | 6 | 16 | 87/87 | 16 | 9 | 7 | 16 | 0 |
| correctness | float32 | 8 | 16 | 98/98 | 16 | 10 | 6 | 16 | 0 |
| generalization | float64 | 4 | 32 | 111/111 | 32 | 18 | 14 | 32 | 0 |
| generalization | float64 | 8 | 32 | 196/196 | 32 | 12 | 20 | 32 | 0 |
| generalization | float64 | 16 | 32 | 351/351 | 32 | 13 | 19 | 32 | 0 |
| generalization | float64 | 32 | 32 | 709/709 | 32 | 14 | 18 | 32 | 0 |
| generalization | float32 | 4 | 32 | 111/111 | 32 | 18 | 14 | 32 | 0 |
| generalization | float32 | 8 | 32 | 196/196 | 32 | 12 | 20 | 32 | 0 |
| generalization | float32 | 16 | 32 | 351/351 | 32 | 13 | 19 | 32 | 0 |
| generalization | float32 | 32 | 32 | 709/709 | 32 | 14 | 18 | 32 | 0 |

Scalar primitives and the joint eligibility gate were checked against independent integer oracles. Each held-out size uses 32 seeded instances, with simulator-based conflicts, shuffled orders, varying host counts and resource constraints. Development seeds and the held-out seeds are disjoint.

| N | Python capacity median µs | 4B capacity median µs | 4B/4A neutral compute per step | 4A neutral peak bytes | 4B neutral peak bytes | Python capacity peak bytes | 4B capacity peak bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 11.4 | 1269.5 | 1.62× | 9032 | 10056 | 1208 | 9852 |
| 8 | 29.8 | 2817.0 | 1.59× | 22456 | 23488 | 1456 | 22748 |
| 16 | 30.9 | 3156.0 | 1.51× | 76720 | 77132 | 1412 | 76384 |
| 32 | 50.8 | 5076.5 | 1.40× | 384456 | 386016 | 1820 | 385344 |

Five repetitions per timing row, six matched cases per size. The CSV separates encoding, computation, decoding and validation. End-to-end time includes encoding and decoding. Validation is measured separately. Tracemalloc measures peak tracked allocations in a separate run and may omit native workspace. The neutral runs give Phase 4A and 4B identical semantics and step counts. Under capacity limits, Phase 4A provides a conflict-only comparison and can violate resource constraints.

CONDITIONAL GO for Phase 4C. The tested integer construction is exact. Directional weighted costs would require a separately justified numeric domain and treatment of unknown costs. The Phase 1 Storm candidates do not supply validated weights.

Reproduce with `OPENBLAS_NUM_THREADS=1 python -m bp_wsp verify-phase4b`.
