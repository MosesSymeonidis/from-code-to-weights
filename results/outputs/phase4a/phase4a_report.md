# Phase 4A results

CPU Intel(R) Core(TM) i7-8665U CPU @ 1.90GHz. OPENBLAS_NUM_THREADS=1.
Python 3.10.12, NumPy 1.26.4, x86_64, CPU only.
Fixed coefficients 314. Weight SHA-256 `0a4e01bb6996df449ff4d489d49e4d8096819da6e843767f377d4e29b8ec9c8f`.

| Split | N | Cases | Matching steps | Final matches | Valid complete | Dead ends | Termination matches | Violating steps | Iterations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Correctness | 1 | 3 | 3/3 | 3 | 3 | 0 | 3 | 0 | 1–1 |
| Correctness | 2 | 12 | 24/24 | 12 | 10 | 2 | 12 | 0 | 2–2 |
| Correctness | 3 | 48 | 136/136 | 48 | 32 | 16 | 48 | 0 | 2–3 |
| Correctness | 4 | 396 | 1391/1391 | 396 | 214 | 182 | 396 | 0 | 2–4 |
| Correctness | 6 | 12 | 66/66 | 12 | 9 | 3 | 12 | 0 | 4–6 |
| Correctness | 8 | 12 | 91/91 | 12 | 9 | 3 | 12 | 0 | 5–8 |
| Held out | 8 | 32 | 248/248 | 32 | 27 | 5 | 32 | 0 | 5–8 |
| Held out | 16 | 32 | 420/420 | 32 | 20 | 12 | 32 | 0 | 5–16 |
| Held out | 32 | 32 | 884/884 | 32 | 20 | 12 | 32 | 0 | 9–32 |

The small exhaustive set enumerates every labeled simple graph through four workloads, 1–3 hosts and forward/reverse orders. Randomized development and held-out scenarios include shuffled orders, multiple densities, and simulator-generated graphs. Held-out seeds start above 20,000. The same constructed block is reused across both splits.

| Workloads | Native median µs | Transformer median µs | Median paired ratio | Native median traced bytes | Transformer median traced bytes |
|---:|---:|---:|---:|---:|---:|
| 8 | 14.8 | 1693.6 | 115.4× | 640 | 22060 |
| 16 | 35.0 | 3905.2 | 110.4× | 640 | 76688 |
| 32 | 99.2 | 11861.6 | 118.3× | 1560 | 384592 |

Eight held-out cases per size were timed. Each row in efficiency_results.csv uses the median of five runs on the same input. End-to-end timing includes encoding and decoding for the circuit and excludes one-time weight construction. Amortized per-iteration time includes this setup. Memory is the tracemalloc peak of a separate run and may omit native workspace and process memory.

CONDITIONAL GO for Phase 4B. The binary circuit supplies a reference for extending the construction. Capacity handling requires new exact arithmetic, mask and precision checks. The experiment uses synthetic graphs and yields no empirical placement or efficiency claim about BenchPilot.

Reproduce from the repository root with `OPENBLAS_NUM_THREADS=1 python -m bp_wsp verify-phase4a`.
