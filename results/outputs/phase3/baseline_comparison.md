# Baseline comparison

Python 3.10.12 on x86_64. Each solver received the same problem object and seed per scenario.
Timing is one untraced wall-clock run per cell. Peak memory is Python allocation peak in a separate identical run. Empty metrics indicate unavailable results.

| Solver | Feasible placements out of 10 | Small feasible with exact comparison | Mean relative gap | Worst relative gap |
|---|---:|---:|---:|---:|
| exact | 6 | 6 | 0.00% | 0.00% |
| ffd | 8 | 4 | 36.54% | 63.55% |
| greedy | 8 | 5 | 17.45% | 50.00% |
| random | 10 | 6 | 35.42% | 100.00% |

No returned placement violated the shared validator. Exact search proved the three small infeasible cases. A large infeasible case has a deliberately empty eligibility row, which the heuristics can certify directly.
Exact enumeration is capped at 100,000 nominal assignments. OR-Tools was absent from the local environment.
The five infeasible fixtures exercise a direct eligibility certificate. Greedy can also dead-end on a feasible instance. The random baseline makes up to 32 restarted valid-action walks.
Results describe these seeded cases and single-run timing. The Python allocation peak excludes native allocations and process overhead.
