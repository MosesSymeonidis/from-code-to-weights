# Phase 5 scientific evaluation

1000 registered scenarios, tested with three frozen architectures and two supported precisions. 30 separately seeded smoke evaluations. 0 recurrent mismatch cases. Each architecture has its own projected problem and native reference.

## Correctness and completion

| Architecture | Precision | Completed / tested | Exact transitions | Final agreement | Dead-end agreement | Terminal agreement | Violating transitions |
|---|---|---:|---:|---:|---:|---:|---:|
| 4a | float64 | 850/1000 | 13368/13368 | 1000/1000 | 1000/1000 | 1000/1000 | 0/13368 |
| 4a | float32 | 850/1000 | 13368/13368 | 1000/1000 | 1000/1000 | 1000/1000 | 0/13368 |
| 4b | float64 | 709/1000 | 11966/11966 | 1000/1000 | 1000/1000 | 1000/1000 | 0/11966 |
| 4b | float32 | 709/1000 | 11966/11966 | 1000/1000 | 1000/1000 | 1000/1000 | 0/11966 |
| 4c | float64 | 605/1000 | 10539/10539 | 1000/1000 | 1000/1000 | 1000/1000 | 0/10539 |
| 4c | float32 | 605/1000 | 10539/10539 | 1000/1000 | 1000/1000 | 1000/1000 | 0/10539 |

The 4A projection tests conflict-only first fit. The 4B projection adds CPU and memory. 4C adds eligibility, directed cost availability, two-direction aggregation and activation-aware selection. Aggregate transition agreement includes the 4C per-host diagnostics.

| 4C category | 4 workloads | 8 workloads | 16 workloads | 32 workloads |
|---|---:|---:|---:|---:|
| A | 50/50 | 50/50 | 50/50 | 50/50 |
| B | 43/50 | 29/50 | 14/50 | 3/50 |
| C | 48/50 | 38/50 | 21/50 | 9/50 |
| D | 46/50 | 35/50 | 18/50 | 4/50 |
| E | 34/50 | 23/50 | 20/50 | 20/50 |

Breakdowns for all 120 architecture, precision, category and size cells are in correctness_by_condition.csv. The instance is the experimental unit. Steps, precisions and projections share inputs. The 32-workload maximum-cost fixture exercises 434 incremental units, and the unsupported float16 probe reproduces a host-selection error. Cast priorities −2113 and −2111 to float16 and both round to −2112. Argmax then returns the first host. The inherited host-blocker attention also has a half-unit margin that can vanish in float16.

## Feasibility of the previous 32-workload cases

| Condition | Witness found | Proven infeasible | Unknown | Greedy complete |
|---|---:|---:|---:|---:|
| original | 0 | 24 | 0 | 0 |
| allow_missing_for_diagnosis | 0 | 24 | 0 | 0 |
| remove_resource_pressure | 9 | 11 | 4 | 8 |
| remove_conflicts | 0 | 24 | 0 | 0 |
| activation_zero | 0 | 24 | 0 | 0 |
| activation_16 | 0 | 24 | 0 | 0 |

Confirmed original infeasibility resolved by one relaxation: {'remove_resource_pressure': 9}. Activation-only changes in completion status: {}.

Original infeasibility certificates by reason are {'aggregate capacity': 24}. A search witness in an original dead-end case establishes an avoidable failure. A feasible relaxed case paired with a proven-infeasible original isolates an obstructing constraint family. A relaxation of an unknown case cannot establish causality. The missing-cost relaxation is a counterfactual that makes all absent directions available with hypothetical zero costs. It changes both feasibility and the greedy score landscape. Activation changes choices only. No counterfactual values enter the main benchmark or empirical evidence.

## Optimization quality

| Method | Valid completions / attempts | Valid with exact optimum | Median relative gap |
|---|---:|---:|---:|
| exact | 328/500 | 328 | 0.00% |
| ffd | 423/500 | 307 | 0.00% |
| random | 452/500 | 327 | 20.00% |
| greedy | 421/500 | 303 | 0.00% |
| native | 396/500 | 287 | 0.00% |
| circuit | 396/500 | 287 | 0.00% |
| multistart16 | 451/500 | 327 | 0.00% |

Every solver receives the same weighted problem and activation term. The multistart heuristic tries the registered order, a conflict-degree and demand order, and 14 seeded permutations. It returns the best complete output. Random placement uses the Phase 3 valid-action restart baseline. Gaps are conditional on valid completions and proven optima with denominator max(1, |optimum|). Compare completion counts before interpreting conditional gap differences. OR-Tools was unavailable locally. The exact enumeration bound is 100,000 nominal assignments.

## Paired CPU timing

| Architecture | N | Case pairs | Python median µs | Circuit median µs | Paired slowdown | Bootstrap 95% interval | Circuit peak traced bytes |
|---|---:|---:|---:|---:|---:|---|---:|
| 4a | 4 | 6 | 19.3 | 1131.6 | 59.0× | 56.6–60.0× | 9612 |
| 4a | 8 | 6 | 31.5 | 2345.6 | 73.8× | 71.9–75.0× | 22280 |
| 4a | 16 | 6 | 61.6 | 5303.0 | 86.4× | 83.1–89.2× | 75976 |
| 4a | 32 | 6 | 149.6 | 15564.8 | 102.8× | 101.1–105.1× | 384888 |
| 4b | 4 | 6 | 28.5 | 1836.8 | 64.1× | 62.1–66.7× | 10412 |
| 4b | 8 | 6 | 49.1 | 3762.4 | 74.9× | 67.4–78.0× | 22824 |
| 4b | 16 | 6 | 95.1 | 7905.2 | 82.7× | 80.1–84.9× | 76520 |
| 4b | 32 | 6 | 224.3 | 21103.9 | 91.7× | 88.9–95.6× | 385432 |
| 4c | 4 | 6 | 104.2 | 2921.4 | 27.4× | 26.5–35.4× | 25196 |
| 4c | 8 | 6 | 219.5 | 6733.5 | 30.4× | 22.4–34.6× | 88916 |
| 4c | 16 | 6 | 471.5 | 15042.5 | 31.9× | 29.9–34.1× | 333940 |
| 4c | 32 | 6 | 1227.8 | 51928.8 | 41.2× | 38.3–48.6× | 1192144 |

Five warmed alternating repetitions per implementation. The interval resamples the six independent instance pairs, using case medians. With six case pairs these intervals are descriptive and sensitive to the selected cases. The CSV reports within-case timing IQR, encoding, compute, decoding and validation. End-to-end excludes external validation.

## Paired policy ablations

| Factor | Level | Completed / paired cases |
|---|---:|---:|
| activation | 0 | 17/32 |
| activation | 8 | 17/32 |
| activation | 16 | 17/32 |
| coverage | 0 | 6/32 |
| coverage | 50 | 9/32 |
| coverage | 100 | 19/32 |

Ablations use the native weighted policy. Availability is a nested, per-direction random mask over one synthetic cost table per case. Activation objectives differ across penalty levels, so compare completions rather than absolute objective values. The architecture projection ablation changes the permissible placements and objective. Use the category A timing subset for comparisons under compatible constraints.

## Decision

CONDITIONAL GO for Phase 6 as a bounded synthetic algorithmic study. The experiment supports execution fidelity on the registered domain. Greedy effectiveness depends on the scenario. The CPU comparison provides no deployment-efficiency advantage. No empirical BenchPilot weights or measured energy were admitted. A systems claim needs aligned repeated observations, a stronger deployment baseline, held-out placement ground truth and a resource or energy benefit measured on target hardware.
