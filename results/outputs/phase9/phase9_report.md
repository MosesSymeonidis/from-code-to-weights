# Phase 9 scalability results

The original Phase 4C coefficients support **33 workloads and 32 hosts** uniformly under the original discrete resource and pair-cost contract after widening the external token axes. The public encoder still accepts at most **32×32**. A 34-workload, two-host fixture exposes a weighted priority overflow in both float32 and float64. A two-workload, 33-host fixture shows a corrupted squared-host channel even though the final decoded placement matches. Phase 4A and 4B use the same host-square gate. With at most 32 hosts, their workload axes reached 128 in this experiment.

## Correctness and termination

Each cell counts exact transitions out of oracle transitions across six seeded scenarios and both dtypes. A means original API, B means widened token axes with the original coefficients, and C means separately reprogrammed coefficients. All oversized Type A cases were rejected at encoding. The dedicated adversarial counterexamples are recorded separately. Exactness includes pointer, status, assignment, squared assignment, balances where applicable and all five Phase 4C host diagnostics. A missed step after an early neural stop contributes to the oracle denominator.

| Workloads × hosts | Conflict-aware | Capacity-aware | Interference-aware |
|---|---:|---:|---:|
| 32×32 | A 384/384 / C 384/384 | A 372/372 / C 374/374 | A 354/354 / C 354/354 |
| 33×32 | B 396/396 | B 374/374 | B 364/364 |
| 64×16 | B 768/768 / C 768/768 | B 672/672 / C 664/664 | B 578/580 / C 552/552 |
| 64×64 | B 768/768 / C 768/768 | B 680/744 / C 740/740 | B 536/706 / C 706/706 |
| 128×32 | B 1,536/1,536 / C 1,536/1,536 | B 1,332/1,332 / C 1,330/1,330 | B 1,036/1,038 / C 1,076/1,076 |
| 128×128 | B 1,536/1,536 / C 1,536/1,536 | B 1,186/1,470 / C 1,468/1,468 | B 816/1,410 / C 1,410/1,410 |

The Type C seeded tests included 150 runs with independently validated feasibility witnesses. Of those, 142 completed and 8 agreed with a native greedy dead end. Across all seeded Type C runs, 28 matched native dead ends and 0 decoded steps violated constraints. Feasibility witnesses and greedy completion measure different things. The resource case can be infeasible under its capacity projection, and the two-workload dead-end fixture has an explicit alternative valid placement.

The fixed rejection and host priority constants explain the large-input failures in exact arithmetic. Float32 and float64 cover the designed 128×128 envelope for Type C. Float16 remains unsupported and rounds distinct priorities and half-unit conflict bonuses into ties. An additional float32 rank lookup probe illustrates the loss of the unit margin at much larger IDs. No result establishes unbounded scaling. The optional 256-workload experiment was omitted after evaluating all prescribed sizes.

## CPU time and memory

Timing uses one unconstrained fixture for each size and variant, three warmed repeats, float64, and single-threaded BLAS. The seeded correctness sweep uses one instance per category and size, and the dtype runs reuse each instance. Peak allocation was traced in a separate run. Failed traces do not contribute to speed comparisons. Values are specific to these inputs and the recorded CPU/runtime environment.

| Size | Variant | Neural time | Native time | Ratio | Neural peak | Encoded state |
|---|---|---:|---:|---:|---:|---:|
| 32×32 | A | 161.0 ms | 2.99 ms | 53.9× | 6.75 MiB | 1.11 MiB |
| 33×32 | B | 180.6 ms | 3.61 ms | 50.0× | 7.17 MiB | 1.18 MiB |
| 64×16 | B | 756.3 ms | 4.47 ms | 169.1× | 13.71 MiB | 2.34 MiB |
| 64×64 | B | 2,474.9 ms | 12.88 ms | 192.1× | 52.78 MiB | 8.42 MiB |
| 128×32 | B | 11,053.5 ms | 20.52 ms | 538.8× | 106.56 MiB | 17.36 MiB |
| 128×128 | B | 45,152.5 ms | 54.38 ms | 830.3× | 418.86 MiB | 65.64 MiB |
| 32×32 | C | 235.0 ms | 3.81 ms | 61.6× | 6.75 MiB | 1.11 MiB |
| 64×16 | C | 1,021.8 ms | 4.82 ms | 212.1× | 13.71 MiB | 2.34 MiB |
| 64×64 | C | 2,997.6 ms | 13.63 ms | 219.9× | 52.78 MiB | 8.42 MiB |
| 128×32 | C | 10,877.3 ms | 24.85 ms | 437.7× | 106.56 MiB | 17.36 MiB |
| 128×128 | C | 46,702.6 ms | 52.74 ms | 885.5× | 418.86 MiB | 65.64 MiB |

The 128×128 Type C interference circuit used 885.5× native time versus 53.9× at 32×32 under Type A. The dense peer score bank grows as N³ per recurrence. Host-dependent conflict and interference work grows as MN². At the matched 32×32 baseline the padded MLP took 56.1 ms and peaked at 2.78 MiB. Its original 32-slot reductions and rival matrix reject wider axes. Attention can reuse its projection matrices more flexibly, while the measured dense evaluator continues to incur substantial CPU and memory overhead.

## Manuscript recommendation

Include Phase 9 as a bounded scalability result. Report the unchanged-weight generalization at 33×32 and on restricted larger instances together with the 34-workload priority and 33-host square counterexamples. Present exact execution at 128×128 as evidence that the programming method can be applied at a larger fixed domain. Report the Type C hashes and coefficient changes alongside the unchanged-weight results. These data strengthen the claim about expressivity and expose the current evaluator's CPU cost. They support no efficiency extrapolation beyond the tested configurations.

Reproduce from the project root with `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python outputs/phase9/run_phase9.py original`, then run the same command with `reprogrammed` and execute `outputs/phase9/summarize_phase9.py` with `PYTHONPATH=src`. See the archived seed manifests, model hashes, precision probes and regression log.
