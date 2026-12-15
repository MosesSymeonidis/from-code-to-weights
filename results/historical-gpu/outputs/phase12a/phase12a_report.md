# Phase 12A — Model selection and encoding optimization on NVIDIA T4

On the exact Phase 12 audit batch, the original encode/pack/upload pipeline took 148.058 ms and the selected vectorized pipeline took 84.969 ms (1.74×). Total latency changed from 156.892 to 93.819 ms. The lowest total among ablations was cum7 at 80.491 ms.

Exploratory matrix observations (three repeats per scaling cell). Conflict prepared first favored pruned-A at batch 120. Conflict end to end first favored pruned-A at batch 512. Capacity prepared first favored B-S2-1 at batch 256. Weighted prepared first favored C-range-1 at batch 120.

## Scope and timing boundaries

The same fixed-order scenarios are used within each policy. Original-adapter timing and paired encoder contrasts use batches 1 and 8. The larger grid measures optimized paths. Raw inputs are in-memory scenario dictionaries with lists of observed directional terms. Each CUDA run loads frozen weights and the Phase 11 recurrence. Compiled float32 is the primary performance backend. TF32 and Triton CUDA graphs are disabled. The saved log headers identify the batch size, tile, NumPy/PyTorch versions, model fingerprint and fixture hash. The conventional paths use the unchanged sequential C transition and native single-threaded Python. Native Python is timed on the small paired and baseline cells. The expanded scale comparisons retain the two C packers. The optimized C path converts raw COO records into packed arrays with NumPy scatter.

Prepared timing starts with native ready-to-execute representations and initial state. Raw-to-final timing starts before host encoding and ends after synchronized execution, device readback, and canonical host decoding. The full-trace contract adds a snapshot for each tick and an extra absorbing tick, with both paths returning the same state tuples. Correctness, compilation, and warmups precede steady-state timing. Small paired cells use five repeats and two warmups, the ablation uses eight repeats, and scaling cells use three repeats and one warmup after a correctness replay. Per-repeat order is randomized within each cell. Throughput is instances divided by median batch wall time. C does not launch accelerator transfers. CUDA synchronizes after input transfer, recurrence and output readback. CPU output trace assembly is charged inside output decoding. GPU capture preserves per-tick recurrent tensors until decode.

## Correctness and coverage

The archived checks record 621 passing independent or extended rows and 9 failing rows, including the expected out-of-range barrier witnesses. Full traces compare placement, pointer, terminal status and resource balances. Each measured configuration also runs its specific mode's oracle gate. The encoder reads the supplied workload order as its recurrent address sequence. The oracle is used by the gate and is outside inference and packing. Eight independent scenarios per policy and shape are used for the in-domain gates, with separate timing seeds. Frozen model files and the exported payload are checked by SHA-256.

There are **5,828 raw timings** and **1,492 summarized cells**. The optimized synthesized sweep reaches every requested batch point for each policy and infrastructure size. 7 runtime error records were preserved. The aborted pilot exposed a Dynamo wrapper incompatibility. The corrected baseline captures weight banks outside the graph and normalizes the native Python balance tuple, while retaining the frozen recurrence and C transition. The optimized matrix has 594 of 594 requested neural model, size, batch and boundary cells. [Exact matrix coverage](matrix_coverage.json). [Model selection](model_selection.md) · [Correctness](correctness_results.csv) · [Raw records](remote/).

## Model comparisons (RQ1–RQ3, RQ6)

C1-3's historical CPU timing was a per-trial micro-timing. Its bank differs from C-range-1 only in the finite veto coefficient, 512 versus 435, so both execute the same ranking topology. At 32×32 the small batch-one and batch-eight contrasts reverse order, and the original-adapter batch-eight run is also slower for C1-3. The recorded timings give no consistent C1-3 advantage. Prepared medians on the paired scenarios follow.

| Shape per axis | Batch | C1-3 ms | C-range-1 ms | Smaller median |
| --- | --- | --- | --- | --- |
| 16 | 1 | 4.478 | 4.456 | C-range-1 |
| 16 | 8 | 4.906 | 4.781 | C-range-1 |
| 32 | 1 | 8.743 | 8.552 | C-range-1 |
| 32 | 8 | 9.404 | 9.490 | C1-3 |

The best measured optimized synthesized models at 32×32 and batch eight are:

| Policy | Boundary | Model | Median ms |
| --- | --- | --- | --- |
| Conflict | Prepared | pruned-A | 8.172 |
| Conflict | End to end | pruned-A | 9.883 |
| Capacity | Prepared | B-S2-1 | 8.624 |
| Capacity | End to end | B-S2-1 | 11.853 |
| Weighted | Prepared | C3-1 | 9.136 |
| Weighted | End to end | C-range-1 | 94.725 |

Original versus optimized latency for the primary policy representatives:

| Policy | Circuit | Boundary | Original ms | Optimized ms | Best sequential C ms | C adapter |
| --- | --- | --- | --- | --- | --- | --- |
| Conflict | pruned-A | Prepared | 8.011 | 8.172 | 0.599 | original |
| Conflict | pruned-A | End to end | 9.907 | 9.883 | 1.524 | optimized |
| Conflict | pruned-A | Full trace | 14.868 | 14.930 | 3.512 | optimized |
| Capacity | B-S2-1 | Prepared | 8.649 | 8.624 | 0.459 | original |
| Capacity | B-S2-1 | End to end | 15.379 | 11.853 | 1.455 | optimized |
| Capacity | B-S2-1 | Full trace | 20.913 | 16.899 | 3.386 | optimized |
| Weighted | C-range-1 | Prepared | 9.253 | 9.490 | 0.656 | optimized |
| Weighted | C-range-1 | End to end | 161.561 | 94.725 | 47.738 | original |
| Weighted | C-range-1 | Full trace | 164.955 | 100.263 | 50.479 | original |

Paired end-to-end architectural order at 32×32, batch eight, from fastest to slowest:

| Policy | Original encoders | Batched NumPy encoders |
| --- | --- | --- |
| Conflict | pruned-A → mlp → attention | pruned-A → mlp → attention |
| Capacity | B-S2-1 → mlp → attention | B-S2-1 → mlp → attention |
| Weighted | C1-3 → C3-1 → C-range-1 → mlp → attention | C-range-1 → C3-1 → C1-3 → mlp → attention |

In the paired 32×32 batch-eight cells, the optimized encoder changes the ordering of the three weighted synthesized banks by small margins. The synthesized families retain the shortest medians in that cell. The encoder is outside prepared execution, so a change in prepared ranking cannot be attributed to faster encoding. End-to-end rankings include the architecture-specific register representation, packing, upload, compute and readout. [All model comparison cells](model_comparison.csv).

## Encoding costs (RQ4–RQ5, RQ9)

Weighted 32×32 at batch eight. The three synthesized weighted models share their original input adapter. The manual adapters build different layouts from the same scenarios.

| Model | Original encode ms | Original pack ms | Optimized encode ms | Optimized pack ms |
| --- | --- | --- | --- | --- |
| C-range-1 | 142.691 | 0.955 | 83.535 | 0.190 |
| C1-3 | 144.396 | 1.096 | 84.310 | 0.176 |
| C3-1 | 143.783 | 1.215 | 83.617 | 0.186 |
| attention | 574.149 | 2.660 | 83.920 | 0.160 |
| mlp | 354.575 | 2.615 | 81.804 | 0.191 |

See [encoding profile](encoding_profile.md) and [ablation](optimization_ablation.csv) for the independent and cumulative O1–O7 treatments. The costly Python interference scatter is an implementation artifact of the original adapter. The frozen circuits still require distinct dense directed data and masks, and both raw conversion from record lists and tensor materialization remain real costs. Optimization preserves all initial registers and measured transitions. The standard optimized option uses batched NumPy construction with fewer copies and shape-only caching. The weighted synthesized scale study also evaluates the faster GPU-scatter alternative separately where recorded. No result assumes that pinned transfer or GPU scatter is always helpful.

## Memory at 32×32, batch eight

| Policy | Model | Encoder | Tracked host adapter peak MiB | GPU process allocation peak MiB | GPU increment above starting allocation MiB |
| --- | --- | --- | --- | --- | --- |
| Conflict | attention | original | 0.750 | 9.977 | 1.693 |
| Conflict | attention | optimized | 0.476 | 9.977 | 1.693 |
| Conflict | mlp | original | 0.128 | 8.499 | 0.216 |
| Conflict | mlp | optimized | 0.361 | 8.499 | 0.216 |
| Capacity | attention | original | 0.422 | 10.532 | 1.711 |
| Capacity | attention | optimized | 0.476 | 10.532 | 1.711 |
| Capacity | mlp | original | 0.125 | 9.035 | 0.214 |
| Capacity | mlp | optimized | 0.361 | 9.035 | 0.214 |
| Weighted | attention | original | 15.743 | 25.815 | 17.471 |
| Weighted | attention | optimized | 13.890 | 25.815 | 17.471 |
| Weighted | mlp | original | 15.414 | 16.592 | 8.248 |
| Weighted | mlp | optimized | 16.340 | 16.592 | 8.248 |
| Weighted | C3-1 | original | 4.223 | 12.579 | 4.234 |
| Weighted | C3-1 | optimized | 12.693 | 12.579 | 4.234 |
| Conflict | pruned-A | original | 0.142 | 8.479 | 0.196 |
| Conflict | pruned-A | optimized | 0.132 | 8.479 | 0.196 |
| Capacity | B-S2-1 | original | 8.806 | 13.055 | 4.234 |
| Capacity | B-S2-1 | optimized | 4.167 | 13.055 | 4.234 |
| Weighted | C-range-1 | original | 4.222 | 12.579 | 4.234 |
| Weighted | C-range-1 | optimized | 12.693 | 12.579 | 4.234 |
| Weighted | C1-3 | original | 4.223 | 12.579 | 4.234 |
| Weighted | C1-3 | optimized | 12.693 | 12.579 | 4.234 |

The isolated host probe measures tracked allocations only. CUDA allocation peaks include tensors already resident in the process. The raw timing records additionally carry process peak RSS.

## Fair CPU/CUDA comparison (RQ7–RQ8)

| Exact audit boundary | Model | Encoder | CUDA ms | C ms | Faster C adapter | C/CUDA ratio |
| --- | --- | --- | --- | --- | --- | --- |
| End to end | C-range-1 | O7 | 79.438 | 46.806 | original | 0.589 |
| End to end | C-range-1 | optimized | 93.567 | 46.806 | original | 0.500 |
| End to end | C1-3 | O7 | 79.724 | 46.806 | original | 0.587 |
| End to end | C1-3 | optimized | 92.360 | 46.806 | original | 0.507 |
| End to end | C3-1 | O7 | 80.579 | 46.806 | original | 0.581 |
| End to end | C3-1 | optimized | 91.925 | 46.806 | original | 0.509 |
| Prepared | C-range-1 | O7 | 8.296 | 0.587 | original | 0.071 |
| Prepared | C-range-1 | optimized | 8.342 | 0.587 | original | 0.070 |
| Prepared | C1-3 | O7 | 8.318 | 0.587 | original | 0.071 |
| Prepared | C1-3 | optimized | 8.295 | 0.587 | original | 0.071 |
| Prepared | C3-1 | O7 | 8.498 | 0.587 | original | 0.069 |
| Prepared | C3-1 | optimized | 8.340 | 0.587 | original | 0.070 |
| Full trace | C-range-1 | O7 | 85.341 | 49.205 | original | 0.577 |
| Full trace | C-range-1 | optimized | 97.989 | 49.205 | original | 0.502 |
| Full trace | C1-3 | O7 | 85.194 | 49.205 | original | 0.578 |
| Full trace | C1-3 | optimized | 98.608 | 49.205 | original | 0.499 |
| Full trace | C3-1 | O7 | 85.643 | 49.205 | original | 0.575 |
| Full trace | C3-1 | optimized | 96.941 | 49.205 | original | 0.508 |

No synthesized CUDA configuration led sequential C at the full-trace boundary in the exploratory sweep.

[Full crossover analysis](crossover_analysis.md) identifies the exact shape, batch, model, and boundary where the faster implementation changes, if measured. The prepared boundary excludes encoding and I/O. The raw comparison charges every mandatory stage. Faster encoding alone cannot remove the recurrent dispatch, output handling, or data movement costs. Results apply to sequential C on the measured Xeon and CUDA on the T4. The repeated eight-case batches estimate throughput on this cohort and do not increase the number of independent scenarios.

In the three-repeat weighted 32×32 batch-512 cell, C-range-1 with O7 took 4.96 s end to end versus 3.28 s for the faster C adapter. CUDA's host encoding used 4.32 s and its synchronized upload and dense construction used 0.62 s. Neural execution used 9.2 ms.

[Prepared results](prepared_input_results.csv) · [End-to-end results](end_to_end_results.csv) · [Full-trace results](full_trace_results.csv) · [Reproduction](README.md).

## Focused paired confirmation

Pruned-A at 16×16 and batch 512 measured 1.474× (95% CI 1.461–1.495) for end to end, with p95 31.76 ms on CUDA and 43.84 ms on C. Pruned-A at 16×16 and batch 512 measured 4.526× (95% CI 4.417–4.631) for prepared, with p95 4.95 ms on CUDA and 21.66 ms on C.

[Confirmation report](confirmation.md) · [Figure](confirmed_crossover.pdf)
