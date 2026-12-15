# Interference-aware batch scaling

All measurements use Algorithm C at 32 workloads × 32 hosts. Original Python calls the frozen reference transition sequentially for each lane on the Xeon Gold 6230 host. Programmed Attention, Programmed MLP, C1-3 (S1), C-range-1 (S2) and C3-1 (S3) use the frozen compiled float32 CUDA implementation on the Tesla T4. The new run records PyTorch 2.5.1+cu124 and CUDA 12.4. The remotely staged benchmark, generator, adapters, bundle and reference sources matched the local digests. The same ordered scenarios and terminal contract apply to all implementations in each batch and cohort.

## Evidence and measurement boundaries

Batches 1 and 8 come from the Phase 13 archive. Each uses one cohort and two paired rounds. The recovery checks bind the original timing rows to the ordered scenario digests and exact gates and verify the frozen bundle, reference source, checkpoint hashes and synthesized coefficient-bank hashes. The historical Phase 11 CUDA timing includes different transfer or readout boundaries, and its conventional results may include full traces. Phase 12 uses compiled C and repeats scenarios in the larger batches. Phase 12A contains different scenario fixtures, adapter variants and manual tiling, and its confirmation uses compiled C. Those records inform the inventory and have no values in the performance matrix. Same-host results at different batch sizes may therefore come from different sessions. [Inventory](existing_data_inventory.csv) · [Per-cell provenance](measurement_provenance.csv) · [Staged source hashes](staged_sources.sha256)

The new grid uses batches 4, 16, 32, 64, 128, 256 and 512, with five independently seeded cohorts and five randomized paired rounds per cohort. Each smaller new batch is a prefix of its corresponding larger cohort. Each lane in a batch is distinct and every implementation sees the same lanes. The gate checks each trajectory and terminal state outside timing. Trace checks use small chunks to bound retained history, and untimed full-batch warm-up checks both final paths at the actual measured shape. This isolates timing from compilation, trace retention and correctness comparisons.

Prepared starts with each implementation's inputs in its native form and ends at native final state. GPU tensors and initial registers are resident. The frozen Python driver still constructs the initial immutable placement and balance tuples when it enters its algorithm loop. Raw starts from identical in-memory coordinate records and ends at the canonical decoded assignment, progress, terminal status and balances on the host. CUDA pays encoding, stacking or packing, upload, synchronized execution, readback and decoding. Python pays for constructing the native directed-cost mapping once per raw invocation. That mapping is the format read by the unchanged oracle and preserves missing versus known-zero entries. The timer excludes fixture generation, file I/O, model loading, warm-up and validation for both. The Python adapter creates one object per observed value. The frozen weighted transition also computes its in-call per-host diagnostic tuples, which the driver discards. The timer constructs the mapping once for each raw invocation, with no trace output or duplicate preparatory call inside the timed boundary. This is a cost of the frozen interchange-to-reference path and would be absent when the application already supplied native observations. The prepared boundary measures that separate case.

Cell medians and p95 summarize batch wall times. Throughput divides batch size by median wall time and describes an already assembled batch. It excludes time waiting to form that batch. The paired ratio is the median across cohorts of each cohort's median round-level Python-to-circuit ratio. For new complete cells, pointwise 95% percentile limits resample the five cohort medians 10,000 times. The two-round archive results have no interval. In particular, the recovered batch-eight Python raw rounds took 155.47 and 1,216.88 ms. The mapping stages were 126.46 and 1,188.20 ms, while recurrence took 29.00 and 28.67 ms. The 686.18 ms median is sensitive to the two-round sample and is weak evidence for a smooth raw scaling curve. Values above one favor CUDA. Timing stages are measured independently and their medians need not add to the median wall time. [All metrics](performance_metrics.csv) · [Raw timings](raw_timings.csv)

## Coverage

**84** newly measured (measured), **24** recovered (measured) of 108 requested implementation–batch–boundary cells. A reported latency requires the full planned set of paired rounds. Partial observations, if present, remain in the raw log. OOM identifies observed CUDA memory exhaustion. Unavailable means the planned measurement coverage is absent.

## Prepared execution

[Timing table](prepared_latency.csv) · [Figure 01](figures/01_prepared_latency.pdf)

| Implementation | Measured endpoints | Median ms | Instances/s | Observed winning batches | Batches with 95% lower bound > 1 |
|---|---|---|---|---|---|
| Original Python | 1 → 512 | 3.79 → 2424.23 (639.14×) | 264 → 211 | Reference | Reference |
| Programmed Attention | 1 → 512 | 132.17 → 1716.10 (12.98×) | 8 → 298 | 128, 256, 512 | 128, 256, 512 |
| Programmed MLP | 1 → 512 | 16.96 → 113.17 (6.67×) | 59 → 4,524 | 8, 16, 32, 64, 128, 256, 512 | 16, 32, 64, 128, 256, 512 |
| S1 · C1-3 | 1 → 512 | 8.76 → 9.65 (1.10×) | 114 → 53,067 | 4, 8, 16, 32, 64, 128, 256, 512 | 4, 16, 32, 64, 128, 256, 512 |
| S2 · C-range-1 | 1 → 512 | 8.95 → 9.64 (1.08×) | 112 → 53,116 | 4, 8, 16, 32, 64, 128, 256, 512 | 4, 16, 32, 64, 128, 256, 512 |
| S3 · C3-1 | 1 → 512 | 9.02 → 9.76 (1.08×) | 111 → 52,480 | 4, 8, 16, 32, 64, 128, 256, 512 | 4, 16, 32, 64, 128, 256, 512 |

Across batches with all three synthesized banks measured, the largest ratio of slowest to fastest synthesized median is **1.043×**. At batch **512**, their medians span **9.64–9.76 ms** and their throughput spans **52,480–53,116 instances/s**. S2 · C-range-1 has the smallest median at this measured batch. These descriptive ranks do not establish a causal strategy effect or statistical equivalence. At the same batch, Programmed Attention takes 1716.10 ms (178.03× the fastest synthesized median) and Programmed MLP takes 113.17 ms (11.74× the fastest synthesized median). Its paired Python/circuit ratio is **250.108× [95% interval 244.940, 264.274]**.

Across the newly measured batches up to 64, largest/smallest prepared medians within each circuit are S2 · C-range-1 1.02×, S1 · C1-3 1.03×, S3 · C3-1 1.03×, Programmed Attention 2.13×, Programmed MLP 1.02×. These ratios describe observed latency variation over the small-to-intermediate batch range.

The fixed recurrent clock exposes launch and dispatch costs at small batches. At larger batches, dense state and tensor work can increase the cost per call. Compare the endpoint growth with the change in batch size before treating prepared latency as approximately flat. The manual attention code forms larger peer and blocker intermediates, consistent with the archived operation and allocation analysis. The MLP uses padded tensors and its own rule layout. The synthesized banks share a dense weighted representation and similar recurrent costs even though S3 masks illegal rivals.

## Raw to canonical host final

[Timing table](end_to_end_latency.csv) · [Figure 02](figures/02_end_to_end_latency.pdf)

| Implementation | Measured endpoints | Median ms | Instances/s | Observed winning batches | Batches with 95% lower bound > 1 |
|---|---|---|---|---|---|
| Original Python | 1 → 512 | 16.64 → 16926.62 (1017.36×) | 60 → 30 | Reference | Reference |
| Programmed Attention | 1 → 512 | 144.29 → 7227.95 (50.09×) | 7 → 71 | 8, 16, 32, 64, 128, 256, 512 | 16, 32, 64, 128, 256, 512 |
| Programmed MLP | 1 → 512 | 27.57 → 5341.16 (193.73×) | 36 → 96 | 4, 8, 16, 32, 64, 128, 256, 512 | 4, 16, 32, 64, 128, 256, 512 |
| S1 · C1-3 | 1 → 512 | 18.62 → 5255.95 (282.20×) | 54 → 97 | 4, 8, 16, 32, 64, 128, 256, 512 | 4, 16, 32, 64, 128, 256, 512 |
| S2 · C-range-1 | 1 → 512 | 18.74 → 5255.83 (280.42×) | 53 → 97 | 4, 8, 16, 32, 64, 128, 256, 512 | 4, 16, 32, 64, 128, 256, 512 |
| S3 · C3-1 | 1 → 512 | 18.82 → 5249.94 (278.96×) | 53 → 98 | 4, 8, 16, 32, 64, 128, 256, 512 | 4, 16, 32, 64, 128, 256, 512 |

Across batches with all three synthesized banks measured, the largest ratio of slowest to fastest synthesized median is **1.021×**. At batch **512**, their medians span **5249.94–5255.95 ms** and their throughput spans **97–98 instances/s**. S3 · C3-1 has the smallest median at this measured batch. These descriptive ranks do not establish a causal strategy effect or statistical equivalence. At the same batch, Programmed Attention takes 7227.95 ms (1.38× the fastest synthesized median) and Programmed MLP takes 5341.16 ms (1.02× the fastest synthesized median). Its paired Python/circuit ratio is **3.260× [95% interval 3.070, 3.269]**.

The earliest winning batch in the table is a sampled observation. It need not be a monotonic or continuous crossover, especially across the two historical cells and the new cohorts. Raw latency reflects both the computation and the engine-specific conversion of the same raw records. A raw lead here is a property of these software paths and their common interchange format.

## Encoding, decoding, and device memory

[Throughput figure](figures/03_throughput.pdf) · [Throughput data](throughput.csv)

| Implementation | Batch | Encode ms | Pack/map ms | Upload ms | Compute ms | Readback ms | Decode ms | Peak CUDA MiB |
|---|---|---|---|---|---|---|---|---|
| Original Python | 1 | — | 12.94 | — | 3.69 | 0.00 | 0.00 | — |
| Original Python | 8 | — | 657.33 | — | 28.83 | 0.00 | 0.00 | — |
| Original Python | 512 | — | 14,970.45 | — | 2,024.04 | 0.00 | 0.00 | — |
| Programmed Attention | 1 | 9.17 | 0.06 | 0.31 | 134.48 | 0.10 | 0.17 | 13.01 |
| Programmed Attention | 8 | 78.08 | 0.18 | 1.33 | 135.16 | 0.11 | 0.31 | 46.68 |
| Programmed Attention | 512 | 5,397.95 | 3.23 | 62.72 | 1,727.60 | 0.56 | 9.78 | 2,471.54 |
| Programmed MLP | 1 | 9.14 | 0.07 | 0.38 | 17.68 | 0.09 | 0.20 | 11.85 |
| Programmed MLP | 8 | 75.92 | 0.18 | 1.25 | 23.07 | 0.12 | 0.40 | 37.46 |
| Programmed MLP | 512 | 5,139.78 | 3.24 | 58.62 | 113.31 | 0.73 | 10.09 | 1,881.20 |
| S1 · C1-3 | 1 | 9.17 | 0.09 | 0.38 | 8.77 | 0.07 | 0.14 | 11.35 |
| S1 · C1-3 | 8 | 77.43 | 0.17 | 1.34 | 9.13 | 0.09 | 0.28 | 33.44 |
| S1 · C1-3 | 512 | 5,156.69 | 3.70 | 59.76 | 9.98 | 0.65 | 10.30 | 1,624.38 |
| S2 · C-range-1 | 1 | 9.13 | 0.08 | 0.37 | 8.96 | 0.07 | 0.13 | 11.35 |
| S2 · C-range-1 | 8 | 75.87 | 0.17 | 1.35 | 8.87 | 0.10 | 0.33 | 33.44 |
| S2 · C-range-1 | 512 | 5,158.57 | 3.64 | 59.49 | 10.04 | 0.66 | 9.94 | 1,624.38 |
| S3 · C3-1 | 1 | 9.04 | 0.08 | 0.38 | 9.10 | 0.07 | 0.13 | 11.35 |
| S3 · C3-1 | 8 | 76.70 | 0.18 | 1.36 | 9.49 | 0.09 | 0.28 | 33.44 |
| S3 · C3-1 | 512 | 5,150.45 | 3.74 | 59.74 | 10.12 | 0.66 | 10.11 | 1,624.38 |

At batch 512, S3 · C3-1's paired Python/circuit ratio is **254.63× prepared** and **3.26× raw**. Figure 03 shows how this change in wall time carries through to throughput.

From batch 16 through the largest completed size, synthesized raw throughput spans **96.9–99.3 instances/s**. The raw path approaches a throughput plateau even as prepared throughput continues to rise.

At the largest measured batch (512), Python's mapping median is **14,970.45 ms** out of **16,926.62 ms** raw. The fastest observed CUDA implementation at that batch is S3 · C3-1. It spends **5,150.45 ms** encoding, **10.12 ms** computing, and **10.11 ms** decoding. Relative magnitudes use measured stage medians.

All requested cells completed with no CUDA OOM. The largest observed PyTorch allocator peak was **2.42 GiB** for Programmed Attention at batch 512 on the raw boundary.

## Figure captions

**Figure 1.** Median prepared batch latency for weighted placement at 32 workloads and 32 hosts. Native Python executes scenarios sequentially on the Xeon. Neural circuits use resident, compiled float32 execution on the T4. Axes are logarithmic.

**Figure 2.** Median time from the same raw in-memory scenario records to canonical host final states. Timings include each path's input conversion and final output costs.

**Figure 3.** Prepared and raw scheduling throughput, calculated as batch size divided by median batch latency. Near-coincident synthesis curves retain separate markers and use their measured values. In all three figures, batches 1 and 8 are from Phase 13 with two rounds on a single cohort. The remaining measured points use five paired rounds on each of five cohorts.

## Interpretation and reproducibility

Python packing is dominated by constructing the directed observation dictionary for dense coordinate inputs. GPU adapters pay for dense value and knownness banks whose footprint scales with batch size and with hosts × workloads² per lane. Decoding and transfers remain in the raw timer. The CUDA allocator statistic is a process-wide peak and includes other live buffers, including pre-staged inputs in this benchmark. It excludes memory outside the PyTorch allocator. A reported OOM is specific to the measured program, its co-resident buffers and free memory on the T4. It gives no intrinsic limit for a different tiling or implementation.

Results apply to seeded synthetic inputs, the existing execution paths and the Xeon/T4 software stack. Cross-session comparisons and two archived timing rounds limit precise inference about the small-batch region. The five new cohort intervals are pointwise. They do not quantify cross-host uncertainty or correct for inspecting many cells. The study measures decision computation and compares against the interpreted sequential Python reference. It supplies no comparison against an optimized conventional batched CPU or CUDA implementation.

Rebuild the tables and figures with `python -B build.py` and this memo with `python -B write_analysis.py` in this directory. The optional `remote_benchmark.sh` stages the exact frozen code and runs only the new sizes. The remote environment, full scenario digests, gate outcomes and raw timing observations are in the benchmark log when available.
