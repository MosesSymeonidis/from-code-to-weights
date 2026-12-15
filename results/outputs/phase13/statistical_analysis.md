# Paired Xeon/T4 measurements

At 16×16 the ten cohorts each supply 512 distinct conflict graphs. Smaller batches use prefixes of the same cohort. Each ordered batch and boundary supplies five paired rounds, with shuffled engine/boundary order. Each reference call executes scenarios sequentially. The table gives the median of the ten within-cohort median paired ratios. Percentile limits resample ten cohorts with replacement 10,000 times (seed 130513). Ratios above one favor the circuit. Latency percentiles pool actual rounds. Throughput divides batch size by median latency. Comparisons across batch sizes share inputs.

| Batch | Boundary | Python median ms | Circuit median / p95 ms | Scenarios/s | Paired ratio [95% interval] |
|---:|---|---:|---:|---:|---:|
| 1 | Prepared | 0.065 | 4.147 / 4.593 | 241 | 0.016 [0.015, 0.017] |
| 8 | Prepared | 0.420 | 4.222 / 4.492 | 1895 | 0.099 [0.095, 0.102] |
| 32 | Prepared | 1.579 | 4.242 / 4.396 | 7544 | 0.372 [0.369, 0.378] |
| 128 | Prepared | 6.331 | 4.545 / 5.148 | 28165 | 1.408 [1.396, 1.425] |
| 512 | Prepared | 25.057 | 4.417 / 5.021 | 115914 | 5.736 [5.687, 5.822] |
| 1 | Raw to host final | 0.070 | 4.637 / 5.467 | 216 | 0.015 [0.015, 0.016] |
| 8 | Raw to host final | 0.422 | 5.029 / 5.506 | 1591 | 0.083 [0.082, 0.085] |
| 32 | Raw to host final | 1.595 | 6.157 / 6.696 | 5197 | 0.261 [0.258, 0.262] |
| 128 | Raw to host final | 6.604 | 11.686 / 13.726 | 10953 | 0.569 [0.555, 0.575] |
| 512 | Raw to host final | 25.838 | 30.254 / 34.752 | 16923 | 0.853 [0.844, 0.856] |

Other cells are descriptive. Two timing rounds on a single batch characterize that batch only. The NumPy single-instance checks use two cases and two rounds each. Challenge batches beyond the first eight are timed in a separate descriptive pass. The fixed challenge quotas do not estimate deployment frequencies. No simultaneous or multiple-comparison confidence claim is made.

Prepared execution compares a resident device state with a native host state. Python constructs its initial immutable state inside its execution driver. GPU initial registers are prepared before timing. Raw execution charges each implementation for constructing its representation and returning the same canonical assignment, progress, terminal status and host balances. Python already produces native host state. Compiled CUDA includes encoding, packing, upload, synchronized recurrent execution, readback and final decoding. Peak CUDA bytes are process allocator peaks including other live buffers. Separate traced NumPy peaks are in host_memory.jsonl. Missing stage entries identify inapplicable or uninstrumented stages. Medians of stages need not add to median total.

Correctness checks and initial graph specialization precede timing. Gate durations in checks.jsonl include verification and any first-use compilation. An existing Inductor cache was reused, so these durations cannot identify cold compilation latency. Neither compilation nor trace validation enters reported warm latencies.
