# Targeted investigations

## Direct PyTorch

| Algorithm | Variant | CPU eager | CUDA eager | Original CUDA Inductor | First CUDA divergence |
|---|---|---|---|---|---|
| A | plain | exact | exact | failure | tick 0, pointer 1 → 255, 32 divergent lanes |
| B | plain | exact | exact | failure | tick 0, pointer 1 → 255, 22 divergent lanes |
| C | compact | exact | exact | failure | tick 0, pointer 1 → 255, 22 divergent lanes |
| C | dense-gather | exact | exact | failure | tick 0, pointer 1 → 255, 22 divergent lanes |

The packed workload clocks and host identities use int64. Valid workload and host indices span 0–255. Demands and balances use int32, and assignments use int64 with −1 for unplaced workloads. The first compiled CUDA mismatch left the chosen assignment, residual capacity, and terminal flag correct. The pointer increment comes from promoting the fused boolean hit reduction. The repaired baseline derives its pointer increment from the committed assignment at the current workload. The reduced probe reproduced the bad increment only at 256 hosts among 128, 255, 256, and 257 hosts. Disabling persistent reductions or limiting fusion to one operation also avoided it in the reduced probe. Disabling split reductions alone did not. The clock visits each workload once. The existing hit mask prevents commits after a dead end, so the change preserves tie-breaking, placement, capacity consumption and termination. Balances and scores are integer quantities. The first state already diverges before termination. The host clock runs exactly one tick per workload. The trace harness duplicates the final decoded observation for its extra terminal check, while dead-end lanes are checked across the remaining executed ticks.

| Archived replay | Passed | Failed | State checks |
|---|---:|---:|---:|
| requalify-cpu-eager | 1084 | 0 | 20540 |
| requalify-cuda-eager | 1084 | 0 | 20540 |
| requalify-cuda-inductor | 1084 | 0 | 20540 |

The archived panels count scenario occurrences in the balanced, rectangular, and legacy-square datasets.

## S3-Opt-B compiler diagnostics

| Backend | Exact states | E2E (ms) | Resident (ms) | Outcome |
|---|---:|---:|---:|---|
| eager | 8224 | 516.13 | 377.23 | exact |
| inductor | — | — | — | compilation_failure |
| inductor-nosplit | 8224 | 176.59 | 42.37 | exact |
| inductor-fusion1 | 8224 | 216.87 | 75.17 | exact |

Independent cohort-0 diagnostic sessions, each timed for five rounds after exact qualification and warm-up. The default error was NYI TritonSplitDimKernel reductions. The matched worker disables split reductions for the optimized B circuit at 256×256. Eager observations remain supplementary.

## Isolated S3-C memory

Values are MiB. RSS is process-wide. Device values come from the PyTorch CUDA allocator. The timing increment subtracts the live allocation with the same method’s resident inputs at interval start.

| Shape | Group | Phase | Host RSS | Host RSS HWM | GPU allocated peak | GPU reserved peak | GPU increment | Outcome |
|---|---:|---|---:|---:|---:|---:|---:|---|
| 128×128 | 0 | single_copy_exact  | 750.4 | 2051.2 | 1038.2 | 1046.0 | 1038.2 | qualified |
| 128×128 | 0 | timing  round 0 | 1774.4 | 2158.2 | 2072.3 | 2090.0 | 1038.2 | qualified |
| 128×128 | 0 | timing  round 1 | 1773.0 | 2158.2 | 2072.3 | 2090.0 | 1038.2 | qualified |
| 128×128 | 0 | timing  round 2 | 1771.0 | 2158.2 | 2072.3 | 2090.0 | 1038.2 | qualified |
| 128×128 | 0 | timing  round 3 | 1771.0 | 2158.2 | 2072.3 | 2090.0 | 1038.2 | qualified |
| 128×128 | 0 | timing  round 4 | 1770.0 | 2158.2 | 2072.3 | 2090.0 | 1038.2 | qualified |
| 256×128 | 0 | single_copy_exact  | 870.6 | 6358.1 | 4130.2 | 4138.0 | 4130.2 | qualified |
| 256×128 | 0 | timing  round 0 | 4979.8 | 6504.7 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 0 | timing  round 1 | 4976.7 | 6513.6 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 0 | timing  round 2 | 4971.7 | 6513.6 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 0 | timing  round 3 | 4976.6 | 6513.6 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 0 | timing  round 4 | 4971.6 | 6513.6 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 0 | single_copy_exact  | 938.9 | 6359.1 | 4370.4 | 4384.0 | 4370.3 | qualified |
| 256×128 | 0 | exclusion  | 938.9 | 6359.1 | 4370.4 | 4384.0 | — | memory_admission |
| 256×128 | 1 | single_copy_exact  | 892.2 | 6359.3 | 4130.2 | 4138.0 | 4130.2 | qualified |
| 256×128 | 1 | timing  round 0 | 4986.2 | 6524.0 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 1 | timing  round 1 | 4981.3 | 6524.0 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 1 | timing  round 2 | 4977.4 | 6524.0 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 1 | timing  round 3 | 4975.4 | 6524.0 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 1 | timing  round 4 | 4973.4 | 6524.0 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 2 | single_copy_exact  | 870.6 | 6358.4 | 4130.2 | 4138.0 | 4130.2 | qualified |
| 256×128 | 2 | timing  round 0 | 4977.1 | 6502.5 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 2 | timing  round 1 | 4980.1 | 6510.1 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 2 | timing  round 2 | 4979.1 | 6515.8 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 2 | timing  round 3 | 4974.1 | 6515.8 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 2 | timing  round 4 | 4971.1 | 6515.8 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 3 | single_copy_exact  | 885.7 | 6358.1 | 4130.2 | 4138.0 | 4130.2 | qualified |
| 256×128 | 3 | timing  round 0 | 4983.7 | 6517.7 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 3 | timing  round 1 | 4989.8 | 6518.7 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 3 | timing  round 2 | 4984.9 | 6524.8 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 3 | timing  round 3 | 4981.9 | 6524.8 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 3 | timing  round 4 | 4976.0 | 6524.8 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 4 | single_copy_exact  | 892.6 | 6358.3 | 4130.2 | 4138.0 | 4130.2 | qualified |
| 256×128 | 4 | timing  round 0 | 4988.6 | 6524.3 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 4 | timing  round 1 | 4985.6 | 6524.3 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 4 | timing  round 2 | 4978.6 | 6524.3 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 4 | timing  round 3 | 4974.6 | 6524.3 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×128 | 4 | timing  round 4 | 4972.6 | 6524.3 | 8252.4 | 8254.0 | 4130.2 | qualified |
| 256×256 | 0 | single_copy_exact  | 1097.7 | 12088.9 | 8484.4 | 8500.0 | 8484.4 | qualified |
| 256×256 | 0 | exclusion  | 1097.7 | 12088.9 | 8484.4 | 8500.0 | — | memory_admission |

### Admission validation

| Shape | Group | Free-memory cap | Earlier GPU estimate (MiB) | Exact dense bytes per copy (MiB) | Isolated one-copy estimate (MiB) | Isolated device limit (MiB) | Two-copy estimate (MiB) | Observed timed allocated peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128×128 | 0 | 75% | 2352.0 | 1024.0 | 1568.0 | 8951.1 | 2588.2 | 2072.3 |
| 256×128 | 0 | 80% | 8768.0 | 4096.0 | 4672.0 | 9374.8 | 8762.5 | 8252.4 |
| 256×128 | 0 | 75% | 8768.0 | 4096.0 | 4672.0 | 8951.1 | 9008.5 | — |
| 256×128 | 1 | 80% | 8768.0 | 4096.0 | 4672.0 | 9374.8 | 8762.5 | 8252.4 |
| 256×128 | 2 | 80% | 8768.0 | 4096.0 | 4672.0 | 9374.8 | 8762.5 | 8252.4 |
| 256×128 | 3 | 80% | 8768.0 | 4096.0 | 4672.0 | 9374.8 | 8762.5 | 8252.4 |
| 256×128 | 4 | 80% | 8768.0 | 4096.0 | 4672.0 | 9374.8 | 8762.5 | 8252.4 |
| 256×256 | 0 | 75% | 17216.0 | 8192.0 | 8832.0 | 8951.1 | 17228.7 | — |

- At 128×64, the 25 previous timings used at most 4.46 MiB in excess of the fresh packed copy.

- At 128×128, the 25 previous timings used at most 7.95 MiB in excess of the fresh packed copy.

The two-copy decision uses the observed first-pass reserved peak, one measured packed copy and 512 MiB of allocator slack. The first isolation pass uses a 75% free-memory cap. The pre-scheduled 256×128 retry uses an 80% free-memory cap and preserves the 2.5 GiB safety margin. Both caps keep at least 2.5 GiB free before launch. The two unchanged dense S3 inputs at 256×256 need at least 16 GiB. Isolated sessions remain separate from the matched timing cohorts.

At 256×128, the retry qualified all five groups and timed 25 rounds. Isolated medians were 9050.34 ms end to end and 64.48 ms resident. Peak process RSS was 6524.8 MiB. Peak allocated, reserved and incremental CUDA memory were 8252.4, 8254.0 and 4130.2 MiB, respectively.
At 256×256, the isolated run passed 8,224 exact state checks. Peak process RSS was 12088.9 MiB and peak allocated and reserved CUDA memory were 8484.4 and 8500.0 MiB. The two-copy limit excluded the timed run.

## Larger host-count pilot

- S3-Opt: 1032.55 ms end to end, 82.79 ms resident, 53.71 MiB increment.
- Compact Direct: 1000.42 ms end to end, 45.49 ms resident, 70.70 MiB increment.
- Compact Direct divided by S3-Opt, paired E2E 0.974× [0.956, 1.005].

The extension keeps the 256-workload prefixes and uses the prior catalog stratification for 512 hosts. This pilot is outside the original trace shape panel. The vectorized integer reference and native reference must agree before the timed implementations are admitted.
