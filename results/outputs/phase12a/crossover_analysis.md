# CUDA and sequential C crossover

Speedup is same-run sequential C median divided by CUDA median. Large cells have three repeats, so ratios close to one are descriptive and should be reproduced before choosing a deployment threshold. Prepared comparisons use the standard register-packing treatment to avoid ranking repeated timing cells by an encoder that runs outside the timer. The table uses the faster measured C packing path within each matched cell, and only Codex-lineage CUDA models with passing configuration gates. It reports the first observed batch, without interpolation or generalization to unobserved sizes or parallel C. Batches repeat the ordered eight-fixture cohort with independent mutable state.

| Policy | Shape per axis | Boundary | Measured batches | First CUDA lead | Largest observed ratio |
| --- | --- | --- | --- | --- | --- |
| Conflict | 16 | Prepared | 1, 8, 16, 32, 64, 120, 128, 256, 512 | 120 (pruned-A, optimized) | 3.955× at 512 (pruned-A, optimized) |
| Conflict | 32 | Prepared | 1, 8, 16, 32, 64, 120, 128, 256, 512 | 120 (pruned-A, optimized) | 4.447× at 512 (pruned-A, optimized) |
| Conflict | 16 | End to end | 1, 8, 16, 32, 64, 120, 128, 256, 512 | 128 (pruned-A, optimized) | 1.476× at 512 (pruned-A, optimized) |
| Conflict | 32 | End to end | 1, 8, 16, 32, 64, 120, 128, 256, 512 | 512 (pruned-A, optimized) | 1.228× at 512 (pruned-A, optimized) |
| Conflict | 16 | Full trace | 1, 8, 16, 32, 64, 120, 128, 256, 512 | None measured | 0.841× at 128 (pruned-A, optimized) |
| Conflict | 32 | Full trace | 1, 8, 16, 32, 64, 120, 128, 256, 512 | None measured | 0.679× at 120 (pruned-A, optimized) |
| Capacity | 16 | Prepared | 1, 8, 16, 32, 64, 120, 128, 256, 512 | 256 (B-S2-1, optimized) | 2.985× at 512 (B-S2-1, optimized) |
| Capacity | 32 | Prepared | 1, 8, 16, 32, 64, 120, 128, 256, 512 | 256 (B-S2-1, optimized) | 3.275× at 512 (B-S2-1, optimized) |
| Capacity | 16 | End to end | 1, 8, 16, 32, 64, 120, 128, 256, 512 | None measured | 0.854× at 512 (B-S2-1, optimized) |
| Capacity | 32 | End to end | 1, 8, 16, 32, 64, 120, 128, 256, 512 | None measured | 0.415× at 512 (B-S2-1, optimized) |
| Capacity | 16 | Full trace | 1, 8, 16, 32, 64, 120, 128, 256, 512 | None measured | 0.946× at 512 (B-S2-1, optimized) |
| Capacity | 32 | Full trace | 1, 8, 16, 32, 64, 120, 128, 256, 512 | None measured | 0.453× at 64 (B-S2-1, optimized) |
| Weighted | 16 | Prepared | 1, 8, 16, 32, 64, 120, 128, 256, 512 | 256 (C-range-1, optimized) | 3.432× at 512 (C1-3, optimized) |
| Weighted | 32 | Prepared | 1, 8, 16, 32, 64, 120, 128, 256, 512 | 120 (C-range-1, optimized) | 4.569× at 512 (C-range-1, optimized) |
| Weighted | 16 | End to end | 1, 8, 16, 32, 64, 120, 128, 256, 512 | None measured | 0.626× at 256 (C3-1, O7) |
| Weighted | 32 | End to end | 1, 8, 16, 32, 64, 120, 128, 256, 512 | None measured | 0.662× at 512 (C-range-1, O7) |
| Weighted | 16 | Full trace | 1, 8, 16, 32, 64, 120, 128, 256, 512 | None measured | 0.659× at 256 (C1-3, O7) |
| Weighted | 32 | Full trace | 1, 8, 16, 32, 64, 120, 128, 256, 512 | None measured | 0.611× at 16 (C3-1, O7) |

Manual baselines use eight-lane tiles for wider requests. Synthesized circuits use full native batches. Tiling is included in compute, remains visible in the CSV, and limits inference about untiled large-batch manual architectures. Synthesized circuits use a full leading-axis batch unless a raw header specifies a tile.

## Focused paired confirmation

Pruned-A at 16×16 and batch 512 measured 1.474× (95% CI 1.461–1.495) for end to end, with p95 31.76 ms on CUDA and 43.84 ms on C. Pruned-A at 16×16 and batch 512 measured 4.526× (95% CI 4.417–4.631) for prepared, with p95 4.95 ms on CUDA and 21.66 ms on C.

[Confirmation report](confirmation.md) · [Figure](confirmed_crossover.pdf)
