# Input encoding profile

On the exact Phase 12 audit batch, the original encode/pack/upload pipeline took 148.058 ms and the selected vectorized pipeline took 84.969 ms (1.74×). Total latency changed from 156.892 to 93.819 ms. The lowest total among ablations was cum7 at 80.491 ms.

The original weighted adapter builds two dense host×victim×resident×direction banks per case. Phase 12 computes flat indices inside a Python loop over every directional observation. It then performs four scalar array writes per observation. It uses standard-library arrays and a buffer-to-tensor view plus batch stack. NumPy conversion is not the cause of the Phase 12 140.01 ms encoding finding. Phase 11 manual attention instead uses a nested host/workload/workload loop with dictionary lookups, and the manual MLP uses a directed-term loop with order remapping plus fixed padding to 32 across each axis.

For a 32×32 weighted synthesized case, the two float32 dense banks occupy 512 KiB before auxiliary registers. C’s single signed directional table is 128 KiB and encodes missing directions with a sentinel. Those representation costs remain even when construction is vectorized.

The optional CUDA-event probe splits O7's coordinate upload and dense construction on the device stream. It is measured separately from the paired steady-state comparisons. The split CPU profiling probe mirrors the Phase 12 array encoder and verifies that every emitted array matches the original. Its medians are for the eight audited weighted scenarios. Stage medians need not sum to total medians.

| Baseline component | Median ms |
| --- | --- |
| dense_allocation_ns | 0.252 |
| python_coo_scatter_ns | 139.298 |
| other_raw_fields_ns | 1.912 |
| structural_prior_address_ns | 2.069 |
| initial_state_ns | 0.087 |

| Sequential C packing | Median ms |
| --- | --- |
| original | 46.498 |
| optimized | 68.341 |

| O7 GPU substage probe | Median ms |
| --- | --- |
| o7_coordinate_upload_event_ns | 3.362 |
| o7_device_construction_event_ns | 0.450 |
| o7_probe_wall_ns | 3.815 |

[Phase 12 loop](../phase12/controlled.py#L27) · [C packing](../phase11/conventional.py#L53) · [Manual attention](../../src/bp_wsp/wsp/interference.py#L79) · [Manual MLP](../../src/bp_wsp/wsp/mlp.py#L25) · [Probe and validated array splits](profile_encoding.py).

### Optimizations

- O1 vectorizes per-case construction. O2 reuses staging and destination buffers, overwriting scenario-dependent content for every call. O3 wraps contiguous writable NumPy buffers and avoids per-field duplicate tensor copies where possible.
- O4 constructs batched banks with batch-indexed scatter and batched structural expressions. This overlaps O1 by design, so independent deltas are not additive. O5 caches only size-dependent ID ranges, host priority, and the identity tensor. Workload order, graph, resource data, costs and masks are rebuilt. Cache results are warmed and labeled.
- O6 tests a reusable pinned float slab and consolidated nonblocking float transfer with synchronization. The separate integer workload order also moves to the device. O7 tests dense-bank construction from uploaded weighted COO indices on CUDA. Its transfer stage includes the synchronized scatter. The CPU path separately tests C COO vectorized packing.
- Dense input requirements of the frozen circuits remain. The optimized paths change the construction and transfer schedule. They never select a host, precompute a score or supply an oracle answer. Correctness gates compare raw registers and replay complete traces.

Host allocation peaks from the tracemalloc probe cover adapter preparation, with Python and tracked NumPy allocation. Process RSS is a cumulative high-water mark, and native torch pinned allocations are not fully visible to tracemalloc. GPU results record PyTorch allocator peak and, where available, bytes above the start of the timing window.

[Pipeline ablation](optimization_ablation.csv) · [Allocation probe](host_allocations.csv) · [Paired stage medians](end_to_end_results.csv).
