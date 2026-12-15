# Computational and memory complexity

Use N for workloads, M for hosts, P for the manual MLP's padded axis (32 here), and S for active recurrent iterations up to N. The table describes the implemented dense NumPy paths, excluding Python state decoding and benchmark instrumentation.

| Engine | Work per step | Persistent array inputs or main data | Main temporary array shapes |
| --- | --- | --- | --- |
| Native Python A | O(N + M) | Shared scenario, mutable assignment and capacities | Forbidden host set, assignment tuple |
| Native Python B | O(MN) worst case | Shared scenario and output tuples | Resource checks and candidate resident scans |
| Native Python C | O(N + M) with amortized constant-time lookups | Scenario mapping potentially O(MN²) | Resident groups, directional lists, candidate and diagnostic lists |
| Compiled C | O(MN) worst case, with early checks | N² + NM graph/eligibility, plus dense MN² for C | Fixed scalar accumulators and no kernel heap array |
| Manual attention A/B | O(N³ + MN²) | O(N² + M) fixed-width tokens | N² × N peer attention, M × N² blocker attention |
| Manual attention C | O(N³ + MN²) | O(MN² + MN + N²) | Added M × N² × 4 and × 5 feature arrays |
| Manual MLP A/B | O(P²) | O(P²) | P² assignment, graph and host-pair intermediates |
| Manual MLP C | O(P³) | O(P³) | P³ × 2 costs, availability and membership gates |
| Synthesized prefix or pair | O(NM + M² + N²) | O(MN² + M² + N² + NM) | M × N × 2 weighted features, M² rival grid for pair and N² identity |
| Pruned conflict prefix | O(NM + M²) | O(N² + M²) plus recurrent assignment | N × M conflict and write, no per-tick identity |

The end-to-end recurrence performs up to S steps. Smaller S reduces the compute component, although initial encoding can still dominate. The manual MLP pays for a fixed P even at 4 × 4. The weighted attention circuit materializes all victim–peer edges at each tick, whereas the synthesized circuit evaluates one clock-addressed victim slice. The latter still allocates two dense four-channel-equivalent cost banks at input. Before pruning, this allocation exists even for unweighted cases.

At 32 × 32, the weighted manual attention tick applies about 2.53 million affine MACs, 167,040 hard-attention dot MACs and 196,608 weighted aggregation MACs. The weighted padded MLP uses 140,416 measured reduction MACs, 237,187 counted ReLU cells and additional elementwise gates. The synthesized weighted path executes about 9.9 thousand scalar multiplications and 23.2 thousand additions or subtractions, plus 7,426 ReLUs. Operation counts treat dense multiplies as executed even for zero weights. NumPy can implement a multiply-add as a fused machine instruction, so these counts describe the numerical graph and cannot be converted directly into processor cycles. The manual counts are partial kernel measurements. In particular the MLP row leaves elementwise affine multiplies and adds outside the MAC count.

The instrumentation counts explicit stack/concatenate outputs, maximum outputs and identities. Implicit temporaries from broadcast expressions and matrix operators are not all observed as calls. `memory_results.csv` measures peak traced bytes in a separate invocation and reports coefficients, static input arrays and mutable arrays separately. The Python reference shares the source scenario rather than allocating a numerical copy. Compiled C has a packed input copy and uses Python/ctypes for each transition. Measurements exclude loaded executable and BLAS-library residency, allocator caching and shared Python scenario objects. The operations profile also reports cProfile call counts for one forward tick, about 49–53 calls for synthesized kernels versus 192–605 for attention and 206–347 for MLP at 32 × 32. Call counts and the compute/encode/decode time breakdown distinguish observable overhead. They do not isolate exclusive interpreter time within NumPy or BLAS calls.

The 32 × 32 unweighted synthesized path uses roughly one MiB for the two dormant cost arrays and adds a large peak compared with manually programmed unweighted models. Weighted gains have a different cause: the active slice reduces both high-order intermediates and NumPy dispatches. A smaller stored coefficient bank by itself does not establish either result. The pruning comparison removes six dormant affine vectors, slices two remaining vectors and hoists the workload identity. It bundles several changes and cannot attribute its full runtime effect to any one of them.

The timing driver validates and decodes complete state at each step, including the conventional engines. The loop-overhead table reports end-to-end time minus the explicitly timed stages per invocation. This residual includes Python driver control, trace construction and clock calls. It is a lower-level attribution within the harness, separate from cProfile invocation counts. In 4C, the C kernel's compute component is much faster than its end-to-end result because each invocation packs the original cost mapping into an array. Reusing a fully encoded input bank would change the deployment comparison.
