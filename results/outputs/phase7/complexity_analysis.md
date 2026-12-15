# Complexity and accounting

Let N and M be the real shape and P=32 the padding width. Attention states
are variable-length. Peak core score arrays scale as O(N³+MN²), with
O(N³+MN²) compute per step and O(N²+M) persistent tokens for 4A/B.
Phase 4C adds O(MN²) cost storage and unit-attention reduction work.
Phase 4A and 4B execute five and six attention head families. Phase 4C
stores nine and executes eight, including the sum head and the
per-host eligibility head family. Its inherited simple choice head is
stored and unused. Each decision has one recurrent forward and no inner
loop. Observable step counts agree between implementations.

The MLP graph has nine sequential ReLU depths on its longest dependency
path when each affine gate counts as one depth and static routing and
affine reductions do not. Independent affine/ReLU branches run in a
fixed topological order. The attention implementation is a heterogeneous
block with 9, 14 and 20 ReLU calls in 4A/B/C respectively, alongside
attention heads, affine maps and residual updates. These calls include
parallel branches and should not be interpreted as comparable sequential
network depth. The CSV records stored matrices and head counts.

MLP 4A/B uses O(P²) arithmetic, including P² pairwise rival comparisons
and reductions over assignments. 4C additionally evaluates O(P³)
membership and two-direction gates and reductions. MLP 4A/B has
O(P²) persistent input and largest core arrays. MLP 4C has O(P³)
cost storage and core arrays. Work and peak array dimensions stay
constant across the real N and M for each MLP variant. A full call
runs T decision passes, so multiply both per-step work formulas by T.
When T=N, the dense attention bound is O(N⁴+MN³). The padded MLP's
cost is linear in T at fixed P and scales with the above powers if
the bound P were increased. No out-of-domain experiment was performed.

The MLP stores 1,107 scalar templates and a tie matrix, with 543 nonzero
entries. The values include explicit zeros and unused template rows for
some variants. The same local matrices are broadcast across padded
positions. No sparse coefficient is counted as a free operation.
The executed factorized maps still touch padded zeros. The flattened
matrix storage would be considerably larger and is not what was
benchmarked. Untied graph connections, residual identity wires and
routing indices are implicit in fixed array operations. Matrix byte
counts describe on-object numeric weight arrays, not interpreter overhead.

The architecture CSV includes measured persistent bytes, traced peak
and largest single core intermediate. The MLP primitive accounting
counts each elementwise multiply, add, ReLU and 32-wide reduction
inside gate/step/reduce. The approximate total adds direct affine
glue expressions and excludes copying, routing, code dispatch and
kernel internals. The attention count estimates core score and
sum-head multiply terms at the median input shape. It excludes score
reductions, projections and affine/ReLU glue and is not a FLOP ratio
against the MLP column. A dot product term also requires addition
when accumulated. Benchmarked compute and memory include both
implementations' full forward paths.

Timed execution uses one OpenBLAS and OMP thread. Each case has five
warmed, rotated repetitions per implementation. Encoding and decoding
are timed separately. Tracemalloc measures tracked allocation during
a separate full run and may miss native workspace. Only the paired
end-to-end results support speed comparisons.
