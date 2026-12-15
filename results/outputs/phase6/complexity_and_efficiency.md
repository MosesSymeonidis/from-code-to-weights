# Complexity and efficiency

| Circuit | Fixed coefficients | Persistent token storage | Per-step dense compute | Peak dense intermediates |
|---|---:|---|---|---|
| 4A | 314 | O(N²+M) | O(N³+MN²) | O(N³+MN²) |
| 4B | 433 | O(N²+M) | O(N³+MN²) | O(N³+MN²) |
| 4C | 622 | O(N²+MN²+M) | O(N³+MN²) | O(N³+MN²) |

The peer lookup compares N² edge queries against N workload keys. Host
conflict lookup compares M hosts against N² edge keys. The sum head traverses
M banks of N² projected values. Phase 4B adds demand retrieval and local
resource arithmetic. Phase 4C adds the directional banks, gating and
reductions. With T executed iterations, total dense compute is
O(T(N³+MN²)). A full run has T=N and work O(N⁴+MN³). Inference releases
per-step intermediates. It does not retain all steps for differentiation.
Coefficient storage is a separate fixed quantity. The bound describes
this dense implementation and not a lower bound for the algorithm.

## Measured stage costs at 32 workloads

The following medians are from six paired category A cases using float64,
five warmed repeats per case, one BLAS thread and 32 executed steps.
Stage medians need not add to the median end-to-end measurement.

| Circuit | End-to-end ms | Compute ms | Encode ms | Decode ms | External validation ms | Persistent token bytes | Peak traced bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4A | 15.565 | 13.167 | 0.996 | 1.349 | 0.080 | 84,920 | 384,888 |
| 4B | 21.104 | 17.652 | 1.027 | 2.421 | 0.082 | 84,920 | 385,432 |
| 4C | 51.929 | 39.622 | 8.981 | 2.587 | 0.335 | 235,832 | 1,192,144 |

Native end-to-end medians were 0.150, 0.224 and 1.228 ms respectively.
Paired median slowdowns were 102.8×, 91.7× and 41.2×. The latter has a
descriptive 95% case-bootstrap interval of 38.3–48.6×. The corresponding
native traced peaks were 1,696, 1,816 and 2,812 bytes. Validation is timed
outside end-to-end. Tracemalloc omits some native workspace. None of these
measurements represent total process memory or energy.

Recurrent computation accounts for the largest measured stage. The
additional 4C input banks also increase encoding time. The experiment
does not isolate the impact of dense operations from NumPy dispatch,
allocation, the typed implementation or CPU behavior. Stronger claims
about bottlenecks would require operator profiling and matched backends.
The earlier 89× figure concerns a different weighted benchmark with early
dead ends. Neither figure should be generalized to other environments.
The tested size range and varying host counts do not establish an
empirical asymptotic exponent.
