# Complexity

The coefficient count is fixed at 314, 433 and 622 for 4A, 4B and 4C.
The bounds below use variable N workloads, M hosts and T ≤ N+1 steps
with fixed token widths. Coefficients alone do not describe execution cost.

| Circuit | Persistent tokens | Work per step | Largest dense score or feature intermediates |
|---|---|---|---|
| 4A | O(N²+M) | O(N³+MN²) | O(N³+MN²) |
| 4B | O(N²+M) | O(N³+MN²) | O(N³+MN²) |
| 4C | O(N²+MN²+M) | O(N³+MN²) | O(N³+MN²) |

N² pair tokens each attend to N workload keys, producing the cubic peer score
array. Host conflict attention scores M×N² pairs. Phase 4B demand retrieval
and resource gates contribute O(N+M) additional work. Phase 4C stores two
orientations and availability bits per host and pair. Its unnormalized sum
head uses unit weights, so it traverses all of these host-edge values in
O(MN²) time and storage. Fixed shapes in the projection matrices do not
bound the activation or intermediate arrays. Computation multiplies by T
over a complete run. Comparisons use single-threaded CPU execution.

The native weighted policy groups residents once per step and visits each
resident's direction pair on its current host. With dictionary lookup the
expected step cost is O(N+M), plus O(N) assignment copying. External validity
checks can be quadratic in group size and are timed separately. The native
conflict and capacity references use direct scans. Their costs do not involve
dense edge-to-workload attention.

In the category A timing runs all policies complete N steps, so trends are
not confounded by early exits. Host count varies with case and is recorded.
The small bounded domain, fixed Python overhead, BLAS dispatch and memory
traffic prevent interpreting the measured curve as an asymptotic exponent.
Tracemalloc omits some native workspace. Persistent token bytes are reported
separately from peak traced allocation.
