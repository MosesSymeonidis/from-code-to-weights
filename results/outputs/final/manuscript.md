# Attention or MLP? Representation and Numerical Trade-offs in Fixed-Weight Neural Scheduling

## Abstract

We compare fixed-weight recurrent circuits that implement the same
conflict-aware, resource-aware and directional interference-aware greedy
placement policies. The attention circuit uses variable-length typed tokens.
The ReLU MLP uses fixed-size one-hot registers and padded edge banks. Across
the registered Phase 7 suite, both circuits matched the native reference on
all 71,746 decisions. A separate padding intervention preserved agreement
on all 9,232 Phase 8 decisions. In the 32-workload weighted pressure condition,
the MLP took 1.32× as long as original attention but only 0.32× as long as
attention padded to the same principal dimensions. This reversal shows
that representation materially affects the comparison. A float16 probe
also shows how the attention implementation's packed priorities can tie
after rounding. The results describe bounded synthetic experiments. Both
circuit families were substantially slower than native scheduling.

## 1. Introduction

Fixed neural weights can implement recurrent read, compare and write
operations. A scheduling policy provides a useful controlled comparison:
two circuits can receive identical raw constraints, execute the same
decision, and be checked at each transition. The performance question is
then how each implementation represents and executes that transition.

We compare typed attention with structured affine/ReLU computation.
We test exact trace agreement, intervene on input padding within the
attention implementation, and diagnose a precision failure. The main
finding is an implementation-level ranking reversal. The experiment
provides no evidence of deployment or placement-quality advantage.

## 2. Background and Related Work

Giannou et al. construct looped transformer layers that implement memory
reads and writes, arithmetic and control. Liang et al. implement an
instruction interpreter with looped ReLU MLPs. Back De Luca and
Fountoulakis show that graph-aware attention can execute discrete graph
algorithms with precision limits. These results establish precedents for
fixed computation, recurrence and finite-precision analysis. RASP
provides a related symbolic abstraction for transformer operations.
Our contribution is a matched-policy scheduling comparison and a padding
intervention, with no claim of a new general architecture. The motivating
LoopedWSP project could not be independently identified. [Giannou et al.](https://proceedings.mlr.press/v202/giannou23a.html) · [Liang et al.](https://proceedings.mlr.press/v258/liang25a.html) · [Back De Luca and Fountoulakis](https://proceedings.mlr.press/v235/back-de-luca24a.html) · [Weiss et al.](https://proceedings.mlr.press/v139/weiss21a.html)

## 3. Resource-Constrained Placement Problem

Each workload is processed in a supplied order. Conflict-aware placement
chooses the lowest-index conflict-free host. Capacity-aware placement also
requires enough remaining CPU and memory. Weighted placement additionally
requires host eligibility and known observations in both directions for
every co-located pair. Its incremental score is the activation penalty
for an empty host plus the sum of both directional costs to each resident.
The legal host minimizing score wins, with host ID breaking ties. An empty
legal set is a greedy dead end. A successful decision updates the assignment,
balances and pointer. The rule does not backtrack.

The declared bounds are 1–32 workloads and hosts, integer resource values
0–16, directed costs 0–7 and an activation penalty 0–16. Missing observations
are separate from known zero. The weighted objective is pairwise additive
by construction. All evaluated interference costs are synthetic.
[Formal specification](../phase6/formal_model.md) · [MLP construction](../phase7/mlp_weight_construction.md)

## 4. Fixed-Weight Neural Constructions

The attention circuit uses non-standard typed hard attention, a unit-weight
unnormalized sum head, affine/ReLU gates and residual writes. Its typed
inputs hold positional identifiers, graph edges, costs and controller state.
The structured MLP uses a one-hot pointer, one-hot assignments, affine
fan-out, integer ReLU comparison and fixed reductions across padded axes.
It ranks legal rivals with direct score differences. Padded attention
retains typed registers and expands workload and host extents to 32.
The weighted variant uses its original eligibility input to exclude absent
hosts. Unweighted variants add a fixed rejection gate for absent hosts.

Weights are explicit and frozen. Python encodes inputs, calls the recurrent
step and decodes output. Each forward completes one decision without an
inner recurrent loop. The decision logic runs within the circuit.
[Workflow and exact decisions](figures/workflow_and_correctness.pdf) · [Attention architecture](../phase4c/architecture.md) · [MLP architecture](../phase7/mlp_architecture.md)

| Implementation | Stored coefficients by policy A / B / C | Persistent input/state scaling |
|---|---:|---|
| Original attention | 314 / 433 / 622 | O(N²+M), plus O(MN²) for weighted placement |
| Fixed padded attention | 323 / 442 / 622 | Same formulas with padded extents |
| Fixed padded MLP | 1,107 / 1,107 / 1,107 | O(P²), plus O(P³) for weighted placement, P=32 |

Counts include the numeric templates actually stored, explicit zeros,
and unused retained matrices. MLP templates are reused across padded
positions. Coefficient count does not measure arithmetic cost or memory
traffic. [Architecture inventory](../phase7/architecture_comparison.csv) · [Phase 8 weight bytes](../phase8/efficiency_results.csv)

## 5. Experimental Methodology

Phase 5 registered 1,000 synthetic scenarios across five categories and
four workload counts. Phase 7 regenerated these inputs and compared the
three policy projections in float32 and float64. Phase 8 independently
registered 120 inputs, with 15 unconstrained and 15 interference-pressure
draws at each of 4, 8, 16 and 32 workloads. We compare native Python,
original attention, padded attention and the fixed padded MLP on the same
policy and input. Correctness uses both supported precisions, and timing
uses float64.

Each implementation warms once per case, then executes three timed
repetitions in rotating order with one OpenBLAS and one OMP thread.
End-to-end time includes encoding, recurrence and decoding, with external
validation excluded. A separate run measures traced allocation. We compute
a ratio of case medians, then a median across paired cases. The percentile
interval resamples the 15 scenario ratios 2,000 times. Repeated timer
measurements do not count as independent scenarios. Intervals are descriptive
under the tested generator and CPU environment.
[Manifest](../phase8/scenario_manifest.json) · [Protocol](../phase8/protocol.md) · [Environment](../phase8/environment.md)

## 6. Correctness and Generalization

All 71,746 Phase 7 decisions matched between both circuits and the native
reference. The Phase 8 comparison produced 720 policy/precision runs.
All 9,232 transitions matched, including assignments, pointers, balances,
termination, and exposed weighted diagnostics. The archived trace
harness checks legal partial and complete states. Unweighted blocker
and rejection channels were also checked in targeted unit tests.
[Phase 7 traces](../phase7/generalization_results.csv) · [Phase 8 traces](../phase8/trace_results.csv) · [By-policy counts](verified_tables.md)

Agreement preserves failures of the policy. For example, Phase 5 weighted
greedy completed 3 of 50 witness-feasible cases at size 32. These experiments
establish reuse across the evaluated bounded sizes and distributions.
They do not sample the full joint size, host and cost space or test
interference transfer to real hardware. [Phase 5 results](../phase5/phase5_report.md)

## 7. Architectural Performance Comparison

| Weighted pressure at 32 workloads | Paired latency ratio | 95% interval |
|---|---:|---:|
| Padded attention / original attention | 4.24× | 3.85–5.00× |
| Padded MLP / original attention | 1.32× | 1.24–1.43× |
| Padded MLP / padded attention | 0.32× | 0.28–0.34× |

Padding increases the weighted attention input and persistent registers
from 252,640 to 1,160,272 bytes, while the MLP uses 1,076,008 bytes.
Padded attention has a larger traced peak than the MLP even when
persistent bytes are similar. The weighted compute stage alone grows
by 4.88× under the attention padding intervention. At N=32, the workload
axis is already full. The padded host axis expands the host-conflict score
matrix and the directional bank without changing the peer-query shape.
At smaller N both axes expand. This is evidence about executed shapes and
stages. No operator profile isolates each temporary or NumPy kernel.
[Raw timings and allocations](../phase8/efficiency_results.csv) · [Weighted performance figure](figures/weighted_performance.pdf)

The weighted median paired slowdowns relative to Python are 56.4×
for original attention and 71.1× for the MLP in the same condition.
The padded ranking does not establish an intrinsic MLP advantage.
Typed dispatch, register representation, array materialization and
kernel choices remain different. [Verified comparisons](verified_tables.md)

## 8. Numerical Precision Analysis

Weighted attention uses integer priority −h−33s for eligible hosts.
For host 1 at score 64 and host 32 at score 63, the priorities are
−2113 and −2111. In binary16 both round to −2112, selecting the first
host under argmax. The collision is caused by representing the packed
score at reduced precision. The MLP compares small score differences
and handles eligibility separately. It passes the near-tie
recurrent fixture and all 976 decisions in the exploratory float16
suite. Full float16 attention remains unsupported. These observations
diagnose the tested priority encoding rather than an architectural
precision hierarchy. [Probe](../phase8/float16_probe.json) · [Precision data](../phase7/precision_results.csv) · [Counterexample figure](figures/float16_collision.pdf)

## 9. Discussion and Limitations

The attention intervention preserves weighted coefficients and decisions,
so its compute cost shows that padding alone can change the runtime
ranking in this implementation. The matched-extent comparison retains
different registers and kernels. It cannot determine how much of the
remaining difference is due to attention as an operation. The experiments
use one CPU environment, bounded integer inputs, synthetic interference
and repeated generator templates. Traced peaks omit some native memory.
The measured circuits use non-standard operations and neither yielded
a practical speedup over native scheduling. The greedy policy's failure
on witness-feasible cases further limits deployment relevance.

## 10. Conclusion

Explicit recurrent weights implement the tested scheduling policies with
exact trace agreement in the supported domain. Matching padded dimensions
reverses the measured weighted runtime ordering, while changing the
score representation avoids a specific float16 collision. Together,
these results support a workshop-scale study of representation and
numerical trade-offs. Architecture-wide efficiency claims would require
further controls over operator implementation and hardware.
