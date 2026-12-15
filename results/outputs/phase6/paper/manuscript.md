# Programming Recurrent Neural Circuits for Resource-Constrained Workload Placement

*Correctness, bounded generalization, and computational trade-offs*

## 1. Abstract

We construct three fixed-weight recurrent circuits that execute
deterministic placement policies with progressively richer constraints.
The largest uses 622 fixed coefficients and zero trainable parameters.
The circuits use typed hard attention, an unnormalized sum head, and
affine/ReLU arithmetic. Across 1,000 registered synthetic scenarios
evaluated with three circuits and two precisions, we observed 71,746
exact transition matches and no constraint violations. Execution
fidelity did not imply effective placement. The interference-aware
greedy policy completed only three of 50 witness-feasible size-32 cases.
On six paired unconstrained size-32 cases, its NumPy circuit took 41.2
times as long as the native policy by the median paired ratio. The
work supports a bounded construction with a reproducible negative CPU
result. It uses synthetic costs and demonstrates no deployment benefit.

## 2. Introduction

Workload placement combines discrete eligibility, resource accounting
and choices that can change the feasibility of later assignments.
This makes it a useful test of recurrent computation with explicit
weights. We ask whether a circuit can realize the same state transition
as a native scheduler, how far the same coefficients can be reused, and
what computational cost that representation imposes. We test these
questions separately from whether the encoded policy finds a valid or
optimal placement.

The contributions are an auditable composition of neural operations
for placement, an exact-arithmetic argument within a declared domain
and a reproducible evaluation that distinguishes implementation failures,
greedy dead ends and proven infeasibility.

## 3. Background and related work

Programmed looped transformers provide general instruction, memory and
control primitives. Graph-aware looped transformers extend this approach
to discrete graph algorithms with explicit finite-precision constraints.
Looped ReLU MLPs can implement a programmable instruction set without
attention. These constructions establish precedents for recurrence,
conditional writes and arithmetic. Our contribution specializes these
ideas to resource and interference accounting. [Giannou et al., ICML 2023](https://proceedings.mlr.press/v202/giannou23a.html) · [Back De Luca and Fountoulakis, ICML 2024](https://proceedings.mlr.press/v235/back-de-luca24a.html) · [Liang et al., AISTATS 2025](https://proceedings.mlr.press/v258/liang25a.html)

RASP provides a programming abstraction for attention and feed-forward
operations. Research on length generalization examines when trained
transformers discover a suitable algorithm, whereas our policy is
already specified. Direct weight-space programming and learned neural
optimization provide additional context for direct construction and
policy discovery respectively. [Weiss et al.](https://proceedings.mlr.press/v139/weiss21a.html) · [Zhou et al.](https://arxiv.org/abs/2310.16028) · [Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/) · [Bello et al.](https://arxiv.org/abs/1611.09940)

Paragon addresses interference and heterogeneous hardware in an actual
scheduling system. Our evaluation instead uses synthetic costs to inspect
computation and placement quality. The supplied LoopedWSP reference
could not be independently identified. This architecture is not a verified
reproduction of LoopedWSP. [Paragon](https://mast.stanford.edu/pubs/paragon_qos_aware_scheduling_for_heterogeneous_datacenters/)

## 4. Problem formulation

Workloads have an externally supplied order and are assigned at most
once. A candidate host must avoid all binary conflicts with its residents.
The capacity variant also checks nonnegative residual CPU and memory.
The weighted variant adds static eligibility and requires observations in
both directions for every co-located pair. On a legal host the incremental
score is the host activation penalty if empty plus the sum of both
directed costs to each resident. The policy chooses the lowest score,
breaking ties by lowest host index. The two simpler policies use lowest
legal host index directly. No legal host produces an explicit dead end.
The greedy policy optimizes the current placement step. A complete
placement can be evaluated against the exact global minimum.

The supported input domain is 1–32 workloads and hosts, integer CPU and
memory quantities in [0,16], directed costs in [0,7], and a uniform
activation penalty in [0,16]. A separate binary observation bit
distinguishes a missing direction from a known zero.

## 5. Weight-programmed circuit design

The recurrent registers carry workload assignments, remaining capacities,
current workload rank and status. Fixed Q/K/V projections read indexed
tokens by maximizing 2xy−y². A bounded hit term and ReLU equality gate
identify conflicts. Integer shortages use the difference
ReLU(z)−ReLU(z−1). The weighted circuit gates both directional values and
missing bits by resident membership, then uses a unit-weight
unnormalized attention product to sum across every resident. A bounded
integer score penalty imposes rejection, objective and host ID priority.
Affine/ReLU write gates commit the selected host and resource debit.

One successful step extends the legal assignment prefix by one. The
resource residual and identifier-square invariants are maintained by
conditional writes. Terminal decision fields remain fixed. The
[formal model](../formal_model.md) and
[correctness argument](../correctness_argument.md) establish equivalence
under exact arithmetic on the specified token domain. These are
transformer-style operations with non-standard typed hard attention and
unnormalized aggregation. Python initializes the tokens and controls the
loop. It does not choose a host or update a resource balance.

## 6. Experimental methodology

The registered design crosses four workload counts (4, 8, 16, 32) and five
categories (unconstrained, planted feasible, resource pressure, interference
pressure, adversarial), with 50 independently seeded cases per cell. Some
adversarial draws share templates. Each circuit is evaluated on the
projection appropriate to its constraints, in float32 and float64. The
case is the experimental unit. Precision checks and transitions share
inputs and are reported with their own denominators.

We compare weighted policies on the same 500 small cases using Phase 3
baselines, multistart and exact enumeration with its existing cap. For
runtime we use six matched unconstrained cases per size, five warmed
repetitions per implementation and a single BLAS thread. Intervals
resample case pairs rather than timing repetitions. Refer to the
[protocol](../../phase5/experimental_protocol.md) and
[runtime environment](../../phase5/runtime_environment.md).

## 7. Results

| Policy projection | Exact transitions per dtype | Final state matches per dtype | Valid completions per dtype |
|---|---:|---:|---:|
| Conflict | 13,368/13,368 | 1,000/1,000 | 850/1,000 |
| Conflict and resources | 11,966/11,966 | 1,000/1,000 | 709/1,000 |
| Conflict, resources and interference | 10,539/10,539 | 1,000/1,000 | 605/1,000 |

We observed no constraint violations. Float16 reproduces a priority
collision in which −2113 and −2111 both round to −2112. Full recurrence
in float16 remains unsupported.

All 24 original size-32 Phase 4C inputs exceed total resource supply.
In the new planted size-32 condition, all 50 inputs have legal witnesses,
and weighted greedy completes three. On 500 smaller cases, the native
weighted policy and circuit complete the same 396. First-Fit Decreasing
completes 423, restarted random valid placement 452, and multistart 451.
Among the 287 circuit completions with proven optima, 220 are optimal.
The mean relative gap is 7.93%, the median is zero, and the maximum is 100%.
These gap statistics are conditional on completion and exact certification.

At size 32 the weighted circuit and Python have end-to-end medians of
51.929 and 1.228 ms on the unconstrained timing inputs. The median of
paired ratios is 41.2× with a descriptive 95% bootstrap interval of
38.3–48.6×. Circuit peak traced allocation is 1,192,144 bytes, versus
2,812 for native Python. Encoding, computation, decoding and validation
have separate columns in the timing table. [Evidence matrix](../claims_evidence_matrix.csv) · [Figures](../../phase5/phase5_figures.pdf)

## 8. Discussion

Exact state-equivalence establishes execution fidelity to a selected
greedy policy. It preserves the policy's decisions, including choices
that remove the last valid host for a later workload. The planted cases
make this distinction visible. The circuit's fixed coefficient count
also does not constrain its activation size. The dense step uses
O(N³+MN²) work and a full N-step run uses O(N⁴+MN³). These bounds explain
which arrays grow, while the measurements establish overhead for this
NumPy implementation. The study does not isolate the cost of individual
operators or backends.

The most direct extension for an algorithmic contribution is a
trace-equivalent comparison against alternative fixed-weight
constructions, including a looped MLP or an indexed reduction circuit.
A stronger native scheduler can improve placement quality, but doing so
would change the policy being compiled and would require a separate study.

## 9. Limitations and threats to validity

The evaluation is bounded and synthetic. The Phase 1 audit found 12
candidate Storm comparisons, and the Phase 4C validity review admitted
zero empirical weights. Additive directional costs are a synthetic
objective. They do not establish effects on real co-located workloads.
The old size-32 benchmark had a resource-feasibility defect corrected
in the evaluation design by adding witness-feasible instances. The
planted cases introduce their own correlations. The exact solver limit
selects which completed cases have an optimum. Timing is single-CPU and
single-threaded with six pairs per condition. Traced memory excludes some
native workspace, and there are no energy or deployment measurements.

## 10. Conclusion

The experiments demonstrate that a bounded fixed-weight recurrent
circuit can exactly execute an auditable resource- and
interference-aware greedy placement policy on the registered inputs.
The greedy policy often fails on feasible larger cases, and the
current NumPy circuits are substantially slower than their native
references. The strongest result is a reproducible constructive case
study with a measured execution trade-off. The evidence supports a
technical report and does not establish architectural novelty or
deployment advantage.
