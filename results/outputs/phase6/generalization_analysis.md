# What generalizes

1. **Coefficient reuse.** The 314, 433 and 622 coefficient inventories were
   unchanged across size, case, recurrence depth and the two supported
   precisions. Canonical hashing compares values after promotion to float64.
2. **Variable-length input.** Token widths are fixed while token counts grow
   with workloads, pairs and hosts. Code admits up to 32 workloads and hosts.
   Prior stress tests exercise the maximum host ID. The main Phase 5
   generator uses up to eight hosts, and the full joint space is not exhaustively sampled.
3. **Unseen synthetic data.** Five registered categories include shuffled
   order, directed costs, missingness, pressure and adversarial templates.
   At each of 4, 8, 16 and 32 workloads there are 250 cases per architecture
   and precision. Related projections and dtype evaluations are paired.
4. **Size within a bound.** The 32-workload unconstrained and maximum-cost
   cases exercise long trajectories. Exact execution at size 32 coexists
   with poor completion for the cost-aware greedy policy on planted inputs.

The integer resource domain is [0,16] per dimension. Each directed term is
in [0,7]. At most 31 residents give a 434-unit incremental sum and all
32 workloads can contribute up to 6,944 directed units to the full objective.
The ReLU wraparound-free updates depend on the declared bounds. Hard lookup
needs a one-unit squared-distance margin and the conflict head needs a
half-unit preference. The larger priority encoding loses separation in
float16. Increasing recurrence depth increases total work and extends
the path along which any numerical error could propagate.

Missing observations are a genuine feasibility restriction. At 0%, 50%
and 100% availability in the paired synthetic ablation, the native weighted
policy completed 6/32, 9/32 and 19/32 cases. The levels are nested and share
base cases. This study supports reuse on unseen bounded synthetic inputs.
Hardware portability, out-of-domain lengths, arbitrary reals, learned
generalization, empirical interference transfer and real deployment
generalization all require different evidence.
