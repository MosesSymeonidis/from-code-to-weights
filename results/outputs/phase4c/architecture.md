# Phase 4C recurrent architecture

The LoopedWSP-inspired circuit extends Phase 4B's typed hard-attention and
affine/ReLU block. Workload, edge, host and controller tokens retain width 10.
For each host, a static N²-token cost bank stores forward cost, reverse cost
and two independent observation bits. A separate N-token bank contains
workload order rank, its square, and that host's static eligibility bit.
The encoder copies raw observations in both index orientations. Unknown
slots carry a zero placeholder with the known bit clear.

The existing hard-attention projections retrieve peer assignments and the
current workload's requirements. Resource/conflict rejection, controller,
assignment write and CPU/memory debit reuse the Phase 4B construction.
A new head reads static eligibility by rank. The weighted host-selection
stage takes the raw banks and the same recurrent assignments on every pass.
Previous blocks retain their coefficients and decision policies.

Each outer iteration computes every host's aggregates in parallel. The
sum head uses unnormalized dot-product attention with constant unit keys
and queries and a projected value vector. Static host grouping prevents
cross-host mixing. This adds O(MN²) work and persistent input storage per
step alongside the inherited O(N³ + MN²) dense attention. There is no
inner recurrent loop. Python supplies arrays, static routing and the
bounded outer loop. No Python scores or dynamic eligibility masks enter
the model. The block is a non-standard transformer with typed hard
attention, a sum head, residual writes and no layer normalization.

The verified scope is 1–32 workloads and hosts, 0–16 integer CPU/memory
units, binary conflicts and eligibility, costs 0–7 per directed term,
and a uniform activation penalty of 0–16 including the default case 8.
Assignment order is a supplied permutation. The model starts empty and
implements one fixed-order greedy workload assignment per successful
iteration. A dead end terminates without claiming global infeasibility.
