# Formal model

Let N workloads and M hosts lie in [1,32]. Let π be a permutation of workload IDs and r(i) its one-based inverse rank. The symmetric binary conflict matrix G has a zero diagonal. CPU and memory demands dᵢ and original capacities Cₕ are two-vectors in {0,…,16}². Static eligibility Eᵢₕ is binary. In 4C, directed costs vᵢⱼₕ are integers in [0,7], separate from observation bits kᵢⱼₕ. A zero placeholder for an unknown direction has k=0. A known zero has k=1. The uniform activation penalty λ is an integer in [0,16].

The decision state is (a,B,p,s). Assignment aᵢ is a one-based host or zero for unassigned. Bₕ is the remaining CPU and memory, p is the next rank, and s is running, done or dead end. Initially all assignments are zero, B=C, p=1 and s is running. The 4A encoder also permits a valid preassigned prefix. A successful transition writes aᵢ=h, debits Bₕ by dᵢ where applicable, and increments p. It reports done on the last successful commit. An empty legal set reports dead end without changing the assignment, balances or pointer. A terminal state's decision fields are absorbing. Diagnostics are scratch outputs and may recompute after termination.

For current workload i=π[p], the resident set on h is Rₕ={j:aⱼ=h}. The three policies extend one another as follows.

| Version | Legal host | Selection |
|---|---|---|
| 4A | Gᵢⱼ=0 for every j in Rₕ | Lowest host index |
| 4B | 4A condition and Bₕ≥dᵢ componentwise | Lowest host index |
| 4C | 4B condition, Eᵢₕ=1 and both kᵢⱼₕ=kⱼᵢₕ=1 for all residents | Lexicographic minimum of (score, host index) |

The 4C score is λ·1[Rₕ empty] plus Σⱼ∈Rₕ(vᵢⱼₕ+vⱼᵢₕ). On a valid complete placement, summing step increments gives λ times the number of active hosts plus the sum over all directed co-located pairs. This is the objective used in optimization comparisons. It is additive by definition, including for placements with three or more workloads. The greedy transition does not minimize the global objective.

## Token operations

- **Tokens.** Width-ten workload tokens carry ID and ID², rank, assignment and assignment². The extension carries demand and rank². Ordered edge tokens carry victim rank, peer ID and conflict bit. Host tokens carry ID and ID², balances, and in 4C the activation penalty and diagnostics. A control token carries p, N and s. The 4C per-host static banks carry two raw directed values and two known bits per ordered edge, plus rank/rank² and eligibility per workload.
- **Attention.** Typed heads apply fixed affine Q/K/V projections. Hard attention selects the value at the largest dot product. Indexed retrieval uses 2xy−y², maximized uniquely at y=x when present. Single-source heads broadcast controller fields. Typed routing depends on token families and shapes. One 4C head computes unnormalized QKᵀV with unit keys and queries within each host group, so it sums projected values.
- **Conflict.** The current-rank conflict flag is gated by absolute rank distance. Host attention scores a peer by 2haₖ−aₖ²+hit/2. The winner's hit is suppressed unless its assignment equals h.
- **Resources.** R(x)=max(0,x). An integer shortage is R(d−B)−R(d−B−1). The saturated sum of both shortage bits and the conflict bit indicates 4B rejection. ReLU-gated residual subtraction debits the chosen host.
- **Interference.** Membership m=R(1−|r(i)−p|−|aⱼ−h|). The projected values for each direction are R(v+7m+7k−14) and R(m−k). The unit sum head returns both cost subtotals, missing counts and resident count. Rank retrieval yields static eligibility. Activation adds R(λ+16R(1−|Rₕ|)−16). Saturation of the total rejection count yields a binary rejection bit b.
- **Selection and write.** 4A/4B maximize −h−33b. 4C maximizes −h−33·score−14883b. Controller projections gate advance and terminal status. The write uses rank equality and advance. A gated difference of the new and old assignment channels updates exactly one workload. Host equality and advance similarly gate the resource debit. These operations are affine/ReLU or attention. Python initializes tokens, performs static routing, executes the recurrence and decodes results.

Source anchors are src/bp_wsp/wsp/{encoding,circuits,model,capacity,interference}.py. The fixed coefficients and matrices appear in ../phase5/frozen_weights.json.
