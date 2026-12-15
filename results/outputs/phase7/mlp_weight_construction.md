# Analytical MLP weights

Let R(x)=max(x,0), J(x)=R(x)−R(x−1), and Gₖ(x,b)=R(x+kb−k).
On integer inputs, J(x) tests x≥1. On 0≤x≤k and binary b, Gₖ(x,b)=bx.
The gates use k of 1, 7 or 16. Gₖ has affine row [1,k] and bias −k.
J has first-layer weights [1,1], biases [0,−1] and second-layer
weights [1,−1]. The fixed reducer uses 32 unit weights. Rank ties use a
fixed strict lower-triangular host bias. Other wiring has unit or signed
unit coefficients, binary input fan-out, static permutations and residual
identities. The stored numeric templates are exported in mlp_weights.json.
The implementation expands these templates across all padded slots and
reports computational costs for their uses.

1. **Read.** Gate the one-hot pointer by running status. Gate rows of
   conflict, eligibility and demand by that bit and sum the padded rank
   axis. The corresponding current row is selected without an indexed
   gather. Intersect the current conflict vector with the one-hot
   assignment matrix and reduce residents. J converts each resulting
   count to a conflict bit.
2. **Capacity.** Apply J(d−B) componentwise, where B is the remaining
   balance. Add the shortage bits to conflict and static rejection.
   The selected host alone receives G₁₆(d,choice) as a debit.
3. **Interference.** Membership of a victim/resident/host triple is
   R(pointerᵢ+assignmentⱼₕ−1). Each of the two raw costs is gated by
   G₇ with R(membership+known−1). Separately, R(membership−known)
   counts missing directions. Reduce both victim and resident axes.
   Activate the penalty only if R(1−occupancy) is one. J on the sum of
   rejection counts and static/resource/conflict violations yields a
   binary rejection bit.
4. **Choose.** For candidate h and rival k, J(scoreₕ−scoreₖ+1[k<h])
   tests whether k outranks h. Gate the bit by rival legality. A legal
   candidate wins exactly when its count of better legal rivals is
   zero. A zero vector means there is no legal host. For A/B all
   scores are zero, giving lowest legal host ID. This makes no
   large packed priority and requires no attention or external argmin.
5. **Write.** Gate the current one-hot pointer by each chosen host
   and add to the assignment. Subtract the gated debit from balances.
   Shift the pointer by one using a static permutation and apply the
   shift only when a winner exists. Update running/done/dead-end
   status by affine residual writes, using the last-rank and advance
   bits. Terminal status makes the selected current vector zero,
   hence all real hosts become ineligible and decision registers stay fixed.

The supported bounds remain 32 workloads and hosts, resource quantities
0–16, directional cost 0–7 and activation penalty 0–16. An incremental
weighted sum is at most 434. The integer score-difference test stays
within small integer magnitudes, unlike the attention-based packed
priority. The primitive tests cover all integer differences from
−450 to 450, gate ranges, equal scores and the known attention rounding
case. Recurrent tests include the 434-unit accumulation and an 11-job
trace with 32 host slots where host 32 scores 63 against host 1 at 64.
Float16 is experimental and its success on these tests is specific to
this construction's split comparison and recorded arithmetic backend.
The network has no data-dependent weights and no trainable parameters.
