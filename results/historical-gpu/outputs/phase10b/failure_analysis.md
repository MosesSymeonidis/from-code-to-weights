# Failure analysis

## Illegal rival suppresses the weighted winner

The archived original C-S2-1 remains unchanged. It fails on the historical 6 × 2 input and fresh bounded cases from the same construction. Only host 1 is eligible. At the last arrival there are five residents, with both directed values 7 against each peer. The sole legal host therefore has incremental score 70. Empty host 0 is vetoed yet has finite energy 59, so the pairwise rank suppresses host 1. The legal-bit filter independently prevents host 0 from being selected. The circuit emits dead end even though the oracle completes the schedule.

Five workloads suffice for an occupied score of at most 56, and one host cannot contain a competing vetoed rival. Thus 6 × 2 is minimal for this failure mechanism in the stated integer envelope. The observed failure is a logical rank defect. It causes a false dead end without an illegal assignment or floating-point overflow.

The archived C-range-1 penalty 435 clears all legal scores on N ≤ 32 inputs with costs 0–7 and activation 0–16. At N = 33, the legal occupied score becomes 448 and the same suppression recurs. The fresh sweep shows this failure with the repaired checkpoint at every tested larger size. These are coefficient-domain failures after successful encoding. See `weighted_scale_witness.csv`, `weighted_scale_failures.json` and the earlier historical witness under `outputs/phase10`.

## Assignment-only historical checkpoint does not absorb completion

A-finalv2-2 has correct decisions and final states in free-running scheduled ticks on the new conflict-only set. Completion does not suppress the write on an additional tick. Repeat last workload once on a conflict-free graph after it is assigned. Self-conflict is absent and the previous host is legal. Another write can produce a 2 or a second host in the assignment row, which the canonical decoder rejects. This is an arithmetic value outside the one-hot state contract, even though float64 arithmetic is exact. Under some early dead ends the terminal bit already masks updates. The new counterexample bank retains the smallest observed instance, including a 2 × 2 completed-prefix replay.

## Algorithmic dead ends and valid witnesses

A greedy failure is an exact outcome when the oracle also stops. Capacity-aware test instances reserve a uniquely large host for a later demand, but the greedy first workload consumes capacity there. Interference-aware instances reserve an eligible first host for a later conflicting workload, but greedy spends it earlier. Conflict-aware traps use a path whose first-fit order consumes a third color, embedded with universal clique vertices. This construction is meaningful at N ≥ M + 2. The manifest records feasible alternative placements for the planted and trap cases and checks their constraints. The conflict policy always has a placement when M ≥ N, even for a complete conflict graph.

The placement contract checks conflict, capacity, host eligibility and availability of directed observations. An invalid decoded tensor is separately counted and is never counted as successful termination. The oracle envelope uses integer costs and exact comparisons. The reported constraint counts exclude undecodable states, which have their own column. `failures-*.json` preserves one smallest observed witness per failure category and engine, together with the full input and decoded traces. The separately archived known cases are kept even when another case has the same underlying mechanism.

## Failed synthesis proposals

Several weighted trial candidates found the correct host cost but miswired dead-end latching. A retained dead signal of 1 added to a fresh halt bias of 1 produced 2 on a second tick. The decoder rejected the nonbinary flag. A negative retention alternative cleared the flag and allowed a later write. The candidate archives preserve both defects. For example, `replication/C1-3/candidate-1.json` and `replication/C2-3/candidate-1.json` retain failure traces and the proposed weights. Follow-up proposals corrected the halt coefficients using development diagnostics only.
