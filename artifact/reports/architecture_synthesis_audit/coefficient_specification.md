# Pair-v2 coefficient inventory

Each bracket is ordered by zero-based checkpoint index. The role column lists all 42 slots in order. Values come from the archived 4A S1/S2, 4B and 4C banks, including explicit zeros. The equations and notation are in [architecture specification](architecture_specification.md).

| Group (width) | Slot roles in order | A-S1v2-3 / A-S2v2-3 | B-S2-1 | C-S2-1 |
|---|---|---|---|---|
| conflict (3) | Resident weight, graph-edge weight, bias in the occupied-conflict hinge | [1,1,-1] | [1,1,-1] | [1,1,-1] |
| deficit (3) | Demand weight, residual balance weight, per-resource bias | [0,0,0] | [1,-1,0] | [1,-1,0] |
| missing (3) | Resident weight, known-direction weight, per-direction bias | [0,0,0] | [0,0,0] | [1,-1,0] |
| gate_cost (2) | Raw directional-cost weight, nonresidency offset | [0,0] | [0,0] | [1,-7] |
| idle (2) | Occupancy-count weight, idle hinge bias | [0,0] | [0,0] | [-1,1] |
| gate_idle (2) | Activation-price weight, nonidle offset | [0,0] | [0,0] | [1,-16] |
| legal (5) | Base legality bias, conflict-veto weight, summed-deficit weight, missing-count weight, ineligibility weight | [1,-1,0,0,0] | [1,-1,-1,0,0] | [1,-1,-1,-1,-1] |
| rank (4) | Illegal-host energy barrier, candidate-energy weight, rival-energy weight, earlier-rival tie-bias weight | [1,1,-1,1] | [1,1,-1,1] | [59,1,-1,1] |
| pick (3) | Candidate legality weight, aggregated rivals weight, combined dead/completed veto weight | [1,-1,-1] | [1,-1,-1] | [1,-1,-1] |
| write (3) | Winner weight, workload-address weight, conjunction bias | [1,1,-1] | [1,1,-1] | [1,1,-1] |
| subtract (3) | Workload demand weight, selected-host weight, debit hinge bias | [0,0,0] | [1,16,-16] | [1,16,-16] |
| retain (3) | Old assignment multiplier, old balance multiplier, gated debit multiplier | [1,1,-1] | [1,1,-1] | [1,1,-1] |
| halt (3) | Old dead-bit weight, baseline dead-end bias, winner-count weight | [0,1,-1] | [0,1,-1] | [0,1,-1] |
| complete (2) | Centered total assignment count weight, completion hinge bias | [1,1] | [1,1] | [1,1] |
| absorb (1) | Completion-to-dead-bit preactivation weight | [-1] | [-1] | [-1] |

## Why these are synthesis slots

A PA projection coefficient or PM gate constant was assigned while deriving its operation from the policy. Examples are PA's 33-point rejection stride and PM's gate row [1,K,−K] for K in {1,7,16}. The pair-v2 bank exposes corresponding arithmetic decisions to candidate updates. A fixed slot can be zero during early proposals and then acquire its policy role. S2's template expansion can produce the same bounded gate algebra as PA or PM. The method differs in how and when this vector enters a bank, including initialization, proposal feedback and candidate selection. Coinciding numerical values do not identify the construction protocol.

The feature, ranking, write and recurrence groups form a branched graph. The store has 15 vectors and 42 scalar slots, counting bias and zero entries. Array ReLU sites number 13 for pair-v2. The retain update is affine and absorption joins the halt ReLU. The constant 1, complement operations, sums, resident-axis view, workload address, and earlier-host matrix are structural. Their cost is independent of checkpoint slot counting.

Pair removes `complete` and `absorb` (39). Prefix removes `rank` as well (35). Prefix-v2 restores the terminal groups (38). Masked-rank-v2 retains all 42 entries, with rank slot 0 controlling saturation width rather than adding an illegal score barrier. The pruned prefix copies 18 entries from A-S3v2-3. C-range-1 changes only rank slot 0 to 435. See `outputs/phase10/circuit.py:57–88,90–132`, `outputs/phase10/checkpoints/`, and `outputs/phase10b/replication/weighted_assisted_architecture.py:109–114`.

PA stores dense affine projection/maps including explicit zeros and bias rows (314/433/622 for 4A/B/C; 79/121/185 nonzero). PM stores 1,107 scalar entries (543 nonzero), including the 33×32 tie map, 33×1 sum map, three 3×1 gate maps, 2×2 positive-step feature map, 3×1 step-collapse map and 1×2 constant map. These counts use the actual objects, not expanded untied network matrices or runtime arrays. Phase 10 array broadcasting applies the same coefficients across hosts, resources, directions, workloads, host pairs and every tick. See `outputs/phase10b/implementation_audit.md:5–20` and `src/bp_wsp/wsp/circuits.py:6–29`.
