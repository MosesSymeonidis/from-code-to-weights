# Phase 10B implementation audit

The unit of comparison is a fixed-order greedy placement transition. Conflict-aware placement selects the first nonconflicting host. Capacity-aware placement also requires two resource components to fit. Interference-aware placement also requires eligibility and both directed observations for every resident, then minimizes the sum of directed incremental costs and activation cost with ascending host index as the tie-breaker. The external order is shared in every comparison. These policies differ from the simulator's optional workload-order heuristics and combinatorial feasibility solver.

## Architecture and coefficient inventory

| Policy and checkpoint | Computational graph | ReLU sites and width per step | Stored scalars | Nonzero |
| --- | --- | --- | ---: | ---: |
| A-S1v2-3 and A-S2v2-3 | Pairwise affine/ReLU | 13 array sites, 6NM + M² + 8M + 2 scalar activations | 42 each | 23 each |
| A-S3v2-3 | Prefix affine/ReLU | 12 array sites, 6NM + 8M + 2 scalar activations | 38 | 19 |
| A-finalv2-2 | Pairwise affine/ReLU, incomplete terminal behavior | 13 array sites, same width as the pairwise model | 42 | 20 |
| B-S2-1 | Pairwise affine/ReLU | 13 array sites, same width as the pairwise model | 42 | 29 |
| C-S2-1 | Pairwise affine/ReLU, illegal-rival penalty 59 | 13 array sites, same width as the pairwise model | 42 | 39 |
| C-range-1 | Pairwise affine/ReLU, illegal-rival penalty 435 | 13 array sites, same width as the original | 42 | 39 |
| Manual attention A/B/C | Typed ten-channel tokens with hard attention and affine/ReLU | 9/14/20 ReLU array sites on the instrumented paths | 314/433/622 | 79/121/185 |
| Manual MLP A/B/C | Padded affine/ReLU with static sums and pairwise winner | 18/22/28 ReLU array sites on the instrumented paths | 1,107 each | 543 each |

The synthesized graph is branched. Its 14 or 15 named coefficient groups are shared across positions and include linear state updates and a scalar absorption coefficient. They do not correspond to 14 or 15 serial layers. The feedforward stages compute occupancy features, legality and cost, ranking, pick, and state write, with the completion branch parallel to the ranking stages. The pairwise rank introduces an additional ReLU stage relative to the prefix matvec. The current forward function evaluates all listed activation sites even when their coefficients are zero. Attention and MLP layer counts in the table use the same definition of counted ReLU sites. The per-bank matrix dimensions, bias rows and shape-dependent activation counts are preserved in `matrix_inventory.json` and `operation_profile.csv`.

The synthesized coefficient bank stays at 38 or 42 entries when evaluated. The static lower-triangular host index bank expands to M² cells and the ephemeral address identity has N² cells. At 32 × 32 the prefix bank and host wiring have 1,062 values, or 2,086 with the concurrent identity. The pairwise bank has 1,066 and 2,090 by the same accounting. The 4C cost arrays hold data, so their cells are charged to input representation and memory rather than coefficients. Manual maps are already physically expanded to the stored dense affine shapes. Their repeated application to tokens or lanes increases work without increasing the coefficient bank.

## Representation and recurrence

- Synthesized input comprises an N × N conflict graph, N × 2 demand, N × M eligibility, two M × N × N × 2 cost/known arrays, an activation scalar, and M × M lower-triangular host priority. The current clock address selects a row by workload ID, without consulting feasibility. Recurrent state comprises N × M assignment bits, M × 2 balances and one dead-end bit. The decoder reads one-hot assignments, counts placed workloads and validates resources. The raw recurrence forms a gated one-hot write, an affine debit and a dead-end update.
- In the prefix circuit, lower-triangular matvec counts earlier legal hosts. In the pair circuit, affine energy plus the earlier-host bit flows through pairwise ReLU differences and a row sum. A legal host gets a positive pick only when no rival beats it. All arithmetic uses NumPy float64 for these checkpoints.
- Manual attention stores workload, edge, host and controller tokens. It retrieves a peer assignment and aggregates blockers with hard attention. Weighted attention adds M × N² × 4 directed inputs and M × N × 3 eligibility tokens. The rank tie-breaker is packed into the logits. The existing MLP stores a padded assignment, one-hot controller state and inference-time registers. Its M × N × N × 4 analog is padded to 32³ × 4. Pairwise affine comparisons and gated ReLUs implement its winner.
- Manual public encoders accept 1–32 workloads and hosts. Capacity and weighted manual policies require integer demands and capacities in 0–16; the weighted policy requires each observed direction in 0–7 and activation in 0–16. Phase 10 arrays have dynamic dimensions and no corresponding input guard. The documented evaluation envelope uses the same integer limits, and unchecked shape acceptance does not imply correctness. Phase 10B includes explicit outside-size adversaries. See `generalization_results.csv` and `weighted_scale_witness.csv`.

## Inference provenance

The synthesized module imports NumPy and dataclasses. `step` contains broadcast affine arithmetic, ReLU, static reductions, array views, and the clock-based read. Its two branches test the architecture name and completion support. Host selection is the output of the numerical rank and pick operations. The driver supplies workload order and decodes or stops on the emitted state. The priority matrix and workload identity contain positional information only. Coefficient loading and scenario encoding are outside `step`, and weight arrays are read-only. Native code and oracle diagnostics are invoked by experiment scripts, never by neural inference. No scenario lookup table, out-of-network placement planner, external model call, or weight update occurs during inference.

Conflict-aware and capacity-aware policies are timed only against their policy equivalents, and the two weighted checkpoints remain separate throughout. The original penalty of 59 permits a rejected rival to suppress the sole legal host. The archived penalty of 435 makes every rejected host worse than legal occupied scores through N = 32, whose maximum is 434, and the largest vacant score is 16. The 33-workload legal score of 448 exceeds that repaired suppression penalty. Both variants still use the same kernel and parameter count.

The source for the pruned experimental copy is `optimize.py`. It eliminates the dormant interference and capacity branches of A-S3v2-3 under the conflict-policy input contract and reuses one static identity. It was evaluated separately with no edits to the historical checkpoint.

## Separate architecture-assisted weighted design

The independent weighted S3 arm uses a copied architecture. It replaces the finite veto offset with a bounded comparison followed by a legal-rival mask. For integer margin \(d\), \(\operatorname{ReLU}(d)-\operatorname{ReLU}(d-1)\) is the bit for \(d>0\). The candidate–rival margin combines cost difference and earlier-host priority. A subsequent ReLU conjunction counts only legal rivals. The learned rank parameters still occupy four scalars. The fixed gate introduces extra array operations, so an equal weight count does not imply an equal cost. This construction is distinct from the two archived Phase 10 weighted circuits and from their measured CPU performance.
