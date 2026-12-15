# Frozen circuit registry

The [JSON registry](circuits/registry.json) resolves the 19 public circuit IDs to original executables and archived coefficient records. Use the JSON Pointer in each record to read the bank directly. An empty pointer means the whole coefficient file. The record index selects a bank from an existing frozen bundle. Historical file digests and historical runtime circuit digests have separate types. The SHA-256 of each file in the release appears in the release checksums.

| Method | A | B | C |
|---|---|---|---|
| PA | LoopedPlacement | CapacityPlacement | InterferencePlacement |
| PM | PlacementMLP, conflict mode | PlacementMLP, capacity mode | PlacementMLP, interference mode |
| S1 | A-S1v2-3 | B1-1 | C1-3 |
| S2 | A-S2v2-3 | B-S2-1 | C-range-1 |
| S3 | A-S3v2-3, prefix | B3-1, prefix | C3-1, masked rank |
| S3-Pruned | pruned-A | — | — |
| S3-Opt | pilot A | pilot B | pilot C, arbitrary or structured |

The 15-configuration archived correctness bundle uses the pruned prefix implementation in the A/S3 slot. The registry exposes both the original prefix and its benchmark specialization. The selected C/S2 bank has the archived range correction. The earlier finite veto bank is in `outputs/phase10/checkpoints/C-S2-1.json` and remains available for the archived failure analysis.

## Inputs, state, and arithmetic

A takes an ordered workload permutation and a symmetric conflict graph. B adds two integer demand and capacity components. C adds an eligibility matrix, directional costs with explicit absence, and an activation penalty. The replay example JSON contains the exact field names. Structured S3-Opt C adds two factor arrays in workload-by-host order. The structured directional cost is `(tx[i,h] + rx[j,h]) mod 8`. An explicit zero observation is valid. An absent direction vetoes placing workloads together in the weighted policy.

The decoded trajectory consists of assignments indexed by workload ID (−1 means unassigned), the pointer, scheduling status, and two residual resources per host. PA uses workload, edge, host and controller tokens with hard attention. PM uses padded assignment and controller channels. Synthesis encodes the assignment as an N×M bit array, plus M×2 balances and a dead bit. S3-Opt uses indexed assignments and updates tensor state with cached blockers for A/B or per-host histograms for structured C. Arbitrary C uses packed directional entries.

At each tick, compute a host legality bit from conflicts and any applicable capacity, eligibility and observation checks. A/B select the smallest legal index. C selects the legal host with minimum directed cost sum plus activation penalty for an empty host, with ascending host index breaking ties. State commits are gated by activity and winner selection. For the prefix method the count of earlier legal hosts is a strict lower-triangular matrix product. The pairwise method applies affine/ReLU score comparisons and a rival reduction. Masked rank uses a positive-integer indicator `ReLU(d) - ReLU(d-1)` and gates contributions by rival legality. The pruned prefix drops unused capacity and interference branches. These descriptions summarize the original source paths referenced by the registry.

The public PA and PM encoders accept up to 32 workloads and 32 hosts. The baseline numerical contract uses demand and balance in 0–16, observed weighted directions in 0–7, and activation in 0–16. Synthesis kernels allocate dynamic shapes, with bounds depending on the bank and representation. For C-range-1, the 435 veto margin covers the bounded worst legal occupied cost of 434 at N=32 and can fail at N=33. Weighted PA has a documented float16 ranking collision. These are bounded experimental results. Larger S3-Opt and trace shapes are recorded by representation, device and admission status in the final coverage files. [Implementation and gate analysis](outputs/phase10b/implementation_audit.md)

```mermaid
flowchart LR
  I[Packed static inputs and workload address] --> L[Legality and score]
  S[Assignment, balance and control state] --> L
  L --> R[Attention choice, pair rank or prefix]
  R --> G[Gated commit and terminal update]
  S --> G
  G --> S
  G --> D[Decode placement trajectory]
```

The diagram is a derived stage-level view. S3-Opt has separate arbitrary and structured execution paths in the same batched implementation. The executable implementations define operator ordering.

## Derived architecture files

`circuits/architecture/` contains a JSON syntax tree and DOT static call graph per shared implementation. Run `python circuits/export.py OUT` to recreate them. The exporter decodes each JSON syntax tree and compares the complete AST and compiled code object against the original. The DOT view summarizes static calls and cannot show runtime shape, dynamic dispatch or a complete lowered tensor graph. The original source remains the executable definition.

[Expected decoded trajectories](circuits/expected-trajectories.json) were generated during the CPU smoke pass from the conventional references. In the historical S3-Opt batched trace API, the extra terminal sample is represented by a repeat of the final state. The qualification tests compare the exported trajectories under that API.
