# Numerical coefficient supplement

Bank files enumerate each stored entry, including explicit zeros and bias slots. Matrix rows use source order. Weighted slots are indexed from zero within each named group. SHA-256 values identify the archived source files or the named manual banks.

| File | Coverage |
|---|---|
| [PA banks](pa_coefficients.json), [PA matrix inventory](pa_coefficient_groups.csv) | Original, Phase 8 padded and Phase 9 Type C banks, including unused matrices, explicit zeros and bias rows. Phase 9 Type B reuses the original banks. |
| [PM bank](programmed_mlp_coefficients.json), [PM slots](pm_coefficient_slots.csv) | All 1,107 dense positions in each policy bank and both archived dtypes. The Phase 13 packed bank carries 1,074 positions because two unused zero bias rows are omitted. |
| [Weighted banks](weighted_coefficients.json), [Weighted slots](weighted_coefficient_slots.csv) | Phase 10 selected aliases and all 55 Phase 10B selected replication checkpoints, and the union of synthesized models in Phase 11 and Phase 13, with exact source identities. |

## Complete pair-v2 policy example

These four banks share the same 15 vectors and 42 positions. The encoder supplies policy-appropriate inputs, including zero demands for A. A/B zero out interference and activation and ignore static eligibility. B adds deficit veto and debit. C adds missingness and eligibility veto, resident cost and vacant-host charge. The original C bank and its range-adjusted derivative differ only at rank slot 0.

| Group | A-S2v2-3 (A) | B-S2-1 (B) | C-S2-1 (C historic) | C-range-1 (C adjusted) |
|---|---|---|---|---|
| conflict | [1, 1, -1] | [1, 1, -1] | [1, 1, -1] | [1, 1, -1] |
| deficit | [0, 0, 0] | [1, -1, 0] | [1, -1, 0] | [1, -1, 0] |
| missing | [0, 0, 0] | [0, 0, 0] | [1, -1, 0] | [1, -1, 0] |
| gate_cost | [0, 0] | [0, 0] | [1, -7] | [1, -7] |
| idle | [0, 0] | [0, 0] | [-1, 1] | [-1, 1] |
| gate_idle | [0, 0] | [0, 0] | [1, -16] | [1, -16] |
| legal | [1, -1, 0, 0, 0] | [1, -1, -1, 0, 0] | [1, -1, -1, -1, -1] | [1, -1, -1, -1, -1] |
| rank | [1, 1, -1, 1] | [1, 1, -1, 1] | [59, 1, -1, 1] | [435, 1, -1, 1] |
| pick | [1, -1, -1] | [1, -1, -1] | [1, -1, -1] | [1, -1, -1] |
| write | [1, 1, -1] | [1, 1, -1] | [1, 1, -1] | [1, 1, -1] |
| subtract | [0, 0, 0] | [1, 16, -16] | [1, 16, -16] | [1, 16, -16] |
| retain | [1, 1, -1] | [1, 1, -1] | [1, 1, -1] | [1, 1, -1] |
| halt | [0, 1, -1] | [0, 1, -1] | [0, 1, -1] | [0, 1, -1] |
| complete | [1, 1] | [1, 1] | [1, 1] | [1, 1] |
| absorb | [-1] | [-1] | [-1] | [-1] |

The 59 barrier is insufficient for the full 32-workload input envelope. At the stated integer limits, a legal score is at most max(16, 14(N−1)). The 435 barrier clears 434 at N=32. This comparison addresses the rank mechanism under the bounded arithmetic assumptions. C1-3 stores 512, and C3-1 repurposes the same slot as comparator saturation width. The pruned A bank drops rank, resources and weighted feature groups and keeps 18 entries.

## Primary comparison and pilot banks

Additional replication banks are indexed by trial ID in the complete JSON and CSV.

| Policy | Name | Graph | Slots | Source |
|---|---|---|---:|---|
| 4a | A-S1-2 | pair | 39 | [Checkpoint](../../outputs/phase10/checkpoints/A-S1-2.json) |
| 4a | A-S1v2-3 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10/checkpoints/A-S1v2-3.json) |
| 4a | A-S2-2 | pair | 39 | [Checkpoint](../../outputs/phase10/checkpoints/A-S2-2.json) |
| 4a | A-S2v2-3 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10/checkpoints/A-S2v2-3.json) |
| 4a | A-S3-2 | prefix | 35 | [Checkpoint](../../outputs/phase10/checkpoints/A-S3-2.json) |
| 4a | A-S3v2-3 | prefix-v2 | 38 | [Checkpoint](../../outputs/phase10/checkpoints/A-S3v2-3.json) |
| 4a | A-final-2 | pair | 39 | [Checkpoint](../../outputs/phase10/checkpoints/A-final-2.json) |
| 4a | A-finalv2-2 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10/checkpoints/A-finalv2-2.json) |
| 4a | F3-1 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10b/replication/F3-1/candidate-1.json) |
| 4a | S2-1 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10b/replication/S2-1/candidate-1.json) |
| 4a | S3-1 | prefix-v2 | 38 | [Checkpoint](../../outputs/phase10b/replication/S3-1/candidate-1.json) |
| 4a | pruned-A | pruned | 18 | [Checkpoint](../../outputs/phase10b/pruned_A_checkpoint.json) |
| 4b | B-S2-1 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10/checkpoints/B-S2-1.json) |
| 4b | B1-1 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10b/replication/B1-1/candidate-1.json) |
| 4b | B2-1 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10b/replication/B2-1/candidate-1.json) |
| 4b | B3-1 | prefix-v2 | 38 | [Checkpoint](../../outputs/phase10b/replication/B3-1/candidate-1.json) |
| 4c | C-S2-1 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10/checkpoints/C-S2-1.json) |
| 4c | C-range-1 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10/checkpoints/C-range-1.range.json) |
| 4c | C1-1 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10b/replication/C1-1/candidate-1.json) |
| 4c | C1-3 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10b/replication/C1-3/candidate-2.json) |
| 4c | C2-1 | pair-v2 | 42 | [Checkpoint](../../outputs/phase10b/replication/C2-1/candidate-1.json) |
| 4c | C3-1 | masked-rank-v2 | 42 | [Checkpoint](../../outputs/phase10b/replication/C3-1/candidate-1.json) |
