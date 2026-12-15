# Phase 10B — CPU performance, scalability and robustness

Agent-guided weight synthesis produced small fixed-weight neural circuits on the supplied affine/ReLU architecture without gradient training. The evidence supports a bounded existence claim for equivalent policies: the conflict-aware and capacity-aware checkpoints and the separately repaired weighted checkpoint can execute faster than the manual neural baselines on the measured CPUs, with far fewer stored weights. Conventional scheduling remains faster. The unweighted checkpoints also allocate more peak memory than their manual neural baselines. The original weighted checkpoint fails legal bounded inputs and is excluded from the correctness-qualified claim.

## RQ1–2. CPU performance and memory

Medians below are across the per-scenario medians at 32 × 32. Encoding and decoding are included in end-to-end latency. Peak memory is separately traced. The original weighted row uses only the scenarios it passed, so compare it with other engines through the paired ratios.

| Policy | Engine | Cases | End-to-end ms | Compute ms | Encode ms | Decode ms | Peak MiB | Mutable KiB | Static input KiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conflict | Native | 6 | 0.254 | 0.214 | 0.00722 | 0.0174 | 0.0108 | 2.43 | 0 |
| Conflict | Compiled C | 6 | 0.418 | 0.119 | 0.227 | 0.0558 | 0.0213 | 0.375 | 8.25 |
| Conflict | Attention | 6 | 24.9 | 21.4 | 1.4 | 2.07 | 0.502 | 5.08 | 80 |
| Conflict | MLP | 6 | 20.8 | 12.7 | 0.358 | 7.72 | 0.134 | 10 | 16.8 |
| Conflict | Synthesized | 6 | 16.8 | 9.72 | 0.398 | 6.62 | 1.17 | 8.51 | 1.05e+03 |
| Capacity | Native | 6 | 0.288 | 0.256 | 0.00664 | 0.0128 | 0.0145 | 2.43 | 0 |
| Capacity | Compiled C | 6 | 0.416 | 0.0849 | 0.219 | 0.0959 | 0.0253 | 0.375 | 8.25 |
| Capacity | Attention | 6 | 23.7 | 18.5 | 1.5 | 3.47 | 0.54 | 5.08 | 80 |
| Capacity | MLP | 6 | 15.4 | 9.74 | 0.353 | 5.24 | 0.112 | 10 | 16.8 |
| Capacity | Synthesized | 6 | 11.7 | 6.92 | 0.378 | 4.43 | 1.15 | 8.51 | 1.05e+03 |
| Interference | Native | 8 | 6.85 | 6.76 | 0.0107 | 0.0457 | 0.0222 | 2.43 | 0 |
| Interference | Compiled C | 8 | 15.8 | 0.173 | 15.3 | 0.168 | 0.157 | 0.375 | 136 |
| Interference | Attention | 8 | 463 | 344 | 159 | 7.3 | 6.82 | 5.08 | 1.13e+03 |
| Interference | MLP | 8 | 182 | 124 | 64.5 | 10.5 | 2.85 | 10 | 1.04e+03 |
| Interference | Synthesized | 7 | 68.4 | 12.3 | 46.5 | 8.01 | 1.17 | 8.51 | 1.05e+03 |
| Interference | Repaired | 8 | 64.6 | 11.6 | 44.1 | 7.48 | 1.17 | 8.51 | 1.05e+03 |

### Paired speedups and conventional gaps

Each neural speedup divides baseline by synthesized time. The conventional gap reverses this ratio, so a larger gap means conventional code was faster. Brackets show the scenario-level bootstrap interval for neural speedups where at least six pairs were available.

| Policy and target | Attention speedup | MLP speedup | Slower than Python | Slower than compiled C |
| --- | ---: | ---: | ---: | ---: |
| Conflict / Synthesized | 1.49× [1.46, 1.52] | 1.24× [1.22, 1.27] | 65.71× | 39.80× |
| Capacity / Synthesized | 2.04× [1.99, 2.33] | 1.31× [1.18, 1.31] | 31.14× | 23.78× |
| Interference / Synthesized | 6.44× [3.54, 8.33] | 3.00× [1.66, 3.26] | 9.33× | 5.10× |
| Interference / Repaired | 7.18× [3.45, 7.98] | 3.07× [1.62, 3.31] | 9.20× | 5.26× |

Across the correctness-qualified checkpoints and shape/baseline cells, 70/72 paired median comparisons favored the synthesized circuit. The full table retains low-pressure, high-pressure, clique, tie, planted and greedy-trap cases, plus the weighted dense and veto-rival cases. Shape and policy remain separate in the primary estimates. The compiled C baseline also pays for packing and ctypes transitions. At small unweighted sizes the native Python oracle is a short resident scan and can beat that wrapper. Both conventional paths avoid dense neural feature banks and host-by-host tensor updates.

The per-case table also includes deployment time and stage breakdown. See [CPU measurements](cpu_performance.csv), [paired estimates](paired_speedups.csv), [memory](memory_results.csv), [raw repetitions](raw_timing.csv) and [host environment](environment.txt).

## RQ3. Robustness and small-domain equivalence

Four principal square cells each use 1,000 unique scenarios per policy, with another 130 at 8 × 4. The historical 6 × 2 witness is kept separate. The table includes the full decoded state and holds after greedy termination.

| Policy | Engine | Independent scenarios | Exact transitions | Exact final states | Correct termination | Valid complete | Oracle complete | Violating transitions | Invalid decodes (cases) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conflict | Compiled C | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 4,089 | 4,089 | 0 | 0 |
| Conflict | Attention | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 4,089 | 4,089 | 0 | 0 |
| Conflict | MLP | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 4,089 | 4,089 | 0 | 0 |
| Conflict | Synthesized | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 4,089 | 4,089 | 0 | 0 |
| Conflict | Historical final-only | 4,130 | 61,081/65,170 | 4,130 | 41 | 4,089 | 4,089 | 0 | 4,089 |
| Capacity | Compiled C | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 2,641 | 2,641 | 0 | 0 |
| Capacity | Attention | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 2,641 | 2,641 | 0 | 0 |
| Capacity | MLP | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 2,641 | 2,641 | 0 | 0 |
| Capacity | Synthesized | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 2,641 | 2,641 | 0 | 0 |
| Interference | Compiled C | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 2,614 | 2,614 | 0 | 0 |
| Interference | Attention | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 2,614 | 2,614 | 0 | 0 |
| Interference | MLP | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 2,614 | 2,614 | 0 | 0 |
| Interference | Synthesized | 4,130 | 64,694/65,170 | 3,892 | 3,892 | 2,376 | 2,614 | 0 | 0 |
| Interference | Repaired | 4,130 | 65,170/65,170 | 4,130 | 4,130 | 2,614 | 2,614 | 0 | 0 |

New C-S2-1 early dead ends reproduced the historical illegal-rival suppression mechanism. The frozen repair retains zero violations and agreement on the sampled bounded cases. Historical final-only A loses absorption even when its final assignment and residual state match. A greedy dead end agrees with the oracle when the implementation reaches the same state, even for scenarios with a retained feasible witness.

### Exhaustive legal-prefix checks

| Policy | 2 × 2 | 3 × 2 | 3 × 3 |
| --- | ---: | ---: | ---: |
| Conflict | 24/24 | 444/444 | 1,290/1,290 |
| Capacity | 264/264 | 8,184/8,184 | 41,160/41,160 |
| Interference | 6,768/6,768 | 11,008/11,008 | 33,792/33,792 |

The exhaustive domains enumerate symmetric conflict graphs. Conflict-only uses zero resources. Capacity uses scalar demand and capacity in {0,1} with every workload order. Weighted uses two small resource profiles, binary activation, both orders at 2 × 2 and forward/reverse order for three workloads. At 2 × 2 each of the four host-specific directions independently takes missing, 0 or 1. At three workloads the ternary value is shared by both directions and by hosts for each unordered pair. Both free-running schedules and all legal prefixes are checked. These are exact finite enumerations with separate domains, not a proof on the public integer envelope.

## RQ4. Unchanged-weight generalization

The public attention and manual MLP encoders reject every requested shape beyond their existing 32-per-axis limit. Phase 9 established separate attention Type B and Type C cases with representation or coefficient changes. Phase 10B keeps all public manual encoders and coefficients unchanged. Dynamic shapes let the synthesized models run all requested sizes through 128 × 128. The selected conflict and capacity models agreed on the sampled large cases. Capacity, pairwise legality and prefix priority remained numerically well behaved on these samples. The synthesis architecture avoids packing absolute host indices into scalar rank logits.

Both frozen weighted variants can accept wider arrays, but their accepted shapes are larger than their validated correctness envelope. Seven relatively sparse large-scale fixtures per shape can miss the problem. Deliberately occupying a sole legal host produces the original failure at six workloads and the repaired failure at 33. At N = 33, 32 residents contribute 448, exceeding the illegal rival’s energy 435. The same test fails for the repaired checkpoint at the larger sampled sizes. The repair is safe against this ranking mechanism through 32 workloads in the documented bounds. Evidence on 128 hosts is sampled, and the pairwise rank still costs O(M²).

## RQ5–6. Independent synthesis and feedback

The separately architected weighted S3 copies use a saturated integer comparator and mask illegal rivals before summation. Their frozen selected banks matched 35/35 deliberate high-cost witness runs through 128 × 128. This is an exploratory new architecture, outside the unchanged-checkpoint result and the main CPU timing comparison.

| Policy | Strategy | Feedback | Completed | Held-out success | Median proposals | Stored scalars | Median elapsed s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Conflict | S1 | F1 | 5 | 5/5 | 1 | 42 | 42 |
| Conflict | S1 | F2 | 5 | 5/5 | 1 | 42 | 48.6 |
| Conflict | S1 | F3 | 5 | 5/5 | 1 | 42 | 48.3 |
| Conflict | S2 | F3 | 5 | 5/5 | 1 | 42 | 75.3 |
| Conflict | S3 | F3 | 5 | 5/5 | 1 | 38 | 224 |
| Capacity | S1 | F3 | 5 | 5/5 | 1 | 42 | 44.4 |
| Capacity | S2 | F3 | 5 | 5/5 | 1 | 42 | 47.2 |
| Capacity | S3 | F3 | 5 | 5/5 | 1 | 38 | 49.6 |
| Interference | S1 | F3 | 5 | 5/5 | 1 | 42 | 44 |
| Interference | S2 | F3 | 5 | 5/5 | 1 | 42 | 54.6 |
| Interference | S3 | F3 | 5 | 5/5 | 1 | 42 | 42.4 |

55 selected trials used fresh Codex contexts and new, separately seeded starting banks. Corresponding trial blocks intentionally shared initialization and development seed across feedback arms for paired comparison. The architecture and task brief exposed the scheduling invariants to every context. Agents were instructed to use only their own files. Shared workspace access and one model family limit the isolation and scope of the result.

For direct conflict-aware synthesis, every feedback arm used a three-proposal maximum and 35 development scenarios, with 160 independent held-out scenarios per selected trial. Final-only feedback can succeed when the agents reason explicitly about terminal states from the task specification. The present ceiling effect provides no evidence that complete or diagnostic feedback improves efficiency for this architecture and task. Phase 10’s historical drift remains evidence of the risk of an assignment-only stopping rule. It was not an independently replicated causal comparison.

Elapsed measurements include dispatch, possible queue time and evaluation, with unavailable token and marginal cost omitted. Checkpoints, edits and exposed diagnostics are archived under [replication](replication/).

## RQ7. Gradient-free comparison

| Historical chain | Coordinate trials | Exact held-out trials | Coordinate median transition agreement | Historical Codex exact |
| --- | ---: | ---: | ---: | ---: |
| A-S1v2 | 20 | 0 | 0.00% | True |
| A-S2v2 | 20 | 0 | 0.00% | True |
| A-S3v2 | 20 | 0 | 0.00% | True |
| B-S2 | 20 | 0 | 0.24% | True |
| C-S2 | 20 | 0 | 90.28% | True |

The matched S1/F3 coordinate baseline shares each independent trial’s initial bank and scenario sets and uses the number of proposals actually scored in that trial. Held-out successes were Conflict 0/50, Capacity 0/50, Interference 0/50.

Sparse integer-coordinate mutation used the historical initial bank, scenario budget, and proposal limit of each chain. Score access was scalar while the original agent had domain structure and diagnostic feedback. The 100 numerical trials quantify this search heuristic at this budget. They leave performance against broader searches, structured numerical enumeration or matched inference cost open. The weighted historical success refers to its archived held-out cohort, whose gaps the independent adversaries exposed.

## RQ8. Circuit simplification

| 32 × 32 conflict-aware | Coefficients | End-to-end ms | Compute ms | Peak KiB |
| --- | ---: | ---: | ---: | ---: |
| original | 38 | 18.7 | 10.8 | 1.2e+03 |
| pruned | 18 | 10.6 | 3.53 | 133 |

The pruned prefix matches the original and oracle on 35 development and 240 fresh scenarios across four shapes. Removing dormant branches, removing their dense inputs and hoisting the workload identity reduces arithmetic and allocation together. Coefficient count alone does not explain the observed improvement. This copied candidate is a distinct experiment; no historical implementation was edited.

## Systems decision and Phase 11 candidates

- **Conflict-aware** — benchmark the pruned 18-coefficient prefix as the main GPU candidate and the frozen 38-coefficient prefix as the provenance control.
- **Capacity-aware** — benchmark B-S2-1 as an unchanged-shape baseline through 32 × 32, with optional separately labeled large-shape checks. Preserve the compiled CPU reference.
- **Interference-aware** — use the archived C-range-1 variant within its validated 32-workload envelope. Keep C-S2-1 and the 33-workload repaired failure as correctness controls. Treat the new masked-rival S3 copies as an exploratory larger-shape candidate, pending a full comparative performance and correctness qualification.
- Use end-to-end transfer-inclusive timings and retain native and compiled CPU baselines. Short recurrent schedules, policy-specific failure rates and base-policy constraints matter more than coefficient counts for deployment.

The measured result is a compact, gradient-free neural implementation of a known greedy algorithm with strong engineered routing and arithmetic structure. Its availability supports a bounded systems study. Generalization of the synthesis result to different architecture families or agents, superiority over a wider numerical search class, optimal placement, and a practical CPU speed advantage over conventional code remain open.

See [implementation audit](implementation_audit.md), [complexity](complexity_analysis.md), [statistical protocol](statistical_analysis.md), and [failure analysis](failure_analysis.md). The manuscript and earlier experiments are preserved.
