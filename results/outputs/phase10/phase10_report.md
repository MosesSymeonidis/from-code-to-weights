# Phase 10 | Agent-guided neural scheduling synthesis

Codex synthesized exact recurrent circuits for conflict-aware, resource-constrained and interference-aware greedy scheduling on the tested small domain. Every numerical edit is preserved. The results establish feasibility for a white-box, architecture-informed synthesis workflow. The strongest research claim is that an agent can use native-oracle failures to refine shared affine/ReLU weights into independently executable scheduling circuits.

## Correctness and strategy

| Selected experiment | Learned edits after initialization or transfer | Held-out decisions | Held-out scheduled transitions | Exact finals | Absorbing terminals |
| --- | ---: | ---: | ---: | ---: | ---: |
| A S1 direct pair | 3 | 418/418 | 422/422 | 140/140 | 140/140 |
| A S2 structured pair | 3 | 418/418 | 422/422 | 140/140 | 140/140 |
| A S3 prefix | 3 | 418/418 | 422/422 | 140/140 | 140/140 |
| A assignment-only pair | 2 | 418/418 | 422/422 | 140/140 | 22/140 |
| B S2 transfer | 1 | 360/360 | 422/422 | 140/140 | 140/140 |
| C S2 transfer | 1 | 355/355 | 422/422 | 140/140 | 140/140 |

Schedules include legitimate dead ends. The three structured A strategies tied on held-out correctness and update count. S3 used four fewer coefficients, making it the smallest exact A candidate. S1 and S2 compiled to identical A weights. The pilot architecture needed an explicit completion guard to absorb extra terminal ticks. Within the revised architecture S1 solved A with numerical edits alone. One interactive agent designed the circuit and proposed updates. The feedback comparison has shared reasoning and differing stop metrics, so it cannot isolate a feedback effect.

The A prefix circuit passed 4,764 exhaustive cases covering every simple symmetric conflict graph and workload permutation for 2–4 workloads and 2–4 hosts. B passed 1,024 cases covering both workload orders, both conflict states and all binary CPU/memory demand and capacity vectors for 2×2. C passed 648 cases covering two workload orders, both conflict states, four independent ternary direction entries (unknown, zero, one) and prices zero or one at 2×2 with zero demands and full eligibility. These enumerations total 22,232 exact scheduled ticks. The architecture document gives the conditional exact-arithmetic argument.

All three selected networks matched 1,596/1,596 ticks each in nine size-transfer cells, up to 32×32. The six-workload weighted witness produced an incorrect dead end with legal cost 70 and blocked-host energy 59. The original C checkpoint has a worst-case guarantee through five workloads on the bounded inputs. Changing one coefficient to 435 repaired the known witness and passed a separate 56-scenario evaluation. That branch widens the exact-arithmetic bound through 32 workloads. It retained the same architecture and remains separate from initial synthesis.

## Paired inference at 32×32

The table shows the median of three fixture medians, each measured over seven warmed float64 CPU runs. Three shapes (4×4, 8×8, 32×32) and three fixture families per shape were shared by all engines. All engines matched 132 scheduled reference ticks per policy in the timing fixtures. Timing includes input encoding, inference, readout, and a shared trace loop. Peak memory is the largest separate traced allocation among the three 32×32 fixtures, excluding constructed model objects and the shared problem. Persistent numbers in the CSV split recurrent state, shared coefficients and any separate synthesized input arrays. They are array payloads for the neural engines and a shallow Python state estimate for native, so they do not represent process RSS.

| Policy | Native ms | Attention ms | Existing MLP ms | Synthesized ms | Synthesized peak | Synthesized coefficients |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4A | 0.115 | 13.297 | 11.413 | 8.830 | 1.17 MiB | 38 |
| 4B | 0.273 | 18.859 | 12.442 | 9.246 | 1.17 MiB | 42 |
| 4C | 4.444 | 305.404 | 120.049 | 37.170 | 1.17 MiB | 42 |

The archived attention coefficient counts are 314, 433 and 622 by policy. The archived MLP stores 1,107 each. The synthesized 32×32 mutable state uses 8,712 bytes plus 1,073,664 bytes in separate immutable array inputs and 304 or 336 bytes of fitted coefficient arrays. Static tensor wiring affects model expressiveness and scaling independently of these coefficient counts. The 4C attention and MLP peaks were approximately 6.82 MiB and 2.85 MiB. Their A/B peaks were lower than the synthesized peaks. Hardware, workload mix, dense direction allocation and Python implementation affect these results.

## Recommendation

Continue as a bounded proof of concept. A separate publication is premature with one agent session, one manually factored architecture family and a feedback control that shares the agent and proposal path. The next publishable result would use independently initialized sessions, matched budgets and stopping objectives, and a gradient-free search comparator. The archived sequence of weights, complete diagnostics, small exhaustive domains and six-workload counterexample provide a reproducible basis for that study. The contribution is about the synthesis workflow and its limits. Inference benchmarks give no native CPU speedup.

The datasets, previous implementations and fixed coefficients, prior results, and manuscript were protected. All Phase 10 additions reside in this directory. See the other reports, tables, figures and checkpoint files for the replay record.

## Verification

The original 39 tests and eight Phase 10 tests passed. Phase 10 tests cover encoding, decoding, immutable numerical edits, deterministic recurrence, checkpoint replay without importing the project or oracle, input-hash separation, terminal absorption and the weighted range counterexample. All 32 numerical checkpoints, including the post-freeze range variant, were reconstructed from their saved parent and proposal. The six frozen primary hashes and the range checkpoint hash verified. The six figures were checked visually, and the protected pre-Phase-10 file checksums verified after the run.
