# Programmed Attention implementation notes

[Forward-pass equations](programmed_attention.tex) · [Diagram](pa_architecture.mmd) · [Coefficient matrices and variant manifests](pa_coefficients.json) · [Group inventory](pa_coefficient_groups.csv)

## Dimensions and accounting

Let $N,M$ be the real workload and host counts, $T$ the number of forward calls in a normal run, and $R$ the number of resource components. The actual B/C kernels require $R=2$. A ignores resources. For a conceptual extension with arbitrary $R$ and local resource operations, demand and balance inputs add $\Theta((N+M)R)$ scalar slots and candidate resource processing adds $\Theta(MR)$ arithmetic per tick, assuming indexed demand retrieval and componentwise operations. The source uses width-ten tokens, a two-value demand projection and two fixed comparison/write branches. The conceptual extension requires graph and storage changes.

| Policy | Immutable encoded channels | Logically mutable state | Carried tensor slots, static and mutable | Dense work and core temporary space per tick | Coefficient slots |
|---|---|---|---|---|---:|
| A | $\Theta(N^2+N+M)$ | $\Theta(N)$ | $10(N^2+N+M+1)$ | $\Theta(N^3+MN^2)$ | 314 |
| B | $\Theta(N^2+N+M)$ | $\Theta(N+M)$ | $10(N^2+N+M+1)$ | $\Theta(N^3+MN^2)$ | 433 |
| C | $\Theta(MN^2+N^2+N+M)$ | $\Theta(N+M)$ | $10(N^2+N+M+1)+4MN^2+3MN$ | $\Theta(N^3+MN^2)$ | 622 |

The mutable A state consists of two assignment channels per workload plus pointer/status. B adds two balance channels per host, and C also overwrites five diagnostics per host. Static and mutable channels coexist in the carried token arrays. The forward pass copies the full workload and control arrays. B copies the host array, and C copies it once for diagnostics and again for debit. The large static edge/cost/eligibility banks are shared by consecutive states. The theoretical bounds count scalar elements and arithmetic in the dense evaluator and exclude interpreter and BLAS workspace. Coefficient complexity is $\Theta(1)$ with respect to workload and host counts on each supported circuit. Every matrix entry, including bias rows and zeros, contributes to the stored count.

The peer score matrix has shape $N^2\times N$, produced from $(N^2\times2)(2\times N)$. The blocker score matrix has shape $M\times N^2$, produced from $(M\times3)(3\times N^2)$. Each hard selection forms the score array and gathers from the projected value table. These matrices are produced in separate calls. C materializes geometry of shape $M\times N^2\times4$, membership of shape $M\times N^2\times1$, and contribution/affine sum-value arrays of shape $M\times N^2\times5$. The unit sum uses $M$ separate products with per-host score shape $1\times N^2$ and value shape $N^2\times5$. Per-host eligibility retrieval adds $\Theta(MN)$ work and has one $1\times N$ score row per invocation. The largest single core arrays have $\Theta(\max(N^3,MN^2))$ elements. Exact peak bytes depend on operator ordering and temporary lifetimes.

A normal empty-start run executes $T\le N$ ticks. A complete run has $T=N$ and forward work $\Theta(N^4+MN^3)$. For early termination retain $T$ in the bound $\Theta(T(N^3+MN^2))$. Sorting the permutation for validation costs $O(N\log N)$, dominated by building the $N^2$ edge rows. Encoding the dense C banks adds $\Theta(MN^2)$ expected dictionary work. Decoding each observed tick adds $\Theta(N)$ for A and $\Theta(N+M)$ for B/C. The verification harness can perform an extra terminal tick and has separate oracle/validation costs. It may also collect traces, while inference carries one current state.

## Archived variants

| Variant | Execution extent | Coefficients and active graph |
|---|---|---|
| Original PA / Phase 9 Type A | Real $N,M$, each in 1–32 | 314/433/622. |
| Phase 8 padded A/B | $N'=M'=32$, original $N$ in controller | Adds $J(b+\mathrm{pad})$ before choice. Host channel 4 (zero-based) stores pad bit. Two affine arrays have 6 and 3 slots, giving 323/442. |
| Phase 8 padded C | $N'=M'=32$, original $N$ in controller | Existing eligibility bank vetoes artificial hosts. 622 slots and original weighted graph. |
| Phase 9 Type B | Widened encoder axes | Original numerical banks and forward code. Archived out-of-domain failures include square corruption, a packed ID tie and interference penalty failure. |
| Phase 9 Type C | Separate $H=128$ design | 11/11/13 coefficient changes with identical shapes and counts. Priority stride becomes 129, write-gate constant becomes 16,384, and completion penalty uses 128. C's conservative score limit becomes 1,794 and the reject coefficient magnitude becomes 231,555. |
| Phase 13 frozen attention | Original axes; backend execution varies | Frozen payload embeds the original numerical bank in attribute-oriented format. |

For padded PA, substitute $N',M'$ for every materialized extent in the accounting table. With both equal to $P$, a tick takes $\Theta(P^3)$ time and temporary space, and the run takes $\Theta(TP^3)$ forward work. Static input is $\Theta(P^2)$ in A/B and $\Theta(P^3)$ in C. The logical completion length remains $N$. The model uses a typed acyclic forward graph inside the recurrence, with hard attention and one unnormalized sum family in C. Each placement attempt invokes the block once.

## Report reconciliation

| Report reading | Source-backed qualification |
|---|---|
| Phase 4C architecture says previous blocks retain their coefficients and decision policies. | The 27 original A/B choice slots persist. C dispatches the weighted choice instead. |
| Phase 4C verification describes stabilization of the recurrent state. | The terminal comparison covers decoded status, pointer, assignments and balances. The weighted diagnostics in host columns 5–9 can change on an extra pass. For example, on one host with two compatible workloads, both directed costs equal to one, and zero activation cost, the second successful tick records a score of two. The next pass has no matching edge rank, so it records zero. |
| Phase 6 formal model describes eligibility as binary, and A/B as projections with fewer constraints. | Binary eligibility is a canonical input contract. The common problem class tests eligibility shape and C's encoder copies the value directly. A's encoder has no eligibility input. B's public encoder rejects nonuniversal eligibility and weighted/energy/latency inputs. |
| Phase 7 notes 9/14/20 PA ReLU calls. | These counts include parallel branches and do not measure depth. C stores nine head families, executes eight, and calls the shared eligibility head once per host. |
| Phase 9 Type B widens the input. | The original priority and gate constants persist. Larger shapes can execute and still change the decoded decision or corrupt the stored assignment square, which the decoder does not check. Type C uses revised coefficients and a separate design bound. |
| Phase 8 reports a float16 collision. | The component probe illustrates a packed-priority failure. B/C constructors accept float32 and float64. The direct A constructor lacks that dtype guard, while its original evaluation uses float32/64. |

## Evidence

| Claim | Source |
|---|---|
| Width, ordered token axes, assignments, ranks, controller initialization, and conflict-only prefix support | [encoding.py, lines 5–45](../../src/bp_wsp/wsp/encoding.py#L5-L45) |
| Affine bias row, dense numerical storage, hash, score matrix, first argmax, projected gather | [circuits.py, lines 11–40](../../src/bp_wsp/wsp/circuits.py#L11-L40) |
| A head families, edge/host gates, priority, control, commit and residual writes | [model.py, lines 9–40](../../src/bp_wsp/wsp/model.py#L9-L40), [lines 48–75](../../src/bp_wsp/wsp/model.py#L48-L75) |
| B demand lookup, ReLU resource comparisons and debit, admissible dtype/inputs | [capacity.py, lines 8–52](../../src/bp_wsp/wsp/capacity.py#L8-L52), [lines 55–76](../../src/bp_wsp/wsp/capacity.py#L55-L76) |
| C banks, directional orientation, knownness bits and bounds | [interference.py, lines 10–18](../../src/bp_wsp/wsp/interference.py#L10-L18), [lines 79–100](../../src/bp_wsp/wsp/interference.py#L79-L100) |
| C projections, geometry, sums, eligibility, rejection and diagnostics | [interference.py, lines 21–76](../../src/bp_wsp/wsp/interference.py#L21-L76) |
| Decision decoding and validity checks | [decode.py, lines 13–24](../../src/bp_wsp/wsp/decode.py#L13-L24), [capacity.py, lines 72–76](../../src/bp_wsp/wsp/capacity.py#L72-L76) |
| Driver, separate validation and return of unchanged capacities for A | [evaluation.py, lines 86–104](../../src/bp_wsp/evaluation.py#L86-L104), [lines 137–160](../../src/bp_wsp/evaluation.py#L137-L160) |
| B/C common instance validation and eligibility shape check | [problem.py, lines 17–41](../../src/bp_wsp/problem.py#L17-L41) |
| Scope of terminal verification and diagnostic match | [interference_verification.py, lines 53–79](../../src/bp_wsp/wsp/interference_verification.py#L53-L79) |
| Padding gates, original completion length and decoder cropping | [layout_evaluation.py, lines 22–73](../../src/bp_wsp/layout_evaluation.py#L22-L73) |
| Type B widened encoder and Type C constructor binding | [run_phase9.py, lines 30–68](../../outputs/phase9/run_phase9.py#L30-L68), [extension requirements, lines 3–11](../../outputs/phase9/extension_requirements.md#L3-L11) |
| Larger-shape failure witnesses | [Phase 9 failure analysis, lines 3–25](../../outputs/phase9/failure_analysis.md#L3-L25) |
| Float16 packed-key collision | [Phase 8 report, line 70](../../outputs/phase8/phase8_report.md#L70) |
| Archive head-count convention and dense cost summary | [Phase 7 complexity analysis, lines 3–28](../../outputs/phase7/complexity_analysis.md#L3-L28) |
| Phase 4C reuse wording | [Phase 4C architecture, lines 11–26](../../outputs/phase4c/architecture.md#L11-L26) |
| Original matrix serialization, padded hash, revised deltas | [Phase 5 frozen weights](../../outputs/phase5/frozen_weights.json), [Phase 8 hashes](../../outputs/phase8/weight_hashes.json), [Phase 9 reprogrammed weights](../../outputs/phase9/reprogrammed_weights.json) |
| Tensor export and Phase 13 frozen bundle | [prepare.py, lines 25–44](../../outputs/phase11/prepare.py#L25-L44), [lines 68–86](../../outputs/phase11/prepare.py#L68-L86), [freeze.py, lines 16–24](../../outputs/phase13/freeze.py#L16-L24) |
