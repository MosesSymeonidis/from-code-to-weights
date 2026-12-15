# Programmed MLP supplement

The forward-pass specification is in [programmed_mlp.tex](programmed_mlp.tex). The [PM diagram](programmed_mlp.mmd) shows static and recurrent dependencies.

## Numerical coefficient bank

Storage uses input-major affine arrays with the last row reserved for bias. All three policies construct the same arrays in the order below. The rules specify every entry, including stored zeros.

| Array | Shape | Coefficients by increasing row and column index | Stored | Nonzero |
|---|---:|---|---:|---:|
| `sum32` | 33 × 1 | Rows 0–31 contain 1. Bias row contains 0. | 33 | 32 |
| `earlier_host_bias` | 33 × 32 | Entry `[h,k]` is `1[k<h]` for candidate row `h=0,…,31` and rival column `k=0,…,31`. Bias row contains zeros. | 1,056 | 496 |
| `gate_bit` | 3 × 1 | `[1, 1, -1]` as a column. | 3 | 3 |
| `gate_cost` | 3 × 1 | `[1, 7, -7]` as a column. | 3 | 3 |
| `gate_resource` | 3 × 1 | `[1, 16, -16]` as a column. | 3 | 3 |
| `step_relu` | 2 × 2 | Rows `[1, 1]`, `[0, -1]`. | 4 | 3 |
| `step_difference` | 3 × 1 | `[1, -1, 0]` as a column. | 3 | 2 |
| `operands` | 1 × 2 | Bias-only row `[0, 1]`. | 2 | 1 |
| **Total** | | | **1,107** | **543** |

The [complete bank](programmed_mlp_coefficients.json) records these arrays once. Every Phase 7 float32 and float64 record has the same arrays and SHA-256 `83ea28de6df458faba39bd66db6eba8ab7b9b9b3e9010a50fa706a89307030d2`, computed by concatenating little-endian float64 array bytes in insertion order. The cost gate is invoked only by C, and the resource gate only by B and C. Direct affine glue and index routing have implicit constants and incur their use costs independently of the stored arrays.

The Phase 11 tensor port serializes `ones` and `tie` after slicing away their all-zero bias rows. Its six weight attributes include a three-array `gates` dictionary. In total its eight arrays contain 1,074 scalar slots, with the same 543 nonzeros. The Phase 13 bundle preserves this packing. The Phase 12A PM encoder variants change batch packing and data movement while reconstructing the same per-lane register shapes, padding rules and direction banks. [Source constructor and live views](../../src/bp_wsp/wsp/mlp.py#L92) · [Phase 7 export](../../src/bp_wsp/mlp_evaluation.py#L148) · [Digest implementation](../../src/bp_wsp/wsp/circuits.py#L11) · [Phase 11 checkpoint export](../../outputs/phase11/prepare.py#L68) · [Phase 13 model bundle](../../outputs/phase13/models.json#L1) · [Phase 12A PM encoder](../../outputs/phase12a/encoding_variants.py#L147).

## Complexity and memory

Use $N$ real workloads, $M$ real hosts, $R$ resource dimensions, and $T$ actual block calls. Every implemented PM graph fixes $P=32$ on both workload and host axes and $R=2$. To distinguish source work from padding, the first table substitutes real rectangular extents into the same dense array expressions, assuming the reducer, bias array and explicit resource-channel sum are resized accordingly. This provides an operation-count model for those expressions. The original encoder and coefficients are fixed to their stated domain.

| PM policy | Dense rectangular forward work per step | Dense rectangular static input slots | Dense rectangular mutable decision and diagnostic slots | Dense rectangular peak working slots beyond registers | Dense rectangular bank slots |
|---|---|---|---|---|---|
| A | Θ($N^2+NM+M^2$) | Θ($N^2+NM+NR$) | Θ($NM+MR+N+M$) | Θ($N^2+NM+M^2$) | Θ($M^2+\max(N,M)$) |
| B | Θ($N^2+NM+M^2+(N+M)R$) | Θ($N^2+NM+NR$) | Θ($NM+MR+N+M$) | Θ($N^2+NM+M^2+(N+M)R$) | Θ($M^2+\max(N,M)$) |
| C | Θ($N^2M+M^2+(N+M)R$) | Θ($N^2M+NR$) | Θ($NM+MR+N+M$) | Θ($N^2M+M^2+(N+M)R$) | Θ($M^2+\max(N,M)$) |

A carries unchanged balances and a copied demand input. The static-input count includes the demand input. The balance remains in the register count for all cases. Diagnostics contribute a length-$5M$ scratch register whose prior contents are unread. A rectangular implementation would need length-$N$ and length-$M$ reducers when the extents differ, for a combined linear count. Tie offsets scale quadratically in host extent.

| PM policy | Implemented forward work per step | Implemented total work over $T$ forwards | Immutable input slots | Register slots | Peak core temporary slots | Stored bank slots |
|---|---|---|---:|---:|---|---:|
| A | Θ($P^2$) | Θ($TP^2$) | 2,145 | 1,284 | Θ($P^2$) | 1,107 |
| B | Θ($P^2$) | Θ($TP^2$) | 2,145 | 1,284 | Θ($P^2$) | 1,107 |
| C | Θ($P^3$) | Θ($TP^3$) | 133,217 | 1,284 | Θ($P^3$) | 1,107 |

The implemented scalar counts evaluate $P=32,R=2$. Static arrays contain $2P^2+3P+1$ values plus $4P^3$ in C. The register count is $P^2+8P+4$, including balances, pointer, status, and diagnostics. In NumPy float64 the combined input and register arrays occupy 27,432 bytes for A/B and 1,076,008 bytes for C. Weight arrays are separate. A/B materialize $P\times P$ graph, assignment and host-rival work arrays. C additionally materializes $P^3$ memberships and $P\times P\times P\times2$ directional gates and missing bits. The largest single core arithmetic intermediate contains 65,536 elements in C and 1,024 in A/B. The separate C input bank contains 131,072 elements. Peak live bytes depend on the simultaneous temporaries and backend.

A NumPy instance with one final decode adds the padded encoder's initialization and densification cost and Θ($P^2+PR$) decoder work to the forward total. Encoding also checks the order and iterates the provided directional observations in C. The status-aware measurement driver decodes each step and stops at completion, dead end or the $N$-tick bound. Phase 13's NumPy driver always runs $N$ block calls. A batched port multiplies lane-dependent storage and unfused blocked-array work by batch size while sharing the coefficient bank. Trace retention adds a time axis to fresh recurrent arrays. Compilation can alter temporary materialization. [Forward tensors](../../src/bp_wsp/wsp/mlp.py#L132) · [NumPy encoding and decoding](../../src/bp_wsp/wsp/mlp.py#L27) · [Phase 7 measurement driver](../../src/bp_wsp/mlp_evaluation.py#L77) · [Phase 11 batch and trace](../../outputs/phase11/benchmark.py#L37) · [Phase 13 fixed-clock NumPy driver](../../outputs/phase13/numpy_timing.py#L21).

## Evidence and report reconciliation

| Claim or ambiguity | Source evidence and wording for Section 5 |
|---|---|
| Padding, input restrictions and ordering | The shape, integer-domain guards, universal real-host eligibility requirement for A/B and directional cost remapping are [mlp.py:27–62](../../src/bp_wsp/wsp/mlp.py#L27). `Problem` validates symmetric conflict input with an empty diagonal and requires two resource channels, while its shape checks for graph and eligibility do not enforce every entry's binary type. The PM gate interpretation uses binary entries. [problem.py:27–41](../../src/bp_wsp/problem.py#L27). |
| Fixed graph class and depth | Use “structured affine–ReLU graph with residual recurrent registers.” Nine is the longest sequential ReLU depth using the specified gate convention. Dense sequential layer matrices are an alternative mathematical representation discussed in the report. The benchmark evaluates the factorized structured graph. [mlp.py:89–130](../../src/bp_wsp/wsp/mlp.py#L89) · [Phase 7 architecture:3–11](../../outputs/phase7/mlp_architecture.md#L3) · [Phase 7 depth definition:13–20](../../outputs/phase7/complexity_analysis.md#L13). |
| Sparse templates versus executed dense tensors | The static prior is a dense candidate–rival matrix. The reductions cover padded slots, and C broadcasts over all victim–resident–host triples. [mlp.py:99–107,120–159](../../src/bp_wsp/wsp/mlp.py#L99) · [Phase 7 complexity:22–41](../../outputs/phase7/complexity_analysis.md#L22). |
| Wording “1,107 scalar templates and a tie matrix” | Read this as 1,107 total original slots **including** the 1,056-slot tie array. The port contains 1,074 serialized scalar slots. Reports labeling the inherited 1,107 count as stored GPU/port slots need that distinction. [Phase 7 complexity:33–41](../../outputs/phase7/complexity_analysis.md#L33) · [Phase 12A manifest count rule:43–48](../../outputs/phase12a/summarize.py#L43) · [Phase 13 model manifest:3,5,7](../../outputs/phase13/model_manifest.csv#L3). |
| Terminal behavior and external control | The block advances or halts its own pointer and status, freezes decision registers at terminal status, and refreshes diagnostics. The Phase 7 verification loop is paced by the independently computed reference, the measurement loop uses decoded status, and the Phase 13 driver uses a fixed clock. [mlp.py:132–175](../../src/bp_wsp/wsp/mlp.py#L132) · [mlp_evaluation.py:25–74](../../src/bp_wsp/mlp_evaluation.py#L25) · [mlp_evaluation.py:77–100](../../src/bp_wsp/mlp_evaluation.py#L77) · [Phase 13 NumPy:21–30](../../outputs/phase13/numpy_timing.py#L21). |
| Activation exclusion and 434 bound | On a valid running state with at most 31 earlier residents, an occupied host accumulates at most $2\cdot31\cdot7=434$ and receives zero activation penalty. A vacant host has zero pair cost and receives at most 16. This is a bounded interpretation of the equations. [mlp.py:149–161](../../src/bp_wsp/wsp/mlp.py#L149) · [Phase 7 weight construction:44–53](../../outputs/phase7/mlp_weight_construction.md#L44). |
| Width and precision | $P=32$ is both a storage shape and a reduction dimension. Wider asymptotics describe a resized expression. Float16 in Phase 7 is a limited-subset experiment. The archive does not establish arbitrary shape, precision or input-domain equivalence. [mlp.py:28–48,99–107,120–122](../../src/bp_wsp/wsp/mlp.py#L28) · [Phase 9 MLP axis probe](../../outputs/phase9/attention_vs_mlp.md#L3) · [Phase 7 protocol export](../../src/bp_wsp/mlp_evaluation.py#L148). |
