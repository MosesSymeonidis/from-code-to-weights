# Comparison of construction methods

| Method | Architecture construction and flexibility | Numerical construction | Supplied guidance and feedback | Stored coefficients |
|---|---|---|---|---|
| PA | Codex implements typed attention for 4A under a supplied policy and token constraints, then extends it for B/C. Frozen during registered evaluation. | Explicit affine/projection matrices and ReLU arithmetic authored with the graph. | Policy, bounded domain, token rules, analytical construction requirements, independent transition oracle and tests. | 314 / 433 / 622 |
| PM | Codex implements new padded affine/ReLU graph for the same policies. Architecture variant fixed by policy. | Analytic bounded gates, saturating integer comparisons, units and signed units, constructed with the graph. | Same policies as PA, requested attention-free design and allowed padding, primitive tests and PA/native trace comparison. | 1,107 per policy |
| S1 | Phase 10 Codex first implements generic pair graph; fixed within each chain. Phase 10B receives graph as input. | Direct finite numbers, zero initialization in Phase 10 and seeded integer banks in replication. | Reference source and structured diagnostics in original run; F1/F2/F3 restrictions in conflict replication. | 39 pilot, 42 v2 |
| S2 | Identical pair topology to S1 at like generation; C range repair retains it. | Template expansion plus direct slots, policy-to-policy bank transfer in Phase 10. | Same structured oracle feedback plus conjunction, difference, bounded mask and debit templates. | 39 pilot, 42 v2 |
| S3 | Prompt permits documented architecture edits. Original agent builds prefix before pilot proposals. Later weighted replication receives masked-rank graph. Both fixed within their respective trials. | Original run uses templates and direct edits on prefix; later trials submit complete maps. | Same task and structured diagnostics, plus the preimplemented first-fit or legal-mask rank inductive bias. | 35 pilot prefix, 38 prefix-v2, 42 masked-rank-v2 |

Sources are the time-indexed [provenance](architecture_provenance.md), [workflow](synthesis_workflow.md) and `outputs/phase10b/implementation_audit.md:5–20`.

Phase 10 mainly compares all three strategies on 4A; only S2 progressed to B/C in that session. Phase 10B covers each policy-strategy cell. The original 4A S1 and S2 final banks are equal despite different generation mechanisms. PA and PM with analytical maps are distinct baselines, although both have agent authoring evidence. A strategy label alone does not specify an executable, numerical precision or backend. It should be paired with policy, graph, coefficients and artifact identity. The 18-slot pruned A and the 435-barrier range repair are separate post-construction experiments. Later compile and input-packing work operates on archived graph/bank lineages.

## Classification supported by the record

**LLM-assisted mathematical programming (PA and PM).** The agent translated prescribed transitions into selected operations and their analytic coefficient maps together. PA combines typed attention with integer gates; PM implements bounded arithmetic, static fan-out and pairwise comparisons. The methods reuse known constructions and include debugging and numerical scope checks. The instructions provide research precedents and policy/domain requirements. They do not establish independent invention or unconditional formal correctness.

**LLM-assisted weight-space synthesis (S1, S2 and S3).** Phase 10 explicitly commissions the agent to construct a parameterized graph before entering a feedback-guided proposal process. Within a version, refinement modifies named coefficient slots and is evaluated as a candidate lineage. S1 directly sets groups; S2 exposes arithmetic templates on the same graph; S3 changes the available graph across versions or arms, then uses numerical proposals on the configured variant. The original prompt grants S3 broader architectural freedom than the trial interfaces implement. In Phase 10B the trial agents receive the graph and enter at the numerical stage.

Verification is shared rather than a category boundary. Both categories use policy reasoning, native-transition checks, restricted numerical envelopes and deterministic weights at inference. PA has an archived bounded induction; PM and the synthesized circuits have explicit gate/transition arguments; synthesis also uses oracle evidence to drive bank changes and to select candidates. The useful experimental axes are coefficient derivation versus proposal lineage, where graph revision is allowed, supplied primitives/templates, and feedback visibility and use.

## Corrected two-stage model

Write a shared construction contract $K$ with the reference transition, fixed clock/placement semantics, primitive choices and bounded domain. For graph generation $v$, use

$$(E_v,\phi_v,D_v,\Theta_v,\mathcal T_v)=\mathcal H_v(\mathcal A,K_{\rm arch},f_{<v}).$$

Here `H` denotes observed interactive agent-assisted engineering and includes the encoder, decoder, state and slot schema, and optional template library. Prior feedback is empty for the initial graph and includes terminal drift for v2. Calling this a deterministic compiler or claiming a separate architecture RPC would overstate provenance. Initialize a chain $r$ with a zero bank, a transferred bank or a seeded random bank, depending on protocol. Hold $v(r)$ fixed and write

$$ f_k=\operatorname{Evaluate}(\mathcal A,E_v,\phi_v,D_v,\theta_k;\mathcal D_{dev},\mathcal D_{val}),\qquad
\theta_{k+1}=\operatorname{Apply}_{\mathcal T_v}(\theta_k,\mathcal G_{weight}(\phi_v,\theta_k,\operatorname{Expose}_r(f_k),K_{weight})).$$

For a full-bank submission Apply is replacement. Selection is a separate operation on scored candidates (registered ranking in Phase 10, agent selection in Phase 10B), followed by freezing and holdout. PA/PM are better modeled by a joint analytical construction returning $(E,\phi,\theta,D)$, followed by validation. Phase 10B trial agents start at the second stage. See the [paper subsection](paper_ready_methodology.tex) for the LaTeX implementation.
