# Section 5 technical specification

This source audit covers the three fixed-order greedy placement policies and their implemented recurrent circuits. The evidence is the source tree, archived forward configurations, saved numerical banks and existing reports. The package includes bounded algebraic interpretations and identifies which claims have only sampled evidence.

| Deliverable | File |
|---|---|
| Assembled LaTeX with reference pseudocode and exact architecture equations | [Section 5 LaTeX](section5.tex). The fragments can also be included individually with `amsmath` and `amssymb`. |
| Reference algorithm equations, pseudocode and contracts | [LaTeX fragment](reference_algorithms.tex), [domains and source evidence](reference_domains.md) |
| Programmed Attention | [LaTeX fragment](programmed_attention.tex), [implementation notes](pa_evidence.md), [Mermaid diagram](pa_architecture.mmd) |
| Programmed MLP | [LaTeX fragment](programmed_mlp.tex), [implementation notes](programmed_mlp_notes.md), [Mermaid diagram](programmed_mlp.mmd) |
| Pair-v2, prefix-v2, masked-rank-v2 and pruned prefix | [LaTeX fragment](weighted_architectures.tex), [implementation notes](weighted_evidence.md), [Mermaid diagram](weighted_architecture.mmd) |
| Comparative architecture and execution-control table | [Architecture comparison](comparison.md) |
| Arithmetic, memory and stored coefficient scaling | [Complexity table](complexity.md) |
| Exact numerical configurations and full pair-v2 A/B/C example | [Coefficient supplement](coefficients.md) |
| Claim-to-source mapping and qualifications to existing reports | [Evidence index](evidence.md) |

The coefficient scope covers Phase 13 selection, the Phase 11 comparison models, the original Phase 10 selected aliases, all 55 Phase 10B selected replication checkpoints, the pruned-A control and archived manual PA layouts. Matrix counts include explicit zeros and bias rows unless the packed representation is specified. Terminal stability refers to the named registers and clock convention in each implementation. The dense NumPy bounds distinguish true dimensions from padded axes and static storage from tick workspace.
