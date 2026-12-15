# Recurrent ReLU MLP

This construction is a structured affine/ReLU network with residual
register updates, fixed fan-out and shared local coefficients. It can be
flattened into sparse affine matrices separated by elementwise ReLUs,
with static identity paths carrying inputs and registers between stages.
Signed channels can be carried as opposing nonnegative channels if a
strict sequential ReLU-only form is required. The benchmark executes
the structured tensor implementation. It does not materialize the large
flattened matrices. There are no attention heads, learned weights or
data-dependent gather indices in forward.

The padded width is 32 workloads and 32 hosts. Input workload axes are
statically permuted into the supplied workload order. The state contains
a 33-slot one-hot pointer (including the completed sentinel), a 32×32
one-hot partial assignment, two remaining-resource channels per host,
and three one-hot status bits. The encoder also copies the conflict
matrix, demand and eligibility, the terminal rank indicator, and the
activation penalty. For 4C it copies both orientations of raw directed
costs and two known bits into a 32×32×32×4 bank. Padded hosts remain
ineligible. Padded workload slots remain unassigned. The MLP's 4C host
diagnostics contain forward and reverse sums, missing count, total score,
and rejection bit.

Stage A reads conflicts and static host validity. Stage B adds the
two integer capacity checks and debits. Stage C adds directional costs,
availability and activation-aware ranking. The architecture variant is
chosen before inference. Each decision takes one pass through the same
fixed stages. There are no auxiliary recurrent steps. The loop halts
after completion or the same greedy dead end as the corresponding
native policy. The observable assignment, balances, pointer and status
are absorbing after termination. The diagnostic scratch array can change.

## Relationship to prior work

Giannou et al. use memory and scratchpad tokens, positional counters,
transformer read/write primitives and ReLU branch flags to implement
SUBLEQ. Their read/write constructions use peaked softmax, with an
approximation controlled by temperature. Liang et al. derive ReLU reads,
writes, two's-complement arithmetic and conditional control for a
23-layer looped MLP. Both show how a fixed network can use input-dependent
addressing and update recurrent storage. This MLP instead uses padded
one-hot registers, bounded integer channels and policy-specific parallel
comparisons. It implements neither paper's instruction interpreter.
The Phase 6 assessment identifies the graph-attention precedent and
documents the unresolved LoopedWSP project identity. [ICML 2023 primary paper](https://proceedings.mlr.press/v202/giannou23a.html) · [AISTATS 2025 primary paper](https://proceedings.mlr.press/v258/liang25a.html) · [ReLU construction details](https://arxiv.org/html/2410.09375v2) · [Phase 6 assessment](../phase6/related_work.md)
