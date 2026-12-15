# Reviewer risks

| Likely concern | Evidence and remaining issue |
|---|---|
| “This is a transformer in name only.” | There are fixed Q/K/V projections, dot-product attention, affine/ReLU maps and residual writes. Typed hard retrieval and the unit sum head depart from standard softmax attention. Call it a programmed recurrent circuit with transformer-style operations. |
| “The result follows from generic programmability.” | Prior looped transformers and ReLU MLPs support more general computation. The contribution is this audited task construction, not the abstract ability to emulate an algorithm. |
| “The placement policy performs poorly.” | Accurate execution includes all greedy dead ends. Witness and capacity checks separate instance feasibility from policy quality. Exact gaps are conditional and completion counts are shown. |
| “The larger benchmark is biased.” | The old size-32 suite had aggregate capacity deficits. Phase 5 adds planted feasible cases, but generator-induced correlations and repeated adversarial templates remain. |
| “The timing comparison is narrow.” | There are only six independent category A pairs per size and a single BLAS/CPU setting. Ratios describe the implementation, with no hardware or energy generalization. |
| “The interference term has no empirical basis.” | Costs are synthetic and additive by definition. The BenchPilot review admits no weights and yields no claim about real scheduling. |
| “The confidence intervals imply more independence than exists.” | Bootstrap uses case pairs. Steps, dtype runs, repetitions and nested ablations are related. The diagnostic interval is descriptive. |
| “The model can be made faster by changing the architecture.” | Plausible but untested. Compare identical transition semantics, validated at the trace level, against typed dense attention, indexed reductions, and a looped ReLU MLP. |
