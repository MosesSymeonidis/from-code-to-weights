# Supported contributions

| Candidate | Evidence and novelty boundary |
|---|---|
| C1. Explicit fixed-weight policies | Supported as a task-specific construction for conflict, resource and directional interference constraints. Fixed recurrent execution, programmed read/write and affine/ReLU control have established precedents. |
| C2. Trace-equivalent architecture comparison | Supported empirically. Phase 7 exhausts the registered experiment set across both dtypes and checks complete transitions. Phase 8 repeats the policy comparison with padded attention. The contribution is the controlled comparison of concrete constructions for this placement problem. |
| C3. Ranking reversal under padding | The strongest new empirical contribution. The same weighted attention coefficients and greedy decisions produce a different latency ranking after padding the principal input dimensions. This establishes a representation-dependent result for the implementations. Kernel and register differences remain. |
| C4. Precision counterexample | Supported as a diagnosis of a packed-priority encoding. Binary16 quantization is known. The concrete host-selection failure and the tested split comparison identify a useful design trade-off for this task. |

Prior programmed networks already implement arithmetic, memory updates,
conditional selection and recurrence. This work should claim neither a
new general architecture nor the first neural scheduling algorithm.
The paper's value is in combining exact trace comparison, a layout
intervention and a numerical counterexample in one reproducible study.
[Looped Transformers](https://proceedings.mlr.press/v202/giannou23a.html) · [Looped ReLU MLPs](https://proceedings.mlr.press/v258/liang25a.html) · [Looped graph algorithms](https://proceedings.mlr.press/v235/back-de-luca24a.html)
