# Phase 8 protocol

The available attachment ends partway through the float16 task. This
protocol implements the visible instructions. It does not require or
change a Phase 5 or Phase 7 experiment.

- New deterministic seed base 880000. At each of 4, 8, 16 and 32 workloads,
  take 15 A (unconstrained) and 15 D (interference-pressure) inputs.
  Each policy gets its own compatible projection. Category D varies
  conflict probability, directional observation availability, cost
  ranges, placement pressure and activation penalties together. It is
  not a one-factor density ablation. The scenario characteristics
  record realized coverage and demands; trace results record occupancy
  and missing-direction checks on the reached prefixes.
- Native, original attention, fixed padded attention and the original
  fixed padded MLP use the same ordering, capacity and weighted
  decision semantics. Padded attention sees all original raw inputs and
  structurally absent workloads/hosts. No dynamic decision mask is
  provided. Float32 and float64 comparisons check assignment, pointer,
  balances, status and all exposed weighted host diagnostics at every
  step. Supplementary unit tests observe unweighted blocker/rejection
  channels and test all-rejected dummy-host behavior.
- Timing excludes validation and uses float64, one OpenBLAS and one OMP
  thread. Each implementation warms once per case. Three repetitions
  rotate first position based on seed and repeat. Runtime range describes
  within-case variability. Independent cases, not repeats, are bootstrap
  units. Intervals are descriptive at 15 paired cases per cell. CPU
  frequency and machine-wide background load were not isolated.
- One separate complete run traces allocations. Persistent input/state
  is the sum of array byte counts, and excludes Python object overhead.
  Weight bytes are fixed numeric array storage. Estimated operator
  dimensions describe the main score/reduction operations and do not
  count all executed instructions or memory traffic. Phase 8 cannot
  isolate attention as an abstract operation from kernel and layout
  differences.

Reproduce the timing and trace comparison from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -c 'from bp_wsp.layout_evaluation import run; run()'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -v
```
