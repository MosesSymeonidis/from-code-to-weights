# Architectural comparison and attribution

## Audit and comparison unit

The audit reconstructed every Phase 8 weighted and unweighted timing cell
from the 1,440 per-implementation case rows. Each cell has 15 scenario pairs.
For each pair, divide the two archived medians, each based on three warmed
timing repetitions. Resample the 15 paired ratios with replacement 2,000
times and use the archived order-statistic convention. The independent
sampling unit is the scenario draw. The repetitions do not inflate the
sample size. Unconstrained scenarios share generator structure, so these
intervals describe the registered sample. The archive stores case medians
and ranges. Individual timer readings are unavailable for a fresh
within-case reanalysis.

The Phase 8 harness checks the running state against the native reference at
each transition. The checks cover pointer, assignment, resource balances,
terminal status and the exposed weighted direction sums, missing count,
score and rejection vector. Each real workload or host retains its original
identity. Padding marks absent hosts unavailable and retains the real
completion bound. Supplementary tests expose the unweighted blockers and
rejection channels. All 9,232 checked decisions across 720 policy/precision
runs agreed. Dead ends remain in the denominator.

## Weighted pressure at 32 workloads

| Layout | End-to-end median | Compute median | Persistent bytes | Peak traced bytes |
|---|---:|---:|---:|---:|
| Native Python | 0.368 ms | 0.357 ms | — | 2,376 |
| Original attention | 19.844 ms | 12.770 ms | 252,640 | 1,299,376 |
| Padded attention | 93.518 ms | 70.425 ms | 1,160,272 | 7,074,408 |
| Padded MLP | 29.047 ms | 24.487 ms | 1,076,008 | 2,917,668 |

These are condition medians over 15 scenarios. The median paired ratios
are 4.24× for padded/original attention, 1.32× for MLP/original attention,
and 0.32× for MLP/padded attention. Ratios of aggregate medians and quotients
of pairwise median ratios need not equal the reported paired ratios.
Peak traced allocation includes a separate execution and can omit native
workspace. Persistent bytes count input and register arrays plus diagnostic
state, excluding interpreter overhead. [Raw results](../phase8/efficiency_results.csv) · [Verified intervals](verified_tables.md)

## What the intervention supports

- **Measured.** Weighted attention retains its original weights, host
  selection and number of recurrent steps when padded. Only the input
  extents, static padding metadata and associated encoding/decoding change.
  Its paired compute ratio grows by 4.88× at size 32 in the pressure
  condition. This demonstrates that the consequence extends into the
  recurrent computation and is more than input preparation.
- **Analytical.** The peer score product has dimensions (N² × 2)(2 × N).
  Host conflict scoring uses (M × 3)(3 × N²). The weighted bank includes
  M×N² edge slots and the sum head aggregates five projected channels.
  At N=32, the intervention enlarges the host axis to 32 while holding
  the already full workload axis fixed. This increases host-oriented
  bank and score work without increasing the peer score extent. For
  smaller N it expands both axes. The MLP already evaluates a padded
  pairwise rival grid and directed edge bank.
- **Interpretation.** Padded attention and the MLP have similar persistent
  bytes, yet padded attention has about 2.4× the traced peak and needs
  substantially more compute time in this condition. Persistent bytes
  alone do not explain the matched-extent difference. Dense score arrays,
  separate geometry and feature buffers, reductions and differing
  temporary lifetimes are plausible contributors.
- **Unresolved.** Both circuits execute one forward per decision. The
  difference is in the forward path and its representation. The
  32×32 intervention does not match token channels, one-hot registers,
  arithmetic primitives, NumPy kernels, BLAS dispatch, intermediate
  allocation or cache traffic. Timed stages do not provide operator-level
  latency or bandwidth. There is no supported percentage decomposition
  of the runtime gap and no architecture-independent speed claim.

The stronger comparison is specific to these frozen implementations and
policies. Native Python remains substantially faster under the measured
conditions.
