# Focused paired confirmation

Pruned-A at 16×16 and batch 512 measured 1.474× (95% CI 1.461–1.495) for end to end, with p95 31.76 ms on CUDA and 43.84 ms on C. Pruned-A at 16×16 and batch 512 measured 4.526× (95% CI 4.417–4.631) for prepared, with p95 4.95 ms on CUDA and 21.66 ms on C.

48 model cells received 30 paired measurements each. 32 showed a CUDA lead, 14 a C lead, and 2 remained unresolved under the decision rule below.

| Model | Size | Boundary | C lead batches | Unresolved batches | CUDA lead batches |
| --- | --- | --- | --- | --- | --- |
| pruned-A | 16 | Prepared | 64 | — | 120, 128, 256, 512 |
| pruned-A | 16 | End to end | 120, 128 | — | 256, 512 |
| B-S2-1 | 16 | Prepared | 128 | — | 256, 512 |
| C-range-1 | 16 | Prepared | 128 | — | 256, 512 |
| C1-3 | 16 | Prepared | 128 | — | 256, 512 |
| C3-1 | 16 | Prepared | 128 | — | 256, 512 |
| pruned-A | 32 | Prepared | 64 | — | 120, 128, 256, 512 |
| pruned-A | 32 | End to end | 120, 128 | — | 256, 512 |
| B-S2-1 | 32 | Prepared | 128 | — | 256, 512 |
| C-range-1 | 32 | Prepared | 64 | — | 120, 128, 256, 512 |
| C1-3 | 32 | Prepared | 64 | 120 | 128, 256, 512 |
| C3-1 | 32 | Prepared | 64 | 120 | 128, 256, 512 |

In the weighted prepared follow-up, the median paired C-range-1/C1-3 latency ratio spanned 0.996–1.013× across 8 cells. C1-3 had a ratio above one in 4 cells.

## Design

The original three-repeat ratios are preliminary. This follow-up covers every above-parity synthesized optimized cell in that sweep plus selected lower or adjacent batches. It excludes architectural baselines and boundaries without a synthesized CUDA lead. The same sequential C transition, frozen CUDA models, optimized CUDA encoder and synchronization rules are used. Each cell has three independently seeded synthetic cohorts with eight distinct scenario IDs each. The eight cases repeat within a batch with separate mutable states. Each cohort supplies 10 paired rounds with randomized within-round order. Weighted circuits share one C observation per round, so their comparisons are correlated.

Both C packers pass full-batch canonical final-state checks alongside CUDA. Final states include placement, pointer, status and remaining capacities. All engines in a round consume the same cohort and order. A separate seven-round packing calibration per cohort and cell selects the faster median validated C packer before scored timings. Prepared trials time native execution after initial states are ready and synchronize before stopping, with host decoding reserved for correctness. End-to-end starts with the raw scenario dictionaries and ends with a canonical host final state. The original full-trace correctness evidence is in the matrix, outside this timing follow-up. Compilation, calibration, allocator warmup, oracle generation and correctness replay are outside timed rounds.

Sequential C is invoked from the existing Python driver, which loops over scenarios and calls the compiled C transition through ctypes at each active tick. The CUDA runner uses a full leading-axis batch and its existing host loop launches compiled recurrent steps. The measurement includes those drivers and applies to the tested implementations on the Xeon and T4.

Speedup is the median of round-wise C/CUDA latency ratios. The 95% percentile interval resamples whole seed cohorts and then paired rounds within each sampled seed cohort, using 10,000 draws. A lead requires the interval and all three seed medians to lie on the same side of parity. The three-cohort interval is descriptive and sensitive to cohort composition. There is no multiple-comparison adjustment, interpolation of crossover thresholds, or inference about parallel C. p95 is an empirical percentile across 30 batch observations for each engine. The matrix column uses the ratio of separate medians, so it has a different estimator.

## Per-cell performance

| Model | Size | Boundary | Batch | 3-repeat ratio | Paired speedup | 95% CI | C p95 ms | CUDA p95 ms | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pruned-A | 16 | End to end | 120 | 0.978× | 0.971× | 0.936–0.981 | 11.743 | 12.145 | C lead |
| pruned-A | 16 | End to end | 128 | 1.038× | 0.972× | 0.960–0.990 | 10.815 | 11.566 | C lead |
| pruned-A | 16 | End to end | 256 | 1.287× | 1.251× | 1.221–1.274 | 28.110 | 23.448 | CUDA lead |
| pruned-A | 16 | End to end | 512 | 1.476× | 1.474× | 1.461–1.495 | 43.841 | 31.762 | CUDA lead |
| pruned-A | 16 | Prepared | 64 | 0.555× | 0.572× | 0.558–0.579 | 2.355 | 4.094 | C lead |
| pruned-A | 16 | Prepared | 120 | 1.017× | 1.071× | 1.053–1.101 | 4.669 | 4.336 | CUDA lead |
| pruned-A | 16 | Prepared | 128 | 1.044× | 1.153× | 1.123–1.174 | 4.930 | 4.321 | CUDA lead |
| pruned-A | 16 | Prepared | 256 | 2.206× | 2.283× | 2.235–2.328 | 9.450 | 4.175 | CUDA lead |
| pruned-A | 16 | Prepared | 512 | 3.955× | 4.526× | 4.417–4.631 | 21.662 | 4.953 | CUDA lead |
| pruned-A | 32 | End to end | 120 | 0.905× | 0.897× | 0.882–0.909 | 22.851 | 25.466 | C lead |
| pruned-A | 32 | End to end | 128 | 0.923× | 0.914× | 0.896–0.918 | 26.752 | 29.614 | C lead |
| pruned-A | 32 | End to end | 256 | 0.983× | 1.095× | 1.083–1.106 | 55.449 | 47.328 | CUDA lead |
| pruned-A | 32 | End to end | 512 | 1.228× | 1.243× | 1.228–1.264 | 112.259 | 87.127 | CUDA lead |
| pruned-A | 32 | Prepared | 64 | 0.550× | 0.586× | 0.574–0.598 | 4.885 | 8.222 | C lead |
| pruned-A | 32 | Prepared | 120 | 1.010× | 1.103× | 1.088–1.113 | 9.242 | 8.301 | CUDA lead |
| pruned-A | 32 | Prepared | 128 | 1.052× | 1.164× | 1.142–1.180 | 10.011 | 8.425 | CUDA lead |
| pruned-A | 32 | Prepared | 256 | 2.206× | 2.337× | 2.303–2.372 | 21.438 | 8.976 | CUDA lead |
| pruned-A | 32 | Prepared | 512 | 4.447× | 4.618× | 4.576–4.652 | 39.020 | 8.657 | CUDA lead |
| B-S2-1 | 16 | Prepared | 128 | 0.807× | 0.854× | 0.833–0.867 | 4.455 | 5.121 | C lead |
| B-S2-1 | 16 | Prepared | 256 | 1.584× | 1.664× | 1.626–1.677 | 7.298 | 4.383 | CUDA lead |
| B-S2-1 | 16 | Prepared | 512 | 2.985× | 3.355× | 3.280–3.398 | 14.701 | 4.471 | CUDA lead |
| B-S2-1 | 32 | Prepared | 128 | 0.788× | 0.829× | 0.819–0.844 | 7.403 | 8.870 | C lead |
| B-S2-1 | 32 | Prepared | 256 | 1.583× | 1.662× | 1.630–1.690 | 16.225 | 9.464 | CUDA lead |
| B-S2-1 | 32 | Prepared | 512 | 3.275× | 3.245× | 3.171–3.291 | 29.025 | 8.926 | CUDA lead |
| C-range-1 | 16 | Prepared | 128 | 0.844× | 0.921× | 0.918–0.947 | 4.582 | 4.869 | C lead |
| C1-3 | 16 | Prepared | 128 | 0.925× | 0.930× | 0.906–0.938 | 4.582 | 4.848 | C lead |
| C3-1 | 16 | Prepared | 128 | 0.889× | 0.906× | 0.873–0.918 | 4.582 | 4.933 | C lead |
| C-range-1 | 16 | Prepared | 256 | 1.782× | 1.873× | 1.850–1.925 | 8.768 | 4.511 | CUDA lead |
| C1-3 | 16 | Prepared | 256 | 1.720× | 1.871× | 1.829–1.925 | 8.768 | 4.472 | CUDA lead |
| C3-1 | 16 | Prepared | 256 | 1.710× | 1.808× | 1.762–1.823 | 8.768 | 4.716 | CUDA lead |
| C-range-1 | 16 | Prepared | 512 | 3.310× | 3.712× | 3.625–3.743 | 17.762 | 4.687 | CUDA lead |
| C1-3 | 16 | Prepared | 512 | 3.432× | 3.700× | 3.655–3.807 | 17.762 | 4.670 | CUDA lead |
| C3-1 | 16 | Prepared | 512 | 3.248× | 3.583× | 3.520–3.638 | 17.762 | 4.903 | CUDA lead |
| C-range-1 | 32 | Prepared | 64 | 0.548× | 0.547× | 0.540–0.555 | 5.057 | 9.112 | C lead |
| C1-3 | 32 | Prepared | 64 | 0.554× | 0.543× | 0.531–0.556 | 5.057 | 9.202 | C lead |
| C3-1 | 32 | Prepared | 64 | 0.526× | 0.541× | 0.530–0.550 | 5.057 | 9.076 | C lead |
| C-range-1 | 32 | Prepared | 120 | 1.055× | 1.085× | 1.021–1.116 | 11.455 | 9.915 | CUDA lead |
| C1-3 | 32 | Prepared | 120 | 1.036× | 1.074× | 0.996–1.126 | 11.455 | 9.852 | Unresolved |
| C3-1 | 32 | Prepared | 120 | 0.942× | 1.032× | 0.985–1.090 | 11.455 | 10.824 | Unresolved |
| C-range-1 | 32 | Prepared | 128 | 1.055× | 1.102× | 1.063–1.147 | 11.055 | 9.384 | CUDA lead |
| C1-3 | 32 | Prepared | 128 | 1.033× | 1.100× | 1.074–1.191 | 11.055 | 9.596 | CUDA lead |
| C3-1 | 32 | Prepared | 128 | 1.002× | 1.064× | 1.050–1.141 | 11.055 | 9.630 | CUDA lead |
| C-range-1 | 32 | Prepared | 256 | 2.292× | 2.218× | 2.141–2.252 | 20.151 | 8.932 | CUDA lead |
| C1-3 | 32 | Prepared | 256 | 2.116× | 2.217× | 2.168–2.271 | 20.151 | 8.815 | CUDA lead |
| C3-1 | 32 | Prepared | 256 | 2.202× | 2.160× | 2.106–2.217 | 20.151 | 9.048 | CUDA lead |
| C-range-1 | 32 | Prepared | 512 | 4.569× | 4.386× | 4.310–4.558 | 44.809 | 10.215 | CUDA lead |
| C1-3 | 32 | Prepared | 512 | 4.554× | 4.550× | 4.267–4.698 | 44.809 | 9.588 | CUDA lead |
| C3-1 | 32 | Prepared | 512 | 4.545× | 4.315× | 4.189–4.399 | 44.809 | 10.480 | CUDA lead |

[Raw paired timings](remote/confirmation.jsonl) · [Machine-readable summary and packer selections](confirmation_results.csv) · [Confirmation figure](confirmed_crossover.pdf)
